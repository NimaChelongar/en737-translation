"""Part 2: compare translation quality with decoding cost on a trained TinyGPT.

In PyCharm, Run this file after train_transformer.py. With no arguments it reads the
latest completed run relative to this project. Use --run-dir to choose a saved model
and --source to change the demonstration sentence. A complete replay uses only local
checkpoint, tokenizer and split artifacts. Run with --help to see the options.
"""
import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sacrebleu.metrics import BLEU, CHRF

from train_transformer import clean_sentence, load_for_decoding, script_relative, select_device


PROJECT_DIR = Path(__file__).resolve().parent

# chrF compares character n-grams on a 0–100 scale. For MBR, the reference is
# another sample from the same model. Human references enter the quality metrics later.
MBR_CHRF = CHRF(char_order=6, word_order=0, beta=2)


def mbr_select(candidates, *, return_scores=False):
    """Choose the highest leave-one-out agreement, averaging over k−1 other draws."""
    k = len(candidates)
    if k == 0:
        raise ValueError("MBR needs at least one sample.")
    if k == 1:
        return (0, None, 0, [None]) if return_scores else (0, None, 0)
    scores = []
    for i, candidate in enumerate(candidates):
        utility = sum(
            MBR_CHRF.sentence_score(candidate["text"], [other["text"]]).score
            for j, other in enumerate(candidates) if j != i
        )
        scores.append(utility / (k - 1))
    best = max(range(k), key=scores.__getitem__)
    result = (best, scores[best], k * (k - 1))
    return (*result, scores) if return_scores else result


class Decoder:
    """Generate from the fixed model, carrying its tokenizer and device with it."""

    def __init__(self, bundle):
        self.model = bundle.model
        self.cfg = bundle.cfg
        self.pad_id = bundle.pad_id
        self.bos_id = bundle.bos_id
        self.eos_id = bundle.eos_id
        self.vocab_size = bundle.vocab_size
        self.decode_target = bundle.decode_target
        self.device = next(self.model.parameters()).device

    def _next_token_logits(self, model, prefixes, work):
        """Count full-prefix model work and mask PAD and BOS from the target distribution."""
        rows, length = prefixes.shape
        work["forward_calls"] += 1
        work["forward_rows"] += rows
        work["prefix_tokens"] += rows * length
        logits = model.next_logits(prefixes).float().clone()
        logits[:, [self.pad_id, self.bos_id]] = -torch.inf
        return logits

    def _draw_paths(self, model, prompt, count, cap, sample, seed, device, work):
        """Greedy argmax or independent temperature-one samples, stopping on EOS or the cap."""
        paths = [[] for _ in range(count)]
        active = list(range(count))
        prefixes = torch.tensor(prompt, dtype=torch.long, device=device).expand(count, -1)
        if sample:
            # One uniform variate per candidate and step for inverse-CDF sampling.
            streams = [np.random.default_rng([seed, j]).random(cap) for j in active]
            sampling_device = torch.device("cpu") if device.type == "mps" else device
            uniforms = torch.as_tensor(np.stack(streams), device=sampling_device)

        for step in range(cap):
            logits = self._next_token_logits(model, prefixes, work)
            if sample:
                cdf = logits.to(sampling_device).softmax(dim=-1).cumsum(dim=-1, dtype=torch.float64)
                draws = uniforms[active, step] * cdf[:, -1]
                next_ids = torch.searchsorted(cdf, draws[:, None], right=True).squeeze(1)
                next_ids = next_ids.clamp_max(cdf.shape[1] - 1).to(device)
            else:
                next_ids = logits.argmax(dim=-1)

            survivors = []
            for row, token_id in enumerate(next_ids.tolist()):
                paths[active[row]].append(token_id)
                if token_id != self.eos_id:
                    survivors.append(row)
            if not survivors or step + 1 == cap:
                break
            prefixes = torch.cat((prefixes, next_ids[:, None]), dim=1)[survivors]
            active = [active[row] for row in survivors]
        return paths

    def _beam_path(self, model, prompt, width, cap, alpha, device, work, final_beam=None):
        """Rank competing live and finished hypotheses by length-normalized log probability."""
        # Each entry stores (generated IDs, cumulative log probability).
        live = [([], 0.0)]
        finished = []
        best_path = []
        for length in range(1, cap + 1):
            batch = torch.tensor([prompt + path for path, _ in live],
                                 dtype=torch.long, device=device)
            log_probs = self._next_token_logits(model, batch, work).log_softmax(dim=-1)
            live_scores = log_probs.new_tensor([score for _, score in live])
            expanded = (log_probs + live_scores[:, None]).flatten()
            vocab_size = log_probs.shape[1]
            penalty = ((5 + length) / 6) ** alpha
            # Finished paths keep the length penalty for the step when they ended.
            old_raw = log_probs.new_tensor([score for _, score in finished])
            old_rank = log_probs.new_tensor([
                score / (((5 + len(path)) / 6) ** alpha) for path, score in finished
            ])
            ranks = torch.cat((expanded / penalty, old_rank))
            raw = torch.cat((expanded, old_raw))
            indices = ranks.topk(min(width, ranks.numel())).indices
            survivors = []
            for index, score in zip(indices.tolist(), raw[indices].tolist()):
                if not np.isfinite(score):
                    continue
                if index < expanded.numel():
                    parent, token_id = divmod(index, vocab_size)
                    path = live[parent][0] + [token_id]
                else:
                    path = finished[index - expanded.numel()][0]
                survivors.append((path, score))
            if not survivors:
                raise RuntimeError("No finite beam hypothesis; check model logits.")
            best_path = survivors[0][0]
            live = [item for item in survivors if item[0][-1] != self.eos_id]
            finished = [item for item in survivors if item[0][-1] == self.eos_id]
            if not live:
                break
        if final_beam is not None:
            final_beam.extend(survivors)
        return [best_path]

    @torch.inference_mode()
    def generate_candidates(self, model, prompt_ids, method, *, width=1, max_new_tokens,
                            seed=0, length_penalty=0.6, final_beam=None):
        # Deliberately accepts only the source prompt; the reference stays in evaluation.
        prompt = list(prompt_ids)
        if method not in {"greedy", "beam", "sample"}:
            raise ValueError("method must be greedy, beam, or sample.")
        if width < 1 or max_new_tokens < 1 or length_penalty < 0 or seed < 0:
            raise ValueError("Use positive width/cap and nonnegative penalty/seed.")
        if method == "greedy" and width != 1:
            raise ValueError("Greedy decoding has width 1.")
        if not prompt or prompt[0] != self.bos_id or len(prompt) + max_new_tokens > model.max_context:
            raise ValueError("The prompt needs BOS and enough context space for the entire cap.")
        model.eval()
        device = next(model.parameters()).device
        work = dict(forward_calls=0, forward_rows=0, prefix_tokens=0)
        if method == "beam" and width > 1:
            paths = self._beam_path(model, prompt, width, max_new_tokens, length_penalty, device, work, final_beam)
        else:
            paths = self._draw_paths(model, prompt, width, max_new_tokens, method == "sample",
                                     seed, device, work)
        candidates = [
            {"text": self.decode_target(path), "token_ids": path, "ended_eos": path[-1] == self.eos_id}
            for path in paths
        ]
        work["generated_tokens"] = sum(map(len, paths))
        return candidates, work

    def check_decoders(self):
        a, b = [i for i in range(self.vocab_size) if i not in {self.pad_id, self.bos_id, self.eos_id}][:2]

        bos, eos, pad = self.bos_id, self.eos_id, self.pad_id

        class ToyDecoder(torch.nn.Module):
            max_context = 8

            def __init__(self):
                super().__init__()
                size = max(a, b, bos, eos, pad) + 1
                table = torch.full((size, size), -torch.inf)
                table[bos, [a, b]] = torch.tensor([0.60, 0.40]).log()
                table[a, [a, b]] = torch.tensor([0.51, 0.49]).log()
                table[b, eos] = 0.0
                self.table = torch.nn.Parameter(table, requires_grad=False)

            def next_logits(self, ids):
                return self.table[ids[:, -1]]

        toy = ToyDecoder()
        greedy, _ = self.generate_candidates(toy, [self.bos_id], "greedy", max_new_tokens=2)
        beam, work = self.generate_candidates(toy, [self.bos_id], "beam", width=2,
                                         max_new_tokens=2, length_penalty=0)
        assert greedy[0]["token_ids"] == [a, a] and not greedy[0]["ended_eos"]
        assert beam[0]["token_ids"] == [b, self.eos_id] and beam[0]["ended_eos"]
        assert work["forward_calls"] == 2 and work["prefix_tokens"] == 1 + 2 * 2
        draws, _ = self.generate_candidates(toy, [self.bos_id], "sample", width=2, max_new_tokens=2, seed=9)
        more, _ = self.generate_candidates(toy, [self.bos_id], "sample", width=4, max_new_tokens=2, seed=9)
        assert draws == more[:2]
        votes = [{"text": t} for t in ("good night", "good night", "train station")]
        winner, agreement, comparisons = mbr_select(votes)
        assert winner == 0 and 50 <= agreement <= 100 and comparisons == 6
        assert mbr_select(votes[:1]) == (0, None, 0)

    def synchronize_device(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def decode_one(self, prompt_ids, method, width, sample_seed, cap):
        generate_method = "sample" if method == "mbr" else method
        final_beam = [] if method == "beam" and width > 1 else None
        self.synchronize_device()
        start = perf_counter()
        pool, work = self.generate_candidates(
            self.model, prompt_ids, generate_method, width=width, max_new_tokens=cap,
            seed=sample_seed, length_penalty=self.cfg["length_penalty"], final_beam=final_beam,
        )
        self.synchronize_device()
        generated = perf_counter()
        if method == "mbr" and width > 1:
            best, agreement, pairs, scores = mbr_select(pool, return_scores=True)
            finished = perf_counter()
        else:
            best, agreement, pairs, scores = 0, None, 0, None
            finished = generated

        # Decode alternate final beam hypotheses and annotate candidates after recording latency.
        if final_beam:
            pool = [
                {"text": pool[0]["text"] if i == 0 else self.decode_target(ids),
                 "token_ids": ids, "ended_eos": ids[-1] == self.eos_id,
                 "sum_log_probability": raw_score,
                 "length_penalized_score": raw_score / (((5 + len(ids)) / 6) ** self.cfg["length_penalty"])}
                for i, (ids, raw_score) in enumerate(final_beam)
            ]
        for i, candidate in enumerate(pool):
            candidate["index"] = i
            candidate["stop_reason"] = "eos" if candidate["ended_eos"] else "length_cap"
            candidate["mbr_agreement_chrf"] = scores[i] if scores is not None else None
        return pool, best, {
            **work, "utility_comparisons": pairs, "agreement_chrf": agreement,
            "generation_s": generated - start, "rerank_s": finished - generated,
            "total_s": finished - start,
        }


def sentence_seed(trial_seed, row_id):
    key = json.dumps([int(trial_seed), str(row_id)], ensure_ascii=False).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], byteorder="big")


def decoder_label(method, width):
    if method == "mbr":
        return f"MBR k={int(width)}"
    if method == "beam":
        return f"Beam width={int(width)}"
    return "Greedy"


def corpus_metrics():
    return BLEU(tokenize="13a", lowercase=False, effective_order=False), CHRF(char_order=6, word_order=0, beta=2)


def print_table(frame):
    print(frame.to_string(index=any(name is not None for name in frame.index.names)))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def benchmark_decoders(run_dir, bundle, decoder):
    """Evaluate every method on the same fixed test cohort and save per-source, per-repeat evidence."""
    cfg, splits = bundle.cfg, bundle.splits
    n_eval = min(cfg["eval_sources"], len(splits["test"]))
    eval_rows = random.Random(cfg["eval_subset_seed"]).sample(splits["test"], n_eval)
    pd.DataFrame([{k: r[k] for k in ("id", "source", "target")} for r in eval_rows]).to_csv(
        run_dir / "q3_test_subset.tsv", sep="\t", index=False)
    methods = [("greedy", 1), ("beam", cfg["beam_width"])] + [
        ("mbr", k) for k in sorted(cfg["k_values"])
    ]
    for method, width in methods:
        decoder.decode_one(splits["validation"][0]["prompt_ids"], method, width, 733,
                           cap=min(4, cfg["max_new_tokens"]))
    print(f"Frozen M2 training seed {cfg['train_seeds'][0]} | {n_eval} shared test sources | "
          f"{len(methods)} methods/settings × {len(cfg['decode_seeds'])} repeats")

    quality_bleu, quality_chrf = corpus_metrics()
    run_rows, prediction_rows = [], []
    work_fields = ("prefix_tokens", "forward_calls", "forward_rows", "generated_tokens", "utility_comparisons")
    compact_path = run_dir / "decoding_predictions.jsonl"
    detail_path = run_dir / "decoding_candidates.jsonl"
    run_path = run_dir / "decoding_runs.csv"
    compact_tmp, detail_tmp, run_tmp = [p.with_name(p.name + ".partial") for p in
                                         (compact_path, detail_path, run_path)]

    def write_jsonl_rows(stream, rows):
        for record in rows:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False,
                                    separators=(",", ":")) + "\n")
        stream.flush()

    with compact_tmp.open("w", encoding="utf-8") as compact, detail_tmp.open("w", encoding="utf-8") as details:
        for trial_seed in cfg["decode_seeds"]:
            trial_methods = methods.copy()
            random.Random(trial_seed + 7117).shuffle(trial_methods)
            for method_order, (method, width) in enumerate(trial_methods):
                trial_predictions, trial_evidence = [], []
                for source_order, row in enumerate(eval_rows):
                    seed = sentence_seed(trial_seed, row["id"])
                    pool, best, info = decoder.decode_one(
                        row["prompt_ids"], method, width, seed, cfg["max_new_tokens"]
                    )
                    chosen = pool[best]
                    record = {
                        "id": row["id"], "source": row["source"], "reference": row["target"],
                        "prediction": chosen["text"], "ended_eos": chosen["ended_eos"],
                        "method": method, "width": width, "decode_seed": trial_seed, "sampling_seed": str(seed),
                        "source_order": source_order, "method_order": method_order, "selected_index": best, **info,
                    }
                    # Preserve the compact predictions format used by downstream tables and earlier notebooks.
                    returned_texts = [chosen["text"]] if method == "beam" else [c["text"] for c in pool]
                    trial_predictions.append({**record, "candidates": returned_texts})
                    trial_evidence.append({**record, "prompt_token_ids": list(row["prompt_ids"]),
                                           "reference_token_ids": list(row["target_ids"]), "candidates": pool})
                trial = pd.DataFrame(trial_predictions)
                hypotheses, references = trial["prediction"].tolist(), trial["reference"].tolist()
                result = {
                    "method": method, "width": width, "decode_seed": trial_seed, "n_sources": len(trial),
                    "method_order": method_order,
                    "bleu": quality_bleu.corpus_score(hypotheses, [references]).score,
                    "chrf": quality_chrf.corpus_score(hypotheses, [references]).score,
                    "bleu_signature": str(quality_bleu.get_signature()),
                    "chrf_signature": str(quality_chrf.get_signature()),
                    "ms_per_source": 1_000 * trial.total_s.mean(),
                    "gen_ms_per_source": 1_000 * trial.generation_s.mean(),
                    "rerank_ms_per_source": 1_000 * trial.rerank_s.mean(), "eos_pct": 100 * trial.ended_eos.mean(),
                    "generation_s_sum": trial.generation_s.sum(), "rerank_s_sum": trial.rerank_s.sum(),
                    "total_s_sum": trial.total_s.sum(),
                }
                for name in work_fields:
                    result[f"{name}_per_source"] = trial[name].mean()
                    result[f"{name}_sum"] = int(trial[name].sum())
                # Flush once per completed method/repeat, outside both timing boundaries.
                write_jsonl_rows(compact, trial_predictions)
                write_jsonl_rows(details, trial_evidence)
                prediction_rows.extend(trial_predictions)
                run_rows.append(result)
                pd.DataFrame(run_rows).to_csv(run_tmp, index=False)
                print(f"Seed {trial_seed} | {method:6s} {width:2d} | BLEU {result['bleu']:5.2f} | "
                      f"chrF {result['chrf']:5.2f} | {result['ms_per_source']:7.2f} ms/source")
    for staged, complete in [(compact_tmp, compact_path), (detail_tmp, detail_path), (run_tmp, run_path)]:
        staged.replace(complete)
    bench = pd.DataFrame(run_rows)
    predictions = pd.DataFrame(prediction_rows)
    print("BLEU:", bench.bleu_signature.iloc[0])
    print("chrF:", bench.chrf_signature.iloc[0])

    return bench, predictions, eval_rows


def plot_quality_cost(run_dir, bench):
    """Plot mean quality and time. Each error bar spans one sample standard deviation of corpus quality across repeats."""
    score_columns = ["bleu", "chrf", "ms_per_source", "gen_ms_per_source",
                     "rerank_ms_per_source", "prefix_tokens_per_source", "eos_pct"]
    summary = bench.groupby(["method", "width"])[score_columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["decode_runs"] = bench.groupby(["method", "width"]).size()
    summary = summary.reset_index()
    summary["decoder"] = [decoder_label(m, w) for m, w in zip(summary.method, summary.width)]
    summary.to_csv(run_dir / "decoding_summary.csv", index=False)
    print_table(summary[["decoder", "decode_runs", "bleu_mean", "bleu_std", "chrf_mean", "chrf_std",
                     "ms_per_source_mean", "ms_per_source_std", "gen_ms_per_source_mean",
                     "rerank_ms_per_source_mean", "prefix_tokens_per_source_mean",
                     "eos_pct_mean"]].round(3))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    styled_methods = [("greedy", "o", "tab:blue"), ("beam", "s", "tab:orange"),
                      ("mbr", "D", "tab:green")]
    for ax, metric, title in zip(axes, ["chrf", "bleu"], ["Corpus chrF", "Corpus BLEU"]):
        for method, marker, color in styled_methods:
            points = summary[summary.method == method].sort_values("width")
            if points.empty:
                continue
            x, y = points["ms_per_source_mean"], points[f"{metric}_mean"]
            sd = points[f"{metric}_std"]
            label = "Sample + MBR" if method == "mbr" else points.iloc[0]["decoder"]
            ax.errorbar(x, y, yerr=sd.fillna(0) if sd.notna().any() else None,
                        fmt=marker, linestyle="-" if method == "mbr" else "none",
                        color=color, capsize=3, label=label)
            if method == "mbr":
                for x_i, y_i, k in zip(x, y, points.width):
                    ax.annotate(f"k={k}", (x_i, y_i), xytext=(3, 6),
                                textcoords="offset points", fontsize=8)
        ax.set(xlabel="Mean end-to-end time (ms per source)", ylabel=title)
        ax.margins(x=0.12, y=0.18)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(run_dir / "quality_vs_cost.png", dpi=160, bbox_inches="tight")
    fig.savefig(run_dir / "quality_vs_cost.pdf", bbox_inches="tight")
    plt.close(fig)


def paired_comparisons(run_dir, bench, cfg):
    """Compare the largest sample pool with each baseline within the same repeat."""
    k_largest = max(cfg["k_values"])
    large = bench.loc[(bench.method == "mbr") & (bench.width == k_largest)]
    comparators = [("mbr", 1), ("greedy", 1), ("beam", cfg["beam_width"])]
    pair_frames = []
    for method, width in comparators:
        if method == "mbr" and k_largest == width:
            continue
        other = bench.loc[(bench.method == method) & (bench.width == width)]
        matched = large.merge(other, on="decode_seed", suffixes=("_large", "_base"),
                              validate="one_to_one")
        if matched.empty:
            continue
        pair_frames.append(pd.DataFrame({
            "candidate": f"MBR k={k_largest}", "comparator": decoder_label(method, width),
            "decode_seed": matched.decode_seed, "delta_chrf": matched.chrf_large - matched.chrf_base,
            "delta_bleu": matched.bleu_large - matched.bleu_base,
            "time_ratio": matched.ms_per_source_large / matched.ms_per_source_base,
        }))

    paired = pd.concat(pair_frames, ignore_index=True)
    paired.to_csv(run_dir / "paired_comparisons.csv", index=False)
    print_table(paired.groupby("comparator")[["delta_chrf", "delta_bleu", "time_ratio"]]
            .agg(["mean", "std"]).round(3))
    k1 = paired[paired.comparator == decoder_label("mbr", 1)]
    if k1.empty:
        print("The prediction needs k=1 and at least one larger candidate pool.")
    else:
        gain, ratio = k1.delta_chrf.mean(), k1.time_ratio.mean()
        threshold = json.loads((run_dir / "prediction_before_scoring.json").read_text(encoding="utf-8"))["quality_threshold_chrf_points"]
        met = gain >= threshold and ratio > 1.0
        print(f"MBR k={k_largest} vs k=1: {gain:+.2f} mean chrF points; "
              f"{ratio:.2f}× mean time ratio. Both thresholds met: {met}.")


def inspect_errors(run_dir, predictions, cfg):
    """Export a reproducible random sample and flagged cases for manual error annotation."""
    k_largest = max(cfg["k_values"])
    review_seed = cfg["decode_seeds"][0]
    chosen_runs = predictions[(predictions.decode_seed == review_seed) &
                              ((predictions.method != "mbr") | (predictions.width == k_largest))].copy()

    def review_flags(row):
        source, ref, hyp = (str(row[name]).strip() for name in ["source", "reference", "prediction"])
        flags = []
        if not hyp:
            flags.append("empty output")
        if hyp and source.casefold() == hyp.casefold():
            flags.append("exact source copy")
        if sorted(re.findall(r"\d+", ref)) != sorted(re.findall(r"\d+", hyp)):
            flags.append("different digit strings")
        if not row["ended_eos"]:
            flags.append("hit length cap")
        return ", ".join(flags)

    chosen_runs["flags_to_check"] = chosen_runs.apply(review_flags, axis=1)
    all_ids = chosen_runs["id"].drop_duplicates()
    random_ids = all_ids.sample(n=min(6, len(all_ids)), random_state=710).tolist()
    flagged_ids = chosen_runs.loc[chosen_runs.flags_to_check.ne("") &
                                  ~chosen_runs["id"].isin(random_ids), "id"].drop_duplicates()
    extra_ids = flagged_ids.sample(n=min(3, len(flagged_ids)), random_state=711).tolist()
    review_ids = random_ids + extra_ids
    review = chosen_runs.loc[chosen_runs["id"].isin(review_ids)].copy()
    review["selection"] = np.where(review["id"].isin(random_ids), "random", "flagged extra")
    review["source_order"] = review["id"].map({key: i for i, key in enumerate(review_ids)})
    review["decoder"] = [decoder_label(m, w) for m, w in zip(review.method, review.width)]
    review = review.sort_values(["source_order", "decoder"])
    review_columns = ["selection", "id", "decode_seed", "decoder", "source", "reference", "prediction",
                      "flags_to_check", "manual_error_type", "manual_notes"]
    review_path = run_dir / "error_review.csv"
    note_columns = ["manual_error_type", "manual_notes"]
    match_columns = ["id", "decode_seed", "decoder", "source", "reference", "prediction"]
    # String keys preserve IDs such as "0010" and treat an empty translation as a valid value.
    for key in match_columns:
        review[key] = review[key].astype(str)
    if review_path.exists():
        old = pd.read_csv(review_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        annotated = old.loc[old[note_columns].ne("").any(axis=1), match_columns + note_columns]
        if not annotated.empty:
            # Keep the original file even if a new model, device or source order changes an example.
            previous_bytes = review_path.read_bytes()
            backup_dir = run_dir / "review_history"
            backup_dir.mkdir(exist_ok=True)
            digest = hashlib.sha256(previous_bytes).hexdigest()[:16]
            (backup_dir / f"error_review_{digest}.csv").write_bytes(previous_bytes)
        review = review.merge(annotated, how="left", on=match_columns, validate="one_to_one", sort=False)
        review[note_columns] = review[note_columns].fillna("")
    else:
        for name in note_columns:
            review[name] = ""
    staged = review_path.with_suffix(".csv.partial")
    review[review_columns].to_csv(staged, index=False)
    staged.replace(review_path)
    print_table(review.loc[review.source_order < 3, review_columns[:8]])


def compare_with_references(run_dir, eval_rows, predictions, cfg):
    """Save the chosen predictions, first-repeat reference scores, exact match, cap rates and copy baseline."""
    quality_bleu, quality_chrf = corpus_metrics()
    sample_seed = cfg["decode_seeds"][0]
    source_table = pd.DataFrame(
        [{"id": row["id"], "source": row["source"], "reference": row["target"]} for row in eval_rows]
    ).set_index("id", verify_integrity=True)
    sample_outputs = predictions.loc[predictions["decode_seed"].eq(sample_seed)].copy()
    methods_to_show = [("greedy", 1, "greedy"), ("beam", cfg["beam_width"], "beam"),
                       ("mbr", max(cfg["k_values"]), "mbr")]
    translation_examples = source_table.copy()
    quality_rows = []

    def output_flags(source, prediction, ended):
        flags = []
        if not prediction.strip():
            flags.append("empty")
        elif prediction.strip().casefold() == source.strip().casefold():
            flags.append("source copy")
        if not ended:
            flags.append("hit cap")
        return ", ".join(flags)

    for (method, width), group in sample_outputs.groupby(["method", "width"], sort=False):
        indexed = group.set_index("id", verify_integrity=True)
        if len(indexed) != len(source_table) or not source_table.index.isin(indexed.index).all():
            raise ValueError(f"{method}/{width} has different source IDs from the fixed test subset.")
        rows = indexed.loc[source_table.index]
        if not (rows["source"].eq(source_table["source"]).all() and
                rows["reference"].eq(source_table["reference"]).all()):
            raise ValueError("Source or human reference differs between runs.")
        hyps, refs = rows["prediction"].tolist(), source_table["reference"].tolist()
        exact = [hyp.strip() == ref.strip() for hyp, ref in zip(hyps, refs)]
        corpus_bleu = quality_bleu.corpus_score(hyps, [refs]).score
        corpus_chrf = quality_chrf.corpus_score(hyps, [refs]).score
        quality_rows.append({
            "decoder": decoder_label(method, width), "method": method, "width": width,
            "decode_seed": sample_seed, "scored_sources": len(rows),
            "corpus_bleu": corpus_bleu, "corpus_chrf": corpus_chrf,
            "exact_match_pct": 100 * np.mean(exact),
            "hit_cap_pct": 100 * (1 - rows["ended_eos"].mean()),
            "bleu_signature": str(quality_bleu.get_signature()),
            "chrf_signature": str(quality_chrf.get_signature()),
        })
        for selected_method, selected_width, column in methods_to_show:
            if (method, width) == (selected_method, selected_width):
                translation_examples[column] = hyps
                translation_examples[f"{column}_sentence_chrf"] = [
                    quality_chrf.sentence_score(hyp, [ref]).score for hyp, ref in zip(hyps, refs)
                ]
                translation_examples[f"{column}_flags"] = [
                    output_flags(source, hyp, ended)
                    for source, hyp, ended in zip(rows["source"], hyps, rows["ended_eos"])
                ]

    if any(column not in translation_examples for _, _, column in methods_to_show):
        raise ValueError("Missing a requested decoding method for the translation preview.")
    translation_examples["decode_seed"] = sample_seed
    translation_examples["beam_width"] = cfg["beam_width"]
    translation_examples["mbr_k"] = max(cfg["k_values"])
    translation_examples.to_csv(run_dir / "translations_vs_references.csv", encoding="utf-8-sig")
    # A reference point with zero model training: return the German input unchanged.
    # Its scores reflect shared names, numbers, cognates and punctuation.
    copy_hyps = source_table["source"].tolist()
    copy_refs = source_table["reference"].tolist()
    quality_rows.append({
        "decoder": "Copy source (baseline)", "method": "copy", "width": 0,
        "decode_seed": sample_seed, "scored_sources": len(source_table),
        "corpus_bleu": quality_bleu.corpus_score(copy_hyps, [copy_refs]).score,
        "corpus_chrf": quality_chrf.corpus_score(copy_hyps, [copy_refs]).score,
        "exact_match_pct": 100 * np.mean([s.strip() == t.strip() for s, t in zip(copy_hyps, copy_refs)]),
        "hit_cap_pct": np.nan, "bleu_signature": str(quality_bleu.get_signature()),
        "chrf_signature": str(quality_chrf.get_signature()),
    })
    translation_quality = pd.DataFrame(quality_rows).sort_values(["method", "width"], ignore_index=True)
    translation_quality.to_csv(run_dir / "translation_quality.csv", index=False, encoding="utf-8-sig")
    print(f"Entire fixed test subset: {len(source_table)} sources, decoding seed {sample_seed}")
    print_table(translation_quality[["decoder", "scored_sources", "corpus_bleu", "corpus_chrf",
                                 "exact_match_pct", "hit_cap_pct"]].round(2))

    for row_id, row in translation_examples.head(8).iterrows():
        print(f"Test ID {row_id} | {cfg['source_lang']}: {row['source']}")
        print(f"Human {cfg['target_lang']} reference: {row['reference']}")
        preview = [{"decoder": decoder_label(m, w), "model translation": row[col],
                    "sentence chrF": round(row[f"{col}_sentence_chrf"], 2),
                    "check": row[f"{col}_flags"]} for m, w, col in methods_to_show]
        print_table(pd.DataFrame(preview))


def translate_demo(run_dir, bundle, decoder, source, reference, demo_seed):
    """Translate a new sentence and keep the chosen outputs, every sample, and any known human reference."""
    cfg, splits = bundle.cfg, bundle.splits
    if source is None:
        source = "Wo ist der nächste Bahnhof?" if cfg["source_lang"] == "German" else splits["validation"][0]["source"]
    cleaned = clean_sentence(source)
    demo_prompt = bundle.encode_prompt(source)
    demo = {
        "source": source, "prompt": cfg["prompt_template"].format(source_lang=cfg["source_lang"], source=cleaned, target_lang=cfg["target_lang"]),
        "prompt_token_ids": demo_prompt, "sampling_seed": str(demo_seed), "max_new_tokens": cfg["max_new_tokens"],
        "training_seed": cfg["train_seeds"][0], "decoder_runs": [],
    }
    if reference is not None and str(reference).strip():
        demo.update(reference=str(reference).strip(), reference_origin="provided by user")
    else:
        matches = [(name, row) for name in ("validation", "test") for row in splits[name]
                   if row["source"] == cleaned]
        if matches and len({row["target"] for _, row in matches}) == 1:
            split_name, known = matches[0]
            demo.update(reference=known["target"], reference_origin=split_name, reference_row_id=known["id"])
    demo_rows = []
    for method, width in [("greedy", 1), ("beam", cfg["beam_width"]), ("mbr", max(cfg["k_values"]))]:
        pool, chosen, info = decoder.decode_one(demo_prompt, method, width, demo_seed, cfg["max_new_tokens"])
        winner = pool[chosen]
        demo["decoder_runs"].append({
            "method": method, "width": width, "selected_index": chosen, "prediction": winner["text"],
            "candidates": pool, **info,
        })
        demo_rows.append({"method": decoder_label(method, width), "translation": winner["text"],
                          "stopped_at_eos": winner["ended_eos"]})
    print(source)
    if "reference" in demo:
        print("Human reference:", demo["reference"])
    print_table(pd.DataFrame(demo_rows))
    print("MBR samples for this source:")
    print_table(pd.DataFrame([{"index": item["index"], "candidate": item["text"],
                           "agreement chrF": item["mbr_agreement_chrf"], "selected": item["index"] == chosen}
                          for item in pool]))
    demo_dir = run_dir / "demos"
    demo_dir.mkdir(exist_ok=True)
    key_fields = [source, demo.get("reference"), demo_seed, demo["training_seed"],
                  cfg["max_new_tokens"], cfg["beam_width"], max(cfg["k_values"])]
    demo_key = hashlib.sha256(json.dumps(key_fields, ensure_ascii=False).encode()).hexdigest()[:20]
    write_json(demo_dir / f"{demo_key}.json", demo)
    write_json(run_dir / "demo_translations.json", demo)


def export_slide_results(folder):
    folder = Path(folder)
    def read_json(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    def csv(name, **kwargs):
        return pd.read_csv(folder / name, **kwargs)

    def records(frame):
        # DataFrame.to_json maps undefined sample SDs to JSON null.
        return json.loads(frame.to_json(orient="records", double_precision=15))

    def md_value(value):
        return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")

    def table(headers, rows):
        lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        return "\n".join(lines + ["| " + " | ".join(map(md_value, row)) + " |" for row in rows])

    def mean_sd(mean, sd):
        return f"{mean:.2f} ± {sd:.2f}" if pd.notna(sd) else f"{mean:.2f} (SD unavailable)"

    settings = read_json("settings.json")
    cfg = settings["config"]
    decoding_environment = read_json("reproducibility/decode_environment.json")
    training_hardware = settings["hardware"]
    training_device = training_hardware.get("gpu") or training_hardware["device"]
    decode_device = decoding_environment.get("gpu") or decoding_environment["device"]
    data = read_json("data_report.json")
    grid_plan = read_json("hpo_plan.json")
    winner = read_json("hpo_winner.json")
    prereg = read_json("prediction_before_scoring.json")
    grid = csv("hpo_results.csv")
    trained = csv("training_summary.csv")
    bench = csv("decoding_runs.csv")
    dec = csv("decoding_summary.csv")
    first_seed = cfg["decode_seeds"][0]
    quality = csv("translation_quality.csv").query("decode_seed == @first_seed")
    copy_row = quality.loc[quality.method == "copy"].iloc[0]
    raw_examples = csv("translations_vs_references.csv", dtype={"id": str}, keep_default_na=False)
    test_ids = csv("q3_test_subset.tsv", sep="\t", dtype={"id": str}, keep_default_na=False)["id"]
    if not raw_examples["id"].is_unique or set(raw_examples["id"]) != set(test_ids) or not test_ids.is_unique:
        raise ValueError("Translation IDs disagree with the fixed evaluation manifest.")
    if not (bench.n_sources == len(test_ids)).all():
        raise ValueError("Benchmark denominator differs between the manifest and decoding results.")
    examples = raw_examples.set_index("id").loc[test_ids.head(3)].reset_index()
    example_fields = ["id", "source", "reference", "greedy", "beam", "mbr",
                      "greedy_sentence_chrf", "beam_sentence_chrf", "mbr_sentence_chrf"]
    n_test = data["splits"]["test"]["retained_rows"]
    coverage_pct = 100 * len(test_ids) / n_test
    k_max = max(cfg["k_values"])
    pair = csv("paired_comparisons.csv")
    pair = pair.loc[(pair.comparator == "MBR k=1") & (pair.candidate == f"MBR k={k_max}")]
    if sorted(pair.decode_seed) != sorted(cfg["decode_seeds"]):
        raise ValueError("Missing a paired largest-pool comparison for a decoding seed.")
    gain, ratio = float(pair.delta_chrf.mean()), float(pair.time_ratio.mean())
    threshold = prereg["quality_threshold_chrf_points"]
    passed = bool(gain >= threshold and ratio > 1)
    contrast = {
        "candidate_k": k_max, "comparison_k": 1, "quality_threshold_chrf_points": threshold,
        "mean_delta_chrf_points": gain, "mean_paired_latency_ratio": ratio,
        "met_both_predictions": passed, "per_seed": records(pair),
    }
    architecture = {key: winner["settings"][key] for key in
                    ["d_model", "d_ff", "n_heads", "n_layers", "context_len", "vocab_size"]}
    architecture["trainable_parameters"] = int(trained.trainable_parameters.iloc[0])
    definitions = {
        "target_tokens": "Nonpadding target labels including EOS. Counts repeat across epochs; input-token counts also cover the prompt.",
        "test_ce_nats": "Mean negative log probability per reference target token. Lower is better.",
        "perplexity": "exp(test CE); lower is better, with 1 the ideal. Comparisons require a shared tokenizer.",
        "teacher_forced_accuracy_pct": "Percent of reference tokens predicted correctly given the human prefix. Higher is better.",
        "corpus_scores": "BLEU measures word n-gram overlap with a brevity penalty; chrF measures character n-gram overlap. Both use a 0–100 scale and human references. Higher is better.",
        "exact_match_pct": "Percent of whole generated strings equal to the reference after trimming outer whitespace. Valid paraphrases can differ.",
        "latency_ms": "Wall-clock milliseconds per source from tokenized prompt through chosen text, including CPU chrF reranking. Lower is faster.",
        "eos_pct": "Percent of selected translations that emitted EOS before exhausting the generation budget, including EOS at the final step.",
        "variability": "Sample SD across decoding seeds, conditional on the same checkpoint and sources. Deterministic methods repeat timing. A single repeat has undefined SD.",
    }
    evidence = {
        "tables": ["hpo_results.csv", "training_summary.csv", "decoding_runs.csv", "decoding_summary.csv",
                   "paired_comparisons.csv", "translation_quality.csv", "translations_vs_references.csv",
                   "training_cost_summary.csv", "hpo_history.csv", "hpo_trials.csv", "error_review.csv"],
        "figures": [f"{stem}.{ext}" for stem in ("training_curves", "hpo_validation_curves", "quality_vs_cost")
                    for ext in ("pdf", "png")],
    }
    summary_data = {
        "run": folder.name, "settings": settings, "data": data, "architecture": architecture,
        "training_hardware": training_hardware, "decoding_environment": decoding_environment,
        "training_cost_scopes": records(csv("training_cost_summary.csv")),
        "hpo_plan": grid_plan, "hpo_ranking": records(grid), "selected": winner,
        "selected_model_by_train_seed": records(trained), "generation": {
            "raw_test_rows": data["splits"]["test"]["raw_rows"],
            "source_eligible_test_rows": n_test, "fixed_test_sources": len(test_ids),
            "generation_coverage_of_eligible_pct": coverage_pct,
            "checkpoint_training_seed": winner["checkpoint_seed_for_decoding"],
            "decode_seeds": cfg["decode_seeds"], "max_new_tokens": cfg["max_new_tokens"],
            "summary": records(dec), "first_decode_seed_quality_including_copy": records(quality),
        }, "prediction_before_scoring": prereg, "observed_paired_contrast": contrast,
        "examples_first_fixed_ids": records(examples[example_fields]), "definitions": definitions,
        "evidence_files": evidence,
    }
    (folder / "slide_summary.json").write_text(
        json.dumps(summary_data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    split_table = table(["Split", "Raw", "After cleaning", "Selected", "Retained", "Complete for CE"], [
        [split, *[s[key] for key in ["raw_rows", "eligible_before_cap", "selected_before_length",
                                      "retained_rows", "complete_pairs_for_ce"]]]
        for split, s in data["splits"].items()])
    hpo_table = table(["Grid ID", "Learning rate", "Dropout", "Best val CE (mean ± SD)"], [
        [r.candidate, f"{r.lr:g}", f"{r.dropout:g}", mean_sd(r.mean_best_val_ce, r.sd_best_val_ce)]
        for r in grid.itertuples()])
    model_table = table(["Train seed", "Best / completed epochs", "Target tokens to best / full",
                         "Test CE", "Test PPL", "Correct / total target tokens", "Token accuracy"], [
        [r.seed, f"{r.best_epoch} / {r.completed_epochs}", f"{r.to_best_target_tokens:,} / {r.full_target_tokens:,}",
         f"{r.test_ce:.4f}", f"{r.test_ppl:.2f}",
         f"{r.test_correct_target_tokens:,} / {r.test_target_tokens:,}",
         f"{r.test_teacher_forced_accuracy_pct:.2f}%"] for r in trained.itertuples()])
    decode_table = table(["Decoder", "Corpus chrF", "Corpus BLEU", "Total ms/source",
                          "Generate ms/source", "Rerank ms/source", "EOS %"], [
        [r.decoder, *[mean_sd(getattr(r, col + "_mean"), getattr(r, col + "_std"))
                      for col in ["chrf", "bleu", "ms_per_source", "gen_ms_per_source",
                                  "rerank_ms_per_source", "eos_pct"]]] for r in dec.itertuples()])
    example_table = table(["Test ID", "Source", "Human reference", "Greedy",
                           f"Beam {cfg['beam_width']}", f"MBR k={k_max}"],
                          examples[["id","source","reference","greedy","beam","mbr"]].itertuples(index=False, name=None))
    sections = [
        f"# {cfg['source_lang']} → {cfg['target_lang']} translation results",
        f"Run `{folder.name}`. Training hardware: {training_device}. Decoding hardware: {decode_device}.",
        "## Data and model", split_table,
        f"Q3 decoded {len(test_ids):,} of {n_test:,} source-eligible test items ({coverage_pct:.2f}%). "
        "Training requires a complete reference within context. Test generation requires a source within the prompt limit.",
        f"Randomly initialized decoder-only M2: {architecture['trainable_parameters']:,} trainable parameters, "
        f"{architecture['n_layers']} layers, {architecture['n_heads']} heads, width {architecture['d_model']}, "
        f"feed-forward width {architecture['d_ff']}, {architecture['vocab_size']:,} token IDs, "
        f"and {architecture['context_len']} context positions.",
        "## Validation selection and held-out results", hpo_table,
        f"Selected grid ID {winner['candidate']} at mean best validation CE {winner['mean_best_val_ce']:.4f}. "
        f"Full search budget: {winner['full_target_tokens_all_candidates_all_seeds']:,} supervised target tokens. "
        f"Full winner budget across its training seeds: {winner['full_target_tokens_winner_all_seeds']:,}.",
        model_table,
        "## Decoding quality and cost",
        f"Checkpoint training seed {winner['checkpoint_seed_for_decoding']}, decoding seeds {cfg['decode_seeds']}, "
        f"beam width {cfg['beam_width']}, length penalty {cfg['length_penalty']:g}, generation cap {cfg['max_new_tokens']}. "
        "Sample counts and timing statistics appear below.", decode_table,
        f"For the first decoding seed ({first_seed}), copying the source scored {copy_row.corpus_chrf:.2f} chrF, "
        f"{copy_row.corpus_bleu:.2f} BLEU and {copy_row.exact_match_pct:.2f}% exact match on {copy_row.scored_sources} sources.",
        f"MBR k={k_max} vs k=1 changed mean corpus chrF by {gain:+.2f} points with a mean paired "
        f"latency ratio of {ratio:.3f}×. The prespecified thresholds (gain ≥ {threshold:g} point(s) "
        f"and ratio > 1) were {'both met' if passed else 'not both met'}.",
        "## Examples from the fixed test order", f"First {len(examples)} sources, decoding seed {first_seed}.", example_table,
        "## Metric definitions", "\n".join("- " + value for value in definitions.values()),
        "## Figures and tables", "\n".join(f"- [{name}]({name})" for name in evidence["figures"] + evidence["tables"]),
    ]
    (folder / "RESULTS.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print("Wrote", folder / "slide_summary.json", "and", folder / "RESULTS.md")


def record_decode_provenance(run_dir, device):
    """Record the source and runtime used for this decoding benchmark."""
    from datetime import datetime, timezone
    import hashlib
    import importlib.metadata as metadata
    import json
    import os
    from pathlib import Path
    import platform
    import sys
    import tempfile
    import torch
    import train_transformer

    def save_bytes(path, data):
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
        try:
            temp_path.write_bytes(data)
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)

    root = Path(run_dir).resolve()
    history = root / "reproducibility"
    history.mkdir(exist_ok=True)
    marker = json.loads((root / "training_complete.json").read_text(encoding="utf-8"))
    training_path = history / "train_transformer.py"
    training_digest = hashlib.sha256(training_path.read_bytes()).hexdigest()
    if training_digest != marker["training_script_sha256"]:
        raise ValueError("The saved training source differs from the completed-training record.")
    decoder_source = Path(__file__).read_bytes()
    save_bytes(history / "decode_mbr.py", decoder_source)
    sources = {"train_transformer.py": training_digest,
               "decode_mbr.py": hashlib.sha256(decoder_source).hexdigest()}
    imported = Path(train_transformer.__file__).read_bytes()
    imported_digest = hashlib.sha256(imported).hexdigest()
    imported_path = training_path
    if imported_digest != training_digest:
        imported_path = history / "train_transformer_at_decoding.py"
        save_bytes(imported_path, imported)
        sources[imported_path.name] = imported_digest
    device = torch.device(device)
    packages = ("torch", "numpy", "pandas", "pyarrow", "tokenizers", "sacrebleu", "matplotlib")
    state = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda_build": torch.version.cuda, "torch_cpu_threads": torch.get_num_threads(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(), "decode_autocast": False,
        "python": platform.python_version(), "os": platform.platform(), "argv": sys.argv[1:],
        "package_versions": {package: metadata.version(package) for package in packages},
        "source_sha256": sources, "imported_model_source": imported_path.name,
        "checkpoint_relpath": marker["checkpoint_relpath"], "checkpoint_sha256": marker["checkpoint_sha256"],
    }
    save_bytes(history / "decode_environment.json",
               (json.dumps(state, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


# Validate the recorded training trials and the source-by-source decoding evidence.
# This checks the completed output files without loading a model or touching a GPU.
def validate_result_coverage(root):
    from collections import Counter
    from pathlib import Path
    import csv
    import hashlib
    import json
    import math

    root = Path(root)
    def check(condition, message):
        if not condition:
            raise ValueError("Incomplete or inconsistent run: " + message)

    def read_json(name):
        return json.loads((root / name).read_text(encoding="utf-8"))

    def csv_rows(name, delimiter=","):
        with (root / name).open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream, delimiter=delimiter)

    def json_rows(name):
        with (root / name).open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    raise ValueError(f"Blank evidence row in {name} at line {line_no}")
                yield json.loads(line)

    def exact_keys(records, key, expected, where):
        counts = Counter(key(row) for row in records)
        check(counts == Counter({k: 1 for k in expected}), f"{where} has missing, repeated, or unexpected keys")

    def fingerprint(values):
        payload = json.dumps(values, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).digest()

    cfg = read_json("settings.json")["config"]
    plan = read_json("hpo_plan.json")
    winner = read_json("hpo_winner.json")
    candidates = {int(c["candidate"]): c for c in plan["candidates"]}
    train_seeds = plan["train_seeds"]
    epochs = int(plan["fixed_settings"]["epochs"])
    check(len(candidates) == len(plan["candidates"]) and train_seeds == cfg["train_seeds"]
          and epochs == cfg["epochs"], "HPO plan disagrees with settings")
    expected_trials = {(cid, seed) for cid in candidates for seed in train_seeds}
    def trial_key(row):
        return int(row["candidate"]), int(row["seed"])

    trials = list(csv_rows("hpo_trials.csv"))
    exact_keys(trials, trial_key, expected_trials, "HPO trials")
    all_epochs = {(cid, seed, ep) for cid, seed in expected_trials for ep in range(1, epochs + 1)}
    epoch_key = lambda row: (*trial_key(row), int(row["epoch"]))
    exact_keys(csv_rows("hpo_history.csv"), epoch_key, all_epochs, "HPO history")
    exact_keys(csv_rows("hpo_results.csv"), lambda row: int(row["candidate"]), candidates, "HPO ranking")
    directory_for = {}
    for row in trials:
        cid, seed = trial_key(row)
        check(int(row["completed_epochs"]) == epochs and 1 <= int(row["best_epoch"]) <= epochs,
              f"epoch count for candidate {cid}, seed {seed}")
        candidate = candidates[cid]
        check(all(float(row[p]) == candidate[p] for p in ("lr", "dropout")), f"grid settings for trial {cid}/{seed}")
        settings = {**plan["fixed_settings"], "lr": candidate["lr"], "dropout": candidate["dropout"]}
        directory = row["checkpoint_dir"]
        if cid not in directory_for:
            check(Path(directory).name == directory and read_json(Path(directory) / "settings.json") == settings,
                  f"persisted model settings for candidate {cid}")
            directory_for[cid] = directory
        check(directory == directory_for[cid], f"multiple folders for candidate {cid}")
        checkpoint = root / directory / f"seed_{seed}.pt"
        check(checkpoint.is_file() and checkpoint.stat().st_size > 0, f"missing checkpoint for {cid}/{seed}")
    check(len(set(directory_for.values())) == len(candidates), "multiple candidates share a checkpoint folder")
    selected_id = int(winner["candidate"])
    check(winner["checkpoint_dir"] == directory_for[selected_id], "selected checkpoint folder")
    trained = list(csv_rows("training_summary.csv"))
    exact_keys(trained, trial_key, {(selected_id, s) for s in train_seeds}, "winning training summary")
    for row in trained:
        seed = int(row["seed"])
        check(int(row["best_epoch"]) == int(winner["best_epochs"][str(seed)]), f"winning epoch for seed {seed}")

    sources = {}
    for item in csv_rows("q3_test_subset.tsv", "\t"):
        row_id = item["id"]
        check(row_id not in sources, f"duplicate evaluation ID {row_id}")
        sources[row_id] = (item["source"], item["target"])
    eligible = int(read_json("data_report.json")["splits"]["test"]["retained_rows"])
    check(len(sources) == min(cfg["eval_sources"], eligible) and bool(sources), "evaluation cohort size")
    first_seed = cfg["decode_seeds"][0]
    k_max = max(cfg["k_values"])
    methods = [("greedy", 1), ("beam", cfg["beam_width"]), *[("mbr", k) for k in cfg["k_values"]]]
    expected_runs = {(method, width, seed) for method, width in methods for seed in cfg["decode_seeds"]}
    def run_key(row):
        return row["method"], int(row["width"]), int(row["decode_seed"])

    runs = list(csv_rows("decoding_runs.csv"))
    exact_keys(runs, run_key, expected_runs, "decoding runs")
    for row in runs:
        check(int(row["n_sources"]) == len(sources), f"source count for {run_key(row)}")
        times = [float(row[col]) for col in ("ms_per_source", "gen_ms_per_source", "rerank_ms_per_source")]
        check(all(math.isfinite(t) and t >= 0 for t in times), f"timing for {run_key(row)}")

    def base_key(row):
        run, row_id = run_key(row), row["id"]
        check(run in expected_runs and row_id in sources, f"unexpected decoding key {run}/{row_id}")
        check((row["source"], row["reference"]) == sources[row_id], f"reference or source for {run}/{row_id}")
        return (*run, row_id)

    def common_digest(row, texts):
        return fingerprint([row["prediction"], row["ended_eos"], row["selected_index"], row["sampling_seed"], texts])

    # Retain a digest per compact prediction, then release it when its detailed row is verified.
    compact = {}
    wide_expected = {}
    for row in json_rows("decoding_predictions.jsonl"):
        key = base_key(row)
        check(key not in compact, f"repeated compact prediction {key}")
        compact[key] = common_digest(row, row["candidates"])
        method, width, seed, row_id = key
        if seed == first_seed and (method != "mbr" or width == k_max):
            wide_expected[row_id, method] = row["prediction"]

    expected_count = len(sources) * len(expected_runs)
    check(len(compact) == expected_count, "compact predictions do not cover all run/source combinations")
    for row in json_rows("decoding_candidates.jsonl"):
        key = base_key(row)
        method, width, _, _ = key
        pool, choice = row["candidates"], row["selected_index"]
        valid_size = 1 <= len(pool) <= width if method == "beam" else len(pool) == width
        check(valid_size and type(choice) is int and 0 <= choice < len(pool), f"candidate count or selected index for {key}")
        check([c["index"] for c in pool] == list(range(len(pool))), f"candidate indices for {key}")
        check(all(isinstance(c["text"], str) and type(c["ended_eos"]) is bool and
                  isinstance(c["token_ids"], list) and 1 <= len(c["token_ids"]) <= cfg["max_new_tokens"] and
                  c["stop_reason"] == ("eos" if c["ended_eos"] else "length_cap") for c in pool),
              f"candidate fields for {key}")
        selected = pool[choice]
        check(row["prediction"] == selected["text"] and row["ended_eos"] == selected["ended_eos"],
              f"selected output for {key}")
        if method in ("beam", "greedy"):
            check(choice == 0, f"winning path for {key}")
        texts = [selected["text"]] if method == "beam" else [c["text"] for c in pool]
        check(compact.pop(key, None) == common_digest(row, texts), f"compact/detail disagreement or duplicate at {key}")
    check(not compact, "missing detailed candidate records")
    wide_seen = set()
    for row in csv_rows("translations_vs_references.csv"):
        row_id = row["id"]
        check(row_id in sources and row_id not in wide_seen and
              (row["source"], row["reference"]) == sources[row_id], f"translation comparison row {row_id}")
        check(int(row["decode_seed"]) == first_seed and int(row["beam_width"]) == cfg["beam_width"]
              and int(row["mbr_k"]) == k_max, f"translation comparison settings for {row_id}")
        check(all(row[m] == wide_expected[row_id, m] for m in ("greedy", "beam", "mbr")),
              f"translation comparison outputs for {row_id}")
        wide_seen.add(row_id)
    check(wide_seen == set(sources), "translation comparison table does not cover the complete evaluation cohort")
    return {"hpo_candidates": len(candidates), "training_trials": len(expected_trials),
            "completed_trial_epochs": len(all_epochs), "winning_training_seeds": len(trained),
            "decoding_method_seed_runs": len(expected_runs), "test_sources": len(sources),
            "compact_prediction_records": expected_count, "detailed_candidate_pool_records": expected_count,
            "paired_translation_rows": len(wide_seen)}


def save_pycharm_results(folder):
    """Write the results ZIP only after the completed run's coverage and checksums verify."""
    from datetime import datetime, timezone
    import hashlib
    import json
    import os
    from pathlib import Path
    import tempfile
    import zipfile

    folder = Path(folder).resolve()
    required = {
        "settings.json", "data_report.json", "prediction_before_scoring.json", "tokenizer.json",
        "reproducibility/tokenizer_training_pairs.tsv.gz", "hpo_plan.json", "hpo_trials.csv", "hpo_results.csv",
        "hpo_history.csv", "hpo_winner.json", "training_summary.csv", "training_cost_summary.csv",
        "q3_test_subset.tsv", "decoding_runs.csv", "decoding_summary.csv", "decoding_predictions.jsonl",
        "decoding_candidates.jsonl", "paired_comparisons.csv", "error_review.csv", "translation_quality.csv",
        "translations_vs_references.csv", "demo_translations.json", "RESULTS.md", "slide_summary.json",
        "reproducibility/environment.json", "reproducibility/train_transformer.py",
        "reproducibility/decode_mbr.py", "reproducibility/decode_environment.json",
        "training_complete.json", "reproducibility/tokenizer_fit_state.json",
    }
    required.update(f"shared_splits/{split}.tsv" for split in ("train", "validation", "test"))
    required.update(f"{figure}.{ext}" for figure in
                    ("quality_vs_cost", "training_curves", "hpo_validation_curves") for ext in ("png", "pdf"))
    missing = sorted(name for name in required if not (folder / name).is_file() or (folder / name).stat().st_size == 0)
    if missing:
        raise FileNotFoundError("Complete both training and decoding. Missing or empty results: " + ", ".join(missing))
    coverage = validate_result_coverage(folder)
    winner = json.loads((folder / "hpo_winner.json").read_text(encoding="utf-8"))
    inputs = []
    for source in sorted(folder.rglob("*")):
        rel = source.relative_to(folder)
        if any(part.startswith(".") for part in rel.parts) or source.suffix.lower() in {".partial", ".tmp"}:
            continue
        if source.is_symlink():
            raise ValueError(f"Unexpected symbolic link in the run folder: {rel}")
        if source.is_file() and rel.as_posix() != "bundle_manifest.json":
            inputs.append((rel.as_posix(), source))

    output = folder.parent / f"EN737_RESULTS_FOR_SLIDES_{folder.name}.zip"
    files = []
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name + ".", suffix=".tmp",
                                     delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        with zipfile.ZipFile(temp_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3,
                             allowZip64=True) as archive:
            for relative, source in inputs:
                digest = hashlib.sha256()
                size = 0
                with source.open("rb") as original, archive.open(relative, "w", force_zip64=True) as member:
                    while chunk := original.read(1024 * 1024):
                        member.write(chunk)
                        digest.update(chunk)
                        size += len(chunk)
                files.append({"path": relative, "bytes": size, "sha256": digest.hexdigest()})
            digests = {item["path"]: item["sha256"] for item in files}
            data = json.loads((folder / "data_report.json").read_text(encoding="utf-8"))
            capture = json.loads((folder / "reproducibility/decode_environment.json").read_text(encoding="utf-8"))
            training = json.loads((folder / "training_complete.json").read_text(encoding="utf-8"))
            fit = json.loads((folder / "reproducibility/tokenizer_fit_state.json").read_text(encoding="utf-8"))
            check_hashes = {f"reproducibility/{name}": digest for name, digest in capture["source_sha256"].items()}
            checkpoint_relpath = f"{winner['checkpoint_dir']}/seed_{winner['checkpoint_seed_for_decoding']}.pt"
            if checkpoint_relpath != training["checkpoint_relpath"] or checkpoint_relpath != capture["checkpoint_relpath"]:
                raise ValueError("Decoding checkpoint differs from the selected training checkpoint.")
            if capture["checkpoint_sha256"] != training["checkpoint_sha256"]:
                raise ValueError("Decoding checkpoint fingerprint differs from the completed training record.")
            check_hashes[checkpoint_relpath] = training["checkpoint_sha256"]
            tokenizer_inputs = data["tokenizer_training_pairs"]
            if (digests["tokenizer.json"] != data["tokenizer_sha256"] or
                    digests[tokenizer_inputs["path"]] != tokenizer_inputs["sha256"] or
                    fit["input_sha256"] != tokenizer_inputs["sha256"] or fit["output_sha256"] != data["tokenizer_sha256"] or
                    any(digests.get(name) != expected for name, expected in check_hashes.items())):
                raise IOError("The archived data or code differs from its recorded experiment fingerprint.")
            manifest = {
                "format_version": 1, "run": folder.name,
                "exported_at_utc": datetime.now(timezone.utc).isoformat(),
                "selected_candidate": winner["candidate"],
                "decoding_checkpoint": f"{winner['checkpoint_dir']}/seed_{winner['checkpoint_seed_for_decoding']}.pt",
                "coverage": coverage, "file_count_excluding_manifest": len(files),
                "uncompressed_bytes_excluding_manifest": sum(item["bytes"] for item in files),
                "checksum_scope": "SHA-256 of each payload member. The manifest excludes its own digest.",
                "files": files,
            }
            manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
            archive.writestr("bundle_manifest.json", manifest_bytes)
        with zipfile.ZipFile(temp_path, "r") as archive:
            expected = [item["path"] for item in files] + ["bundle_manifest.json"]
            if sorted(archive.namelist()) != sorted(expected) or archive.read("bundle_manifest.json") != manifest_bytes:
                raise IOError("Archive members differ from the intended run manifest.")
            for item in files:
                info = archive.getinfo(item["path"])
                with archive.open(info) as member:
                    actual_hash = hashlib.file_digest(member, "sha256").hexdigest()
                if info.file_size != item["bytes"] or actual_hash != item["sha256"]:
                    raise IOError(f"Archive verification failed for {item['path']}")
        os.replace(temp_path, output)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Verified {len(files):,} result files. ZIP size: {output.stat().st_size / (1024**2):,.1f} MiB")
    print(f"Send this ZIP for the LaTeX slides:\n{output}")
    return output


def parse_args():
    parser = argparse.ArgumentParser(description="Compare greedy decoding, beam search and chrF-MBR on a completed M2 training run.")
    location = parser.add_mutually_exclusive_group()
    location.add_argument("--run-dir", type=Path, help="completed training run directory; relative paths start at the project scripts")
    location.add_argument("--run-root", type=Path, default=PROJECT_DIR / "runs",
                          help="directory containing latest_completed_training.json; relative paths start at the project scripts (default: runs)")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto",
                        help="default selects CUDA/ROCm or Apple MPS; use cpu for an explicit CPU replay")
    parser.add_argument("--archive-only", action="store_true",
                        help="rebuild an existing results archive after manual edits; skips all decoding")
    parser.add_argument("--source", help="source sentence for the demonstration at the end")
    parser.add_argument("--reference", help="optional human reference for the demonstration")
    parser.add_argument("--demo-seed", type=int, default=737, help="seed for the demonstration sample pool")
    args = parser.parse_args()
    if args.demo_seed < 0:
        parser.error("--demo-seed must be nonnegative")
    if args.reference is not None and args.source is None:
        parser.error("--reference requires --source")
    return args


def resolve_run(args):
    if args.run_dir is not None:
        run_dir = script_relative(args.run_dir)
    else:
        root = script_relative(args.run_root)
        pointer = root / "latest_completed_training.json"
        if not pointer.is_file():
            raise SystemExit(f"No completed training pointer at {pointer}. Run train_transformer.py first or supply --run-dir.")
        locator = json.loads(pointer.read_text(encoding="utf-8"))["run_dir"]
        run_dir = (root / locator).resolve()
    if not run_dir.is_dir():
        raise SystemExit(f"Training run directory does not exist: {run_dir}")
    return run_dir


def main():
    # Legacy Windows terminals may lack a character that appears in a translation.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    args = parse_args()
    run_dir = resolve_run(args)
    if args.archive_only:
        save_pycharm_results(run_dir)
        return
    device = select_device() if args.device == "auto" else torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA/ROCm is unavailable in this Python interpreter.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS is unavailable in this Python interpreter.")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    record_decode_provenance(run_dir, device)
    bundle = load_for_decoding(run_dir, device)
    decoder = Decoder(bundle)
    decoder.check_decoders()
    print(f"Decoding on {device} from {run_dir}")
    bench, predictions, eval_rows = benchmark_decoders(run_dir, bundle, decoder)
    plot_quality_cost(run_dir, bench)
    paired_comparisons(run_dir, bench, bundle.cfg)
    inspect_errors(run_dir, predictions, bundle.cfg)
    compare_with_references(run_dir, eval_rows, predictions, bundle.cfg)
    translate_demo(run_dir, bundle, decoder, args.source, args.reference, args.demo_seed)
    export_slide_results(run_dir)
    save_pycharm_results(run_dir)


if __name__ == "__main__":
    main()
