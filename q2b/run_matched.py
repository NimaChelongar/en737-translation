"""Re-run a capped/uncapped pair from the EN.737 Q2(b) experiment."""

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import time
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from sacrebleu.metrics import BLEU, CHRF
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel, set_seed

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("--method", required=True, choices=("full", "lora"))
cli.add_argument("--seed", required=True, type=int, choices=(17, 29, 42, 53, 71))
cli.add_argument("--data-dir", type=Path, default=Path("q2b_runs/shared_splits"))
cli.add_argument("--run-dir", type=Path, default=Path("q2b_runs"))
cli.add_argument("--smoke", action="store_true", help="Use a tiny random model for a CPU check.")
options = cli.parse_args()

SMOKE = options.smoke
DATA_DIR = options.data_dir
MODEL_ID = "openai-community/gpt2"
MODEL_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e0"
UPDATES = 2 if SMOKE else 1240
TOKENS_PER_UPDATE = 64 if SMOKE else 1024
MICROBATCH = EVAL_BATCH = 4
MAX_NEW_TOKENS = 8 if SMOKE else 128
LR = 5e-5
CAP_CANDIDATES = [32, 24, 40, 48, 16, 64]
MIN_VALIDATION_PER_NEAR_BIN = 20
MIN_CAPPED_TRAIN = 1000
split_names = ("train", "validation", "test")
conditions = ("capped", "uncapped")

if not torch.cuda.is_available() and not SMOKE:
    raise RuntimeError("Select a CUDA GPU, or use --smoke for a CPU check.")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cpu":
    torch.set_num_threads(min(4, torch.get_num_threads()))


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_split(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        if not {"id", "source", "target"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path.name} needs id, source and target headers.")
        rows = list(reader)
    if not rows or any(not all(row.get(k) for k in ("id", "source", "target"))
                       for row in rows):
        raise ValueError(f"Empty split or missing field in {path}.")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate IDs in {path}.")
    return rows


IWSLT_REVISION = "b12a1d9c35c86684cfb15079c9a2fbb467a23aa1"
RAW_HASHES = {
    "train": "775169702cc226a66b768ab7f3fb22b744ce5a6e037b677e068a9d51c4af9fce",
    "validation": "6c4385add06f6d19de34978cc481e59a1f1b354ceaa2247101629f15c351b6f3",
    "test": "2ed8e9880200bd7adddd9e56664f8607fb1dbbaff18f00bd811ac8378c4e4b94",
}


def raw_iwslt(name):
    cache = DATA_DIR.parent / f"iwslt2017-{name}.parquet"
    if not cache.exists():
        print("Fetching", name, flush=True)
        url = ("https://huggingface.co/datasets/IWSLT/iwslt2017/resolve/"
               f"{IWSLT_REVISION}/iwslt2017-de-en/{cache.name}")
        pending = cache.with_suffix(".parquet.tmp")
        with urllib.request.urlopen(url, timeout=120) as response, pending.open("wb") as dest:
            shutil.copyfileobj(response, dest)
        if sha256(pending) != RAW_HASHES[name]:
            raise ValueError(f"Unexpected SHA-256 for downloaded {cache.name}")
        pending.replace(cache)
    if sha256(cache) != RAW_HASHES[name]:
        raise ValueError(f"Unexpected SHA-256 for {cache.name}")
    return pq.read_table(cache, columns=["translation"]).column("translation").to_pylist()


def clean(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def rebuild_shared_splits():
    selected, earlier = {}, set()
    for offset, (name, limit) in enumerate(zip(split_names, (20000, 512, 512))):
        rows, seen = [], set()
        for i, pair in enumerate(raw_iwslt(name)):
            source, target = clean(pair["de"]), clean(pair["en"])
            if source and target and source not in seen and source not in earlier:
                rows.append((str(i), source, target))
                seen.add(source)
        random.Random(737 + offset).shuffle(rows)
        selected[name] = rows[:limit]
        earlier.update(source for _, source, _ in selected[name])
    encoder = Tokenizer(models.BPE())
    encoder.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    encoder.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=4096, min_frequency=2,
        special_tokens=["<|pad|>", "<|bos|>", "<|eos|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
    )

    def prompt(source):
        return f"German: {source}\nEnglish:"

    texts = (text for _, source, target in selected["train"]
             for text in (prompt(source), " " + target))
    encoder.train_from_iterator(texts, trainer=trainer, length=2 * len(selected["train"]))
    encoder.encode_special_tokens = True
    for name, rows in selected.items():
        with (DATA_DIR / f"{name}.tsv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, delimiter="\t")
            writer.writerow(("id", "source", "target"))
            for row_id, source, target in rows:
                prompt_len = 1 + len(encoder.encode(prompt(source)).ids)
                target_len = 1 + len(encoder.encode(" " + target).ids)
                if prompt_len <= 128 and (name != "train" or prompt_len + target_len <= 192):
                    writer.writerow((row_id, source, target))


DATA_DIR.mkdir(parents=True, exist_ok=True)
available = [(DATA_DIR / f"{name}.tsv").is_file() for name in split_names]
if not any(available):
    rebuild_shared_splits()
elif not all(available):
    raise FileNotFoundError("Provide all three shared TSVs or use an empty data directory.")

paths = {name: DATA_DIR / f"{name}.tsv" for name in split_names}
raw = {name: load_split(path) for name, path in paths.items()}
expected = (19709, 507, 512)
counts = tuple(len(raw[name]) for name in split_names)
if counts != expected:
    print(f"Split counts {counts} differ from the GitHub export {expected}; "
          "verify that these are the team's intended files.")
expected_hashes = {
    "train": "35890a819a505a51ed5233a2a4fe7a3cc974330006dd629340870036a08d36fa",
    "validation": "d8a534f3b83965f531bbc70cfd5fdb9f3e25f869e04976dedfb6cae55d45f0ac",
    "test": "e087d3fb1315d0568f122c2c971c6f429dff952c97ef7bd16dd849637966180f",
}
hashes = {name: sha256(path) for name, path in paths.items()}
assert hashes == expected_hashes, "Rebuilt shared split hashes differ."
seen_sources = set()
for name in split_names:
    current = {row["source"] for row in raw[name]}
    if len(current) != len(raw[name]) or current & seen_sources:
        raise ValueError(f"Duplicate source within or across splits at {name}.")
    seen_sources.update(current)


REVISION = MODEL_REVISION
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
EOS = tokenizer.eos_token_id
tokenizer.pad_token = tokenizer.eos_token


def encode_rows(rows):
    texts = [row["source"] for row in rows]
    prompts = tokenizer([f"German: {source}\nEnglish:" for source in texts],
                        add_special_tokens=False)["input_ids"]
    sources = tokenizer(texts, add_special_tokens=False)["input_ids"]
    targets = tokenizer([" " + row["target"] for row in rows],
                        add_special_tokens=False)["input_ids"]
    return [
        {**row, "n_source": len(source_ids), "prompt": prompt_ids,
         "target_ids": target_ids, "reference_bytes": len(row["target"].encode("utf-8"))}
        for row, source_ids, prompt_ids, target_ids in zip(rows, sources, prompts, targets)
    ]


train = encode_rows(raw["train"])
validation = encode_rows(raw["validation"])
CONTEXT = 1024
train = [row for row in train
         if len(row["prompt"]) + len(row["target_ids"]) + 1 <= CONTEXT]
VAL_LENGTHS = np.array([row["n_source"] for row in validation])


def choose_cap():
    for cap in CAP_CANDIDATES:
        half = cap // 2
        inside = ((VAL_LENGTHS > half) & (VAL_LENGTHS <= cap)).sum()
        outside = ((VAL_LENGTHS > cap) & (VAL_LENGTHS <= cap + half)).sum()
        n_train = sum(row["n_source"] <= cap for row in train)
        if min(inside, outside) >= MIN_VALIDATION_PER_NEAR_BIN and n_train >= MIN_CAPPED_TRAIN:
            return cap
    raise ValueError("No candidate L supports both adjacent bins on validation.")


L = choose_cap()
train_sets = {"capped": [row for row in train if row["n_source"] <= L], "uncapped": train}
assert max(row["n_source"] for row in train_sets["capped"]) <= L
assert any(row["n_source"] > L for row in train_sets["uncapped"])
assert L == 32 and [len(train_sets[c]) for c in conditions] == [9927, 19709]
if SMOKE:
    train_sets = {name: rows[:32] for name, rows in train_sets.items()}
    validation = validation[:12]


def load_base():
    if SMOKE:
        config = GPT2Config(vocab_size=len(tokenizer), n_positions=CONTEXT, n_embd=32,
                            n_layer=1, n_head=2, eos_token_id=EOS, pad_token_id=EOS)
        return GPT2LMHeadModel(config).to(DEVICE)
    return GPT2LMHeadModel.from_pretrained(
        MODEL_ID, revision=REVISION, use_safetensors=True
    ).to(DEVICE)


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def shuffled_batches(rows, size, seed):
    rng = random.Random(seed)
    while True:
        indices = list(range(len(rows)))
        rng.shuffle(indices)
        for group in batches(indices, size):
            yield [rows[i] for i in group]


def teacher_batch(rows, training):
    targets = [row["target_ids"] + ([EOS] if training else []) for row in rows]
    lengths = [len(row["prompt"]) + len(target) for row, target in zip(rows, targets)]
    width = max(lengths)
    ids, attention, labels = [], [], []
    for row, target, length in zip(rows, targets, lengths):
        padding = width - length
        ids.append(row["prompt"] + target + [EOS] * padding)
        attention.append([1] * length + [0] * padding)
        labels.append([-100] * len(row["prompt"]) + target + [-100] * padding)
    return [torch.tensor(value, dtype=torch.long) for value in (ids, attention, labels)]


def autocast():
    return torch.autocast(device_type=DEVICE.type, dtype=torch.float16,
                          enabled=DEVICE.type == "cuda")


@torch.inference_mode()
def target_losses(model, rows):
    model.eval()
    result = []
    for group in batches(rows, EVAL_BATCH):
        ids, attention, labels = (x.to(DEVICE) for x in teacher_batch(group, training=False))
        with autocast():
            logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits
        # Score only reference positions. The logits at t predict token t+1.
        shifted = labels[:, 1:]
        mask = shifted.ne(-100)
        losses = F.cross_entropy(logits[:, :-1][mask].float(), shifted[mask], reduction="none")
        counts = mask.sum(dim=1).tolist()
        result.extend(float(chunk.double().sum().item()) for chunk in losses.split(counts))
    return result


def train_run(condition, seed):
    run_dir = OUT / f"{condition}_seed{seed}"
    run_dir.mkdir(exist_ok=True)
    summary_path = run_dir / "training.json"
    weights = "model.safetensors" if METHOD == "full" else "adapter_model.safetensors"
    if summary_path.exists() and (run_dir / weights).is_file():
        return
    set_seed(seed)
    model = load_base()
    if METHOD == 'lora':
        model = get_peft_model(model, LoraConfig(
            task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["c_attn"],
            fan_in_fan_out=True, bias="none",
        ))
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.01)
    from transformers import get_linear_schedule_with_warmup
    scheduler = get_linear_schedule_with_warmup(
        optimizer, max(1, int(0.05 * UPDATES)), UPDATES)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    stream = shuffled_batches(train_sets[condition], MICROBATCH, seed)
    visited, total_seen, history = set(), 0, []
    successful, overflows = 0, 0
    start = time.perf_counter()
    while successful < UPDATES:
        optimizer.zero_grad(set_to_none=True)
        remaining, step_loss, used_ids = TOKENS_PER_UPDATE, 0.0, set()
        while remaining:
            rows = next(stream)
            ids, attention, labels = teacher_batch(rows, training=True)
            supervised = labels.ne(-100)
            if int(supervised.sum()) > remaining:
                excess = supervised.reshape(-1).nonzero(as_tuple=True)[0][remaining:]
                labels.view(-1)[excess] = -100
            used = int(labels.ne(-100).sum())
            used_ids.update(row["id"] for row, included in
                            zip(rows, labels.ne(-100).any(dim=1).tolist()) if included)
            with autocast():
                loss = model(input_ids=ids.to(DEVICE), attention_mask=attention.to(DEVICE),
                             labels=labels.to(DEVICE), use_cache=False).loss
            scaler.scale(loss * (used / TOKENS_PER_UPDATE)).backward()
            step_loss += float(loss.detach()) * used
            remaining -= used
        scale_before = scaler.get_scale()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < scale_before:
            overflows += 1
            if overflows > 20:
                raise RuntimeError("Too many fp16 overflows; inspect training before continuing.")
            continue
        if scheduler is not None:
            scheduler.step()
        successful += 1
        total_seen += TOKENS_PER_UPDATE
        visited.update(used_ids)
        if successful == 1 or successful % 25 == 0 or successful == UPDATES:
            mean_loss = step_loss / TOKENS_PER_UPDATE
            history.append({"update": successful, "target_tokens": total_seen,
                            "training_nll_nats_per_token": mean_loss})
            print(f"{condition} seed={seed} {successful}/{UPDATES} "
                  f"tokens={total_seen:,} loss={mean_loss:.3f}", flush=True)
    elapsed = time.perf_counter() - start
    val_rows = [row for row in validation if len(row["prompt"]) + len(row["target_ids"]) <= CONTEXT]
    validation_bpb = sum(target_losses(model, val_rows)) / (
        math.log(2) * sum(row["reference_bytes"] for row in val_rows))
    model.save_pretrained(run_dir, safe_serialization=True)
    write_json(summary_path, {
        "condition": condition, "seed": seed, "optimizer_updates": successful,
        "target_tokens": total_seen, "overflow_discarded_target_tokens": overflows * TOKENS_PER_UPDATE,
        "distinct_train_examples": len(visited),
        "trainable_parameters": sum(p.numel() for p in trainable),
        "train_seconds": elapsed, "validation_n": len(val_rows),
        "validation_ce_bits_per_byte": validation_bpb, "history": history,
    })
    del model, trainable, optimizer, scaler
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()



@torch.inference_mode()
def generate(model, rows):
    model.eval()
    output = []
    for group in batches(rows, EVAL_BATCH):
        width = max(len(row["prompt"]) for row in group)
        pad = [width - len(row["prompt"]) for row in group]
        ids = torch.tensor([[EOS] * n + row["prompt"] for n, row in zip(pad, group)],
                           device=DEVICE)
        mask = torch.tensor([[0] * n + [1] * len(row["prompt"]) for n, row in zip(pad, group)],
                            device=DEVICE)
        with autocast():
            continuations = model.generate(
                input_ids=ids, attention_mask=mask, do_sample=False, num_beams=1,
                max_new_tokens=MAX_NEW_TOKENS, eos_token_id=EOS, pad_token_id=EOS,
                use_cache=True,
            )[:, width:].tolist()
        for tokens in continuations:
            stopped = EOS in tokens
            if stopped:
                tokens = tokens[:tokens.index(EOS)]
            text = tokenizer.decode(tokens, skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False).strip()
            output.append((text, len(tokens), not stopped))
    return output


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def score_group(records):
    refs = [[row["reference"] for row in records]]
    hyps = [row["translation"] for row in records]
    return {
        "n": len(records),
        "chrf": CHRF().corpus_score(hyps, refs).score,
        "bleu": BLEU(tokenize="13a").corpus_score(hyps, refs).score,
        "bits_per_byte": sum(row["target_nll_nats"] for row in records)
        / (math.log(2) * sum(row["reference_bytes"] for row in records)),
        "copy_source_chrf": CHRF().corpus_score([row["source"] for row in records], refs).score,
    }


def read_predictions(model, rows):
    guesses, losses = generate(model, rows), target_losses(model, rows)
    return [
        {"id": row["id"], "source": row["source"], "reference": row["target"],
         "source_tokens": row["n_source"], "reference_bytes": row["reference_bytes"],
         "translation": guess, "generated_tokens": count, "hit_generation_limit": limit,
         "target_nll_nats": loss}
        for row, (guess, count, limit), loss in zip(rows, guesses, losses)
    ]


def new_test_rows():
    excluded_sources = {row["source"] for name in split_names for row in raw[name]}
    exclude_ids = {row["id"] for row in raw["test"]}
    selected = []
    for i, pair in enumerate(raw_iwslt("test")):
        source, target = clean(pair["de"]), clean(pair["en"])
        if str(i) not in exclude_ids and source and target and source not in excluded_sources:
            selected.append({"id": str(i), "source": source, "target": target})
            excluded_sources.add(source)
    rng = random.Random(90422)
    groups = {"≤32": [], "33–48": [], ">48": []}
    for row in encode_rows(selected):
        if len(row["prompt"]) + max(MAX_NEW_TOKENS, len(row["target_ids"])) > CONTEXT:
            continue
        length = row["n_source"]
        key = "≤32" if length <= L else ("33–48" if length <= 48 else ">48")
        groups[key].append({**row, "bin": key})
    return [row for label, n in (("≤32", 64), ("33–48", 128), (">48", 128))
            for row in rng.sample(groups[label], 2 if SMOKE else n)]


def score_loaded(condition, seed, rows, output_name):
    run_dir = OUT / f"{condition}_seed{seed}"
    path = run_dir / output_name
    if path.exists():
        result = json.loads(path.read_text(encoding="utf-8"))
        assert [row["id"] for row in result] == [row["id"] for row in rows]
        return result
    set_seed(seed)
    if METHOD == "full":
        model = GPT2LMHeadModel.from_pretrained(run_dir).to(DEVICE)
    else:
        model = PeftModel.from_pretrained(load_base(), run_dir)
    records = read_predictions(model, rows)
    for record, row in zip(records, rows):
        record["bin"] = row["bin"]
    write_json(path, records)
    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return records


def compare(records, bins, bootstrap_seed=906):
    metrics = {}
    for label, keep in bins.items():
        groups = {name: [r for r in records[name] if keep(r)] for name in conditions}
        assert [r["id"] for r in groups["capped"]] == [r["id"] for r in groups["uncapped"]]
        values = {name: score_group(rows) for name, rows in groups.items()}
        metric = CHRF()
        stats = {
            name: np.asarray(metric._extract_corpus_statistics(
                [r["translation"] for r in rows], [[r["reference"] for r in rows]]))
            for name, rows in groups.items()
        }
        n = len(groups["capped"])
        rng = np.random.default_rng(bootstrap_seed)
        boot = []
        for _ in range(1000):
            sample = rng.integers(0, n, n)
            scores = {name: metric._compute_score_from_stats(s[sample].sum(axis=0).tolist()).score
                      for name, s in stats.items()}
            boot.append(scores["uncapped"] - scores["capped"])
        metrics[label] = {
            **values, "gap_chrf": values["uncapped"]["chrf"] - values["capped"]["chrf"],
            "paired_sentence_bootstrap_95_ci": np.quantile(boot, [0.025, 0.975]).tolist(),
        }
    return metrics


def run_pair(method, seed):
    for condition in conditions:
        train_run(condition, seed)
        print("MATCHED_CHECKPOINT", method, seed, condition, flush=True)
    records = {name: score_loaded(name, seed, frozen_test, "test_predictions.json")
               for name in conditions}
    bins = {
        ">32 pooled (primary)": lambda row: row["source_tokens"] > L,
        "≤32": lambda row: row["source_tokens"] <= L,
        "33–48": lambda row: L < row["source_tokens"] <= 48,
        ">48": lambda row: row["source_tokens"] > 48,
    }
    metrics = compare(records, bins)
    write_json(OUT / "metrics.json", metrics)
    primary = metrics[">32 pooled (primary)"]
    values = {"method": method, "seed": seed, "n": primary["capped"]["n"],
              "capped_chrf": primary["capped"]["chrf"], "uncapped_chrf": primary["uncapped"]["chrf"],
              "gap_chrf": primary["gap_chrf"],
              "paired_sentence_ci95": primary["paired_sentence_bootstrap_95_ci"]}
    print("MATCHED_PAIR", json.dumps(values), flush=True)
    return values


record_manifest = json.loads(Path(__file__).with_name("matched_budget_results.json").read_text(encoding="utf-8"))
frozen_test = new_test_rows()
if not SMOKE:
    assert [[r["bin"], r["id"]] for r in frozen_test] == record_manifest["protocol"]["test_ids"]
METHOD = options.method
mode = "smoke" if SMOKE else "reproduction"
OUT = options.run_dir / mode / f"{METHOD}_seed{options.seed}"
OUT.mkdir(parents=True, exist_ok=True)
summary = run_pair(METHOD, options.seed)
write_json(OUT / "primary_result.json", summary)
