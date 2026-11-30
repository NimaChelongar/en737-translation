"""Train a larger from-scratch EN.737 translation Transformer.

Put this file beside train_transformer.py and decode_mbr.py. It uses the same corpus cache
and decoder. The default is a 6-block, width-384 model; --model-size large selects eight
width-512 blocks. Default output roots are runs_medium and runs_large beneath the project.
To size a batch before real training, use --probe-memory [--batch-size 64] with a fresh process.
This standalone file is archived verbatim along with the run configuration and model.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gzip
import hashlib
import io
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.request
from array import array
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from importlib import metadata
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_SIZES = {
    "medium": {"d_model": 384, "n_heads": 6, "n_layers": 6, "d_ff": 1536},
    "large": {"d_model": 512, "n_heads": 8, "n_layers": 8, "d_ff": 2048},
}
DEFAULT_DATA_DIR = PROJECT_DIR / "translation_data"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check-device", action="store_true",
                        help="Run a small GPU matrix multiply and backward pass, then exit.")
    parser.add_argument("--model-size", choices=MODEL_SIZES, default="medium",
                        help="Architecture to train: medium (12.29M) or large (27.42M) at vocabulary 4096.")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Examples per optimizer update (default: 32, matching the tiny baseline).")
    parser.add_argument("--probe-memory", action="store_true",
                        help="Measure peak VRAM on a temporary model with three synthetic batches, then exit.")
    parser.add_argument("--run-root", type=Path,
                        help="Optional output root. Defaults to runs_medium or runs_large beside this file.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="Corpus download cache or directory with train/validation/test.tsv.")
    parser.add_argument("--data-mode", choices=("iwslt", "tsv"), default=None,
                        help="Override the data mode set in DEFAULT_CONFIG.")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.probe_memory and args.check_device:
        parser.error("Choose either --probe-memory or --check-device.")
    return args


# Parse the CLI first so --help works even before installing the numerical libraries.
if __name__ == "__main__":
    cli_options = parse_args()

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader


# Default experiment: all official rows before filtering, four candidates, six epochs.
DEFAULT_CONFIG = {
    "data_mode": "iwslt", "data_dir": str(DEFAULT_DATA_DIR),
    "source_lang": "German", "target_lang": "English",
    "prompt_template": "{source_lang}: {source}\n{target_lang}:",
    "split_seed": 737, "max_train": None, "max_validation": None, "max_test": None,
    "vocab_size": 4096, "context_len": 192, "max_new_tokens": 64,
    **MODEL_SIZES["large"], "dropout": 0.1,
    "batch_size": 32, "epochs": 6, "lr": 0.0005, "weight_decay": 0.01,
    "grad_clip": 1.0, "train_seeds": [17],
    "decode_seeds": [101, 202, 303], "eval_sources": 256, "eval_subset_seed": 8021,
    "k_values": [1, 2, 4, 8], "beam_width": 4, "length_penalty": 0.6,
}
DEFAULT_CONFIG.update(learning_rates=[0.0005, 0.001], dropouts=[0.10, 0.0])


SPLIT_NAMES = ("train", "validation", "test")
IWSLT_SHA256 = {
    "train": "775169702cc226a66b768ab7f3fb22b744ce5a6e037b677e068a9d51c4af9fce",
    "validation": "6c4385add06f6d19de34978cc481e59a1f1b354ceaa2247101629f15c351b6f3",
    "test": "2ed8e9880200bd7adddd9e56664f8607fb1dbbaff18f00bd811ac8378c4e4b94",
}

def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


IWSLT_REVISION = "b12a1d9c35c86684cfb15079c9a2fbb467a23aa1"


def write_json(path, obj):
    """Write one complete, UTF-8 JSON file, keeping the prior version on interruption."""
    temporary = None
    try:
        with NamedTemporaryFile("w", dir=path.parent, prefix=path.name + ".",
                                suffix=".tmp", encoding="utf-8", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(obj, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def print_table(frame):
    print(frame.to_string(index=True))


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    raise RuntimeError(
        f"No supported GPU visible to {sys.executable}. PyTorch {torch.__version__}; "
        f"CUDA build {torch.version.cuda}. Check the PyCharm interpreter, CUDA-enabled "
        "PyTorch installation and GPU driver, then repeat --check-device."
    )


def check_device(device):
    """Exercise GPU kernels and autograd without accessing the dataset or training M2."""
    print(f"Python: {sys.executable} | PyTorch: {torch.__version__} | device: {device}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        print(f"{props.name} | {props.total_memory / 2**30:.2f} GiB | CUDA build {torch.version.cuda}")
    with torch.enable_grad():
        x = torch.randn(64, 64, device=device, requires_grad=True)
        output = (x @ x.T).square().mean()
        output.backward()
    if x.grad is None or not torch.isfinite(x.grad).all().item():
        raise RuntimeError("The GPU kernel test produced a missing or nonfinite gradient.")
    print("GPU matrix multiplication and backward pass succeeded.")


def script_relative(path):
    path = Path(path).expanduser()
    return (PROJECT_DIR / path).resolve() if not path.is_absolute() else path.resolve()


def configure_for_device(device):
    use_amp = device.type == "cuda"
    dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    return use_amp, dtype


def validate_config(cfg):
    if not cfg["train_seeds"] or not cfg["decode_seeds"]:
        raise ValueError("Supply at least one training seed and one decoding seed.")
    for key in ("train_seeds", "decode_seeds", "k_values"):
        if len(set(cfg[key])) != len(cfg[key]):
            raise ValueError(f"{key} must contain distinct entries.")
    if 1 not in cfg["k_values"] or len(cfg["k_values"]) < 2 or min(cfg["k_values"]) < 1:
        raise ValueError("Include k=1 and at least one larger sample count.")
    if min(cfg["eval_sources"], cfg["beam_width"], cfg["max_new_tokens"]) < 1:
        raise ValueError("Evaluation size, beam width and generation limit must be positive.")
    if cfg["max_new_tokens"] >= cfg["context_len"]:
        raise ValueError("Reserve room in the context for the source prompt.")

    if cfg["data_mode"] not in {"iwslt", "tsv"}:
        raise ValueError("Choose iwslt or tsv.")


def initialize_run(cfg, device, run_root):
    versions = {pkg: metadata.version(pkg) for pkg in
                ["torch", "numpy", "pandas", "matplotlib", "pyarrow", "tokenizers", "sacrebleu"]}
    hardware = {"device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                "cuda": torch.version.cuda, "python": platform.python_version(), "platform": platform.platform()}

    device_info = {
        "backend": device.type, "machine_architecture": platform.machine(),
        "cpu_threads_torch": torch.get_num_threads(), "cpu_threads_os": os.cpu_count(),
        "macos_version": platform.mac_ver()[0] or None,
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        device_info.update(
            gpu=properties.name, device_index=torch.cuda.current_device(),
            accelerator_memory_bytes=properties.total_memory,
            compute_capability=list(torch.cuda.get_device_capability(device)),
            gpu_count=torch.cuda.device_count(),
        )
        if getattr(torch.version, "hip", None) is None:
            try:
                reported = subprocess.run(
                    ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                    capture_output=True, text=True, check=True, timeout=4,
                )
                device_info["nvidia_driver_query"] = reported.stdout.strip().splitlines()
            except (OSError, subprocess.SubprocessError):
                device_info["nvidia_driver_query"] = None

    if device.type == "mps":
        try:
            device_info["gpu_host_chip"] = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                text=True, check=True, timeout=4,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            device_info["gpu_host_chip"] = platform.processor() or platform.machine()

    def precision_settings(use_amp, amp_dtype):
        return {
            "parameter_dtype": str(torch.get_default_dtype()),
            "training_and_teacher_forced_autocast": use_amp,
            "autocast_dtype": str(amp_dtype) if use_amp else None,
            "grad_scaling": bool(use_amp and amp_dtype == torch.float16),
            "autoregressive_decode_autocast": False,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else None,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32 if device.type == "cuda" else None,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark if device.type == "cuda" else None,
            "cudnn_deterministic": torch.backends.cudnn.deterministic if device.type == "cuda" else None,
        }

    software_info = {**versions, "python": platform.python_version(),
                     "os": platform.system(),
                     "os_release": platform.release(), "pytorch_git": torch.version.git_version,
                     "cuda_build": torch.version.cuda, "rocm_build": getattr(torch.version, "hip", None),
                     "cudnn_version": torch.backends.cudnn.version() if device.type == "cuda" else None}
    expected_precision = precision_settings(device.type == "cuda", torch.bfloat16 if
                                            device.type == "cuda" and torch.cuda.is_bf16_supported()
                                            else torch.float16)
    identity_data = {"config": cfg, "training_script_sha256": file_sha256(Path(__file__)), "run_namespace": "en737-native-two-stage-v1",
                     "compute": {"hardware": device_info, "software": software_info,
                                 "precision": expected_precision}}
    if cfg["data_mode"] == "iwslt":
        identity_data["iwslt_revision"] = IWSLT_REVISION
    if cfg["data_mode"] == "tsv":
        # Editing a team's split creates a fresh run while keeping earlier results.
        file_hashes = {}
        for split in ("train", "validation", "test"):
            path = Path(cfg["data_dir"]) / f"{split}.tsv"
            if not path.is_file():
                raise FileNotFoundError(f"Place {split}.tsv in {path.parent}, or update --data-dir.")
            with path.open("rb") as source_file:
                file_hashes[split] = hashlib.file_digest(source_file, "sha256").hexdigest()
        identity_data["tsv_sha256"] = file_hashes
    run_key = hashlib.sha256(json.dumps(identity_data, sort_keys=True).encode()).hexdigest()[:12]
    out = run_root / f"full-{run_key}"
    out.mkdir(parents=True, exist_ok=True)
    marker_path = out / "training_complete.json"
    if marker_path.is_file():
        marker = read_json(marker_path)
        if marker.get("run_key") != run_key or marker.get("format_version") != 1:
            raise ValueError(f"Training marker is inconsistent with the current configuration: {marker_path}")
        for relative, expected in marker["input_sha256"].items():
            if file_sha256(out / relative) != expected:
                raise ValueError(f"Completed run has a changed artifact: {out / relative}")
        return out, versions, run_key

    write_json(out / "settings.json", {"profile": "full", **identity_data, "versions": versions,
                                      "hardware": hardware})
    print(f"Device: {hardware['gpu'] or device} | Outputs: {out}")

    # Keep the first settings timestamp across resumes. Repeated launches with the same numerical environment reuse this run.

    repro_dir = out / "reproducibility"
    repro_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(__file__), repro_dir / "train_transformer.py")
    environment_path = repro_dir / "environment.json"
    session_started_utc = datetime.now(timezone.utc).isoformat()
    first_started_utc = session_started_utc
    if environment_path.exists():
        first_started_utc = json.loads(environment_path.read_text(encoding="utf-8"))["run_started_utc"]

    # Stage boundaries can span several sessions. Synchronized timers record active compute.
    run_environment = {
        "run_started_utc": first_started_utc, "session_started_utc": session_started_utc,
        "run_namespace": identity_data["run_namespace"], "run_key": run_key,
        "software": software_info, "hardware": device_info, "precision": expected_precision,
    }
    write_json(environment_path, run_environment)
    return out, versions, run_key


def record_prediction(cfg, out):
    plan = {
        "model": "M2, validation-selected learning rate, dropout and epoch, first listed training seed",
        "contrast": f"chrF-MBR k={max(cfg['k_values'])} versus one ancestral sample",
        "quality_threshold_chrf_points": 1.0, "cost_prediction": "mean paired end-to-end latency ratio > 1.0",
        "controls": ["checkpoint", "source IDs", "prompt", "generation limit", "device",
                     "one source per request", "no key/value cache", "ancestral temperature 1"],
        "repeats": cfg["decode_seeds"], "subset_seed": cfg["eval_subset_seed"],
    }
    write_json(out / "prediction_before_scoring.json", plan)
    print(plan["contrast"], "| predicted gain ≥ 1.0 chrF point, with higher cost")


def clean_sentence(text):
    if not isinstance(text, str):
        raise ValueError(f"Expected a text sentence, received {type(text).__name__}.")
    return " ".join(unicodedata.normalize("NFC", text).split())

def prompt_text(source, cfg):
    return cfg["prompt_template"].format(
        source_lang=cfg["source_lang"], source=source, target_lang=cfg["target_lang"]
    )


def read_iwslt(split, cfg):
    import pyarrow.parquet as pq

    folder = Path(cfg["data_dir"]) / "iwslt2017" / IWSLT_REVISION
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"iwslt2017-{split}.parquet"
    if not path.exists() or file_sha256(path) != IWSLT_SHA256[split]:
        url = (f"https://huggingface.co/datasets/IWSLT/iwslt2017/resolve/"
               f"{IWSLT_REVISION}/iwslt2017-de-en/{path.name}")
        print(f"Fetching IWSLT {split} ...")
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".part", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            with urllib.request.urlopen(url, timeout=120) as response, tmp_path.open("wb") as dest:
                shutil.copyfileobj(response, dest)
            if file_sha256(tmp_path) != IWSLT_SHA256[split]:
                raise ValueError(f"Checksum mismatch for {split}. Rerun this script to retry.")
            tmp_path.replace(path)
        finally:
            tmp_path.unlink(missing_ok=True)
    row_index = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=["translation"]):
        for pair in batch.column(0).to_pylist():
            yield str(row_index), pair["de"], pair["en"]
            row_index += 1

def read_tsv(split, cfg):
    path = Path(cfg["data_dir"]) / f"{split}.tsv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if not {"source", "target"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} needs tab-separated source and target column headers.")
        for i, row in enumerate(reader):
            if None in row or row["source"] is None or row["target"] is None:
                raise ValueError(f"Malformed TSV row {i + 2} in {path}. Quote embedded tabs.")
            row_id = row.get("id")
            yield str(i) if not row_id else row_id, row["source"], row["target"]


def select_parallel_data(cfg):
    mode = cfg["data_mode"]
    if mode == "iwslt" and (cfg["source_lang"], cfg["target_lang"]) != ("German", "English"):
        raise ValueError("Choose TSV input for another language pair.")
    load_split = read_iwslt if mode == "iwslt" else read_tsv
    selected = {}
    data_report = {"data_mode": mode, "splits": {}}
    if mode == "iwslt":
        data_report.update(iwslt_revision=IWSLT_REVISION, parquet_sha256=IWSLT_SHA256)
    seen_earlier = set()
    for offset, split in enumerate(SPLIT_NAMES):
        candidates, seen_here, seen_ids = [], set(), set()
        stats = {"raw_rows": 0, "empty": 0,
                 "repeated_source": 0, "source_in_earlier_split": 0}
        for row_id, source, target in load_split(split, cfg):
            stats["raw_rows"] += 1
            source, target = clean_sentence(source), clean_sentence(target)
            if not source or not target:
                stats["empty"] += 1
                continue
            if source in seen_earlier:
                stats["source_in_earlier_split"] += 1
                continue
            if source in seen_here:
                stats["repeated_source"] += 1
                continue
            if row_id in seen_ids:
                raise ValueError(f"Duplicate id {row_id!r} in {split}. Give each source a unique id.")
            seen_here.add(source)
            seen_ids.add(row_id)
            candidates.append({"id": row_id, "source": source, "target": target})
        random.Random(cfg["split_seed"] + offset).shuffle(candidates)
        limit = cfg[f"max_{split}"]
        if limit is not None and limit < 1:
            raise ValueError(f"max_{split} must be positive or None.")
        rows = candidates[:limit]
        if not rows:
            raise ValueError(f"No examples available in {split} after cleaning and source checks.")
        selected[split] = rows
        stats.update(eligible_before_cap=len(candidates), selected_before_length=len(rows))
        data_report["splits"][split] = stats
        seen_earlier.update(row["source"] for row in rows)

    del candidates, seen_earlier, seen_here, seen_ids
    print("Prompt an inference method will receive:")
    print(repr(prompt_text(selected["train"][0]["source"], cfg)))
    return selected, data_report


@dataclass
class TextCodec:
    cfg: dict
    tokenizer: object
    pad_id: int
    bos_id: int
    eos_id: int

    @classmethod
    def from_tokenizer(cls, cfg, tokenizer):
        tokenizer.encode_special_tokens = True
        ids = [tokenizer.token_to_id(s) for s in ("<|pad|>", "<|bos|>", "<|eos|>")]
        if any(i is None for i in ids) or len(set(ids)) != 3:
            raise ValueError("The tokenizer must define distinct PAD, BOS and EOS IDs.")
        return cls(cfg, tokenizer, *ids)

    @property
    def vocab_size(self):
        return self.tokenizer.get_vocab_size()

    @property
    def prompt_limit(self):
        return self.cfg["context_len"] - self.cfg["max_new_tokens"]

    def prompt_ids(self, source):
        return [self.bos_id, *self.tokenizer.encode(prompt_text(source, self.cfg)).ids]

    def encode_prompt(self, source):
        source = clean_sentence(source)
        if not source:
            raise ValueError("Enter a nonempty source sentence.")
        ids = self.prompt_ids(source)
        if len(ids) > self.prompt_limit:
            raise ValueError(f"Prompt has {len(ids)} tokens; the configured limit is {self.prompt_limit}.")
        return ids

    def target_ids(self, text):
        return [*self.tokenizer.encode(" " + text).ids, self.eos_id]

    def decode_target(self, ids):
        tokens = [int(token) for token in ids]
        if self.eos_id in tokens:
            tokens = tokens[:tokens.index(self.eos_id)]
        return self.tokenizer.decode(tokens, skip_special_tokens=True).strip()


def fit_tokenizer(cfg, out, versions, selected, data_report):
    repro_dir = out / "reproducibility"
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    special_tokens = ["<|pad|>", "<|bos|>", "<|eos|>"]
    if cfg["vocab_size"] < 256 + len(special_tokens):
        raise ValueError("vocab_size must accommodate the 256 bytes and three special tokens.")
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=cfg["vocab_size"], min_frequency=2, special_tokens=special_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
    )

    def training_texts():
        for row in selected["train"]:
            yield prompt_text(row["source"], cfg)
            yield " " + row["target"]

    # Save the full tokenizer input before applying the model context limit. These rows are in
    # actual BPE fit order. Each row contributes two strings, first prompt then continuation.
    # Gzip has a fixed timestamp so an unchanged ordered input has an unchanged file digest.

    tokenizer_pairs_path = repro_dir / "tokenizer_training_pairs.tsv.gz"
    with tempfile.NamedTemporaryFile(dir=repro_dir, delete=False) as tmp_file:
        temporary_pairs_path = Path(tmp_file.name)
    try:
        with temporary_pairs_path.open("wb") as raw_file:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_file, compresslevel=4, mtime=0) as packed:
                with io.TextIOWrapper(packed, encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
                    writer.writerow(["id", "source", "target", "prompt", "continuation"])
                    for row in selected["train"]:
                        writer.writerow([row["id"], row["source"], row["target"],
                                         prompt_text(row["source"], cfg), " " + row["target"]])
        os.replace(temporary_pairs_path, tokenizer_pairs_path)
    finally:
        temporary_pairs_path.unlink(missing_ok=True)
    data_report["tokenizer_training_pairs"] = {
        "path": tokenizer_pairs_path.relative_to(out).as_posix(), "rows": len(selected["train"]),
        "strings_per_row": 2, "sha256": file_sha256(tokenizer_pairs_path),
        "order": "file order; prompt followed by continuation for each row",
    }
    # A compatible restart restores the fitted vocabulary and merges, including their exact IDs.
    tokenizer_path = out / "tokenizer.json"
    fit_state_path = repro_dir / "tokenizer_fit_state.json"
    fit_spec = {
        "input_sha256": data_report["tokenizer_training_pairs"]["sha256"],
        "fit_settings": {"library_version": versions["tokenizers"], "model": "BPE",
                         "pre_tokenizer": "ByteLevel(add_prefix_space=False)", "decoder": "ByteLevel",
                         "initial_alphabet": "all 256 ByteLevel bytes", "vocab_size": cfg["vocab_size"],
                         "min_frequency": 2, "special_tokens": special_tokens,
                         "encode_special_tokens": True},
    }
    def compatible_tokenizer():
        if not fit_state_path.is_file() or not tokenizer_path.is_file():
            return None
        try:
            state = json.loads(fit_state_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        if not isinstance(state, dict) or any(state.get(k) != v for k, v in fit_spec.items()):
            return None
        saved_bytes = tokenizer_path.read_bytes()
        if state.get("output_sha256") != hashlib.sha256(saved_bytes).hexdigest():
            return None
        return Tokenizer.from_str(saved_bytes.decode("utf-8"))

    cached_tokenizer = compatible_tokenizer()
    if cached_tokenizer is None:
        tokenizer.train_from_iterator(training_texts(), trainer=trainer, length=2 * len(selected["train"]))
        tokenizer.encode_special_tokens = True
        with tempfile.TemporaryDirectory(dir=out) as tmp_dir:
            temporary_json = Path(tmp_dir) / "tokenizer.json"
            temporary_state = Path(tmp_dir) / "tokenizer_fit_state.json"
            tokenizer.save(str(temporary_json))
            write_json(temporary_state, {**fit_spec, "output_sha256": file_sha256(temporary_json)})
            # A crash between replacements leaves an unverifiable pair, which is rebuilt on restart.
            os.replace(temporary_json, tokenizer_path)
            os.replace(temporary_state, fit_state_path)
        print("Fitted and saved tokenizer.")
    else:
        tokenizer = cached_tokenizer
        print("Restored tokenizer from a verified, matching fit.")
    # Treat marker spellings inside user text as ordinary characters. We insert controls by ID.
    tokenizer.encode_special_tokens = True

    codec = TextCodec.from_tokenizer(cfg, tokenizer)
    print("Vocabulary:", codec.vocab_size, "| PAD, BOS, EOS:", codec.pad_id, codec.bos_id, codec.eos_id)
    print("Available prompt positions including BOS:", codec.prompt_limit)
    return codec


@dataclass
class ParallelData:
    encoded: dict
    splits: dict
    data_signature: str
    codec: TextCodec


def prepare_data(cfg, out, versions):
    selected, data_report = select_parallel_data(cfg)
    codec = fit_tokenizer(cfg, out, versions, selected, data_report)
    id_storage = "H" if codec.vocab_size <= 65_536 else "I"
    splits = {name: [] for name in SPLIT_NAMES}
    encoded = {name: [] for name in SPLIT_NAMES}
    shared_dir = out / "shared_splits"
    shared_dir.mkdir(parents=True, exist_ok=True)
    data_digest = hashlib.sha256()
    data_report["tokenizer_sha256"] = file_sha256(out / "tokenizer.json")
    data_digest.update(data_report["tokenizer_sha256"].encode())
    for split in SPLIT_NAMES:
        stats = data_report["splits"][split]
        stats.update(prompt_too_long=0, pair_too_long_for_ce=0)
        for row in selected.pop(split):
            p = codec.prompt_ids(row["source"])
            if len(p) > codec.prompt_limit:
                stats["prompt_too_long"] += 1
                continue
            t = codec.target_ids(row["target"])
            if split == "train":
                p, t = array(id_storage, p), array(id_storage, t)
            if len(p) + len(t) <= cfg["context_len"]:
                encoded[split].append((p, t))
            else:
                stats["pair_too_long_for_ce"] += 1
                if split == "train":
                    continue
            entry = {**row, "prompt_ids": p, "target_ids": t}
            splits[split].append(entry)
            record = [split, row["id"], row["source"], row["target"], list(p), list(t)]
            data_digest.update((json.dumps(record, ensure_ascii=False) + "\n").encode())
        if not encoded[split]:
            raise ValueError(f"No complete {split} pairs fit. Increase context_len, reduce "
                             "max_new_tokens, or select more examples.")
        with (shared_dir / f"{split}.tsv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["id", "source", "target"], delimiter="\t",
                                    extrasaction="ignore")
            writer.writeheader()
            writer.writerows(splits[split])
        stats.update(retained_rows=len(splits[split]), complete_pairs_for_ce=len(encoded[split]))
        print(f"{split:10} selected={stats['selected_before_length']:6}  "
              f"retained={len(splits[split]):6}  full pairs for CE={len(encoded[split]):6}")
    data_signature = data_digest.hexdigest()
    data_report.update(data_signature=data_signature, vocabulary_size=codec.vocab_size,
                       context_len=cfg["context_len"], max_new_tokens=cfg["max_new_tokens"])
    (out / "data_report.json").write_text(json.dumps(data_report, indent=2), encoding="utf-8")
    example = splits["train"][0]
    assert codec.encode_prompt(example["source"]) == list(example["prompt_ids"])
    assert codec.decode_target(example["target_ids"]) == example["target"]
    print("One training pair\n", prompt_text(example["source"], cfg), example["target"])
    print("Data and tokenizer SHA-256:", data_signature)
    # Later stages need token IDs for training and complete text only for held-out splits.
    del splits["train"]
    return ParallelData(encoded, splits, data_signature, codec)


# M2 uses learned positions, causal attention and tied embedding/output weights.
class TransformerBlock(nn.Module):
    def __init__(self, width, heads, ff_width, dropout):
        super().__init__()
        if width % heads:
            raise ValueError("d_model must be divisible by n_heads.")
        self.heads = heads
        self.head_width = width // heads
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attn_out = nn.Linear(width, width)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, ff_width), nn.GELU(), nn.Linear(ff_width, width)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        b, t, width = x.shape
        qkv = self.qkv(self.attn_norm(x)).view(b, t, 3, self.heads, self.head_width)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        z = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        z = z.transpose(1, 2).contiguous().view(b, t, width)
        x = x + self.dropout(self.attn_out(z))
        return x + self.dropout(self.ff(self.ff_norm(x)))


class TinyGPT(nn.Module):
    def __init__(self, cfg, vocab_size, dropout=None):
        super().__init__()
        width = cfg["d_model"]
        dropout = cfg["dropout"] if dropout is None else dropout
        self.max_context = cfg["context_len"]
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.position_embedding = nn.Embedding(self.max_context, width)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.Sequential(*[
            TransformerBlock(width, cfg["n_heads"], cfg["d_ff"], dropout)
            for _ in range(cfg["n_layers"])
        ])
        self.final_norm = nn.LayerNorm(width)
        for layer in self.modules():
            if isinstance(layer, (nn.Embedding, nn.Linear)):
                nn.init.normal_(layer.weight, mean=0.0, std=0.02)
                if isinstance(layer, nn.Linear):
                    nn.init.zeros_(layer.bias)

    def hidden(self, ids):
        if ids.size(1) > self.max_context:
            raise ValueError("Input exceeds the model's position table.")
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.token_embedding(ids) + self.position_embedding(positions)
        return self.final_norm(self.blocks(self.dropout(x)))

    def project(self, hidden):
        return F.linear(hidden, self.token_embedding.weight)

    def forward(self, ids):
        return self.project(self.hidden(ids))

    def next_logits(self, ids):
        # All prefixes in a generation batch end in the final input column.
        return self.project(self.hidden(ids)[:, -1])


IGNORE = -100


def collate_targets(examples, pad_id):
    # An example contains (prompt_ids including BOS, target_ids including EOS).
    width = max(len(prompt) + len(target) - 1 for prompt, target in examples)
    inputs = torch.full((len(examples), width), pad_id, dtype=torch.long)
    labels = torch.full_like(inputs, IGNORE)
    prompt_count = sum(len(prompt) for prompt, _ in examples)
    target_count = sum(len(target) for _, target in examples)
    for i, (prompt, target) in enumerate(examples):
        stop = len(prompt) + len(target) - 1
        inputs[i, :stop] = torch.tensor([*prompt, *target[:-1]], dtype=torch.long)
        labels[i, len(prompt) - 1:stop] = torch.tensor(target, dtype=torch.long)
    return inputs, labels, prompt_count, target_count


def make_loader(examples, cfg, device, pad_id, shuffle_seed=None):
    if not examples:
        raise ValueError("The split has no context-fitting examples for cross-entropy.")
    generator = None
    if shuffle_seed is not None:
        generator = torch.Generator().manual_seed(shuffle_seed)
    return DataLoader(
        examples, batch_size=cfg["batch_size"], collate_fn=partial(collate_targets, pad_id=pad_id),
        shuffle=shuffle_seed is not None, generator=generator, num_workers=0,
        pin_memory=(device.type == "cuda"),
    )


def check_model_and_labels(cfg, data):
    bos_id, eos_id = data.codec.bos_id, data.codec.eos_id
    # Deliberately use unequal example lengths so one label is padding.
    x_demo, y_demo, _, _ = collate_targets([
        ([bos_id, 4, 5], [6, eos_id]), ([bos_id, 4], [eos_id])
    ], data.codec.pad_id)
    assert y_demo[0].tolist() == [IGNORE, IGNORE, 6, eos_id]
    assert y_demo[1].tolist() == [IGNORE, eos_id, IGNORE, IGNORE]
    probe = TinyGPT(cfg, data.codec.vocab_size).eval()
    parameter_count = sum(p.numel() for p in probe.parameters() if p.requires_grad)
    with torch.no_grad():
        original = probe(x_demo[:1])
        modified = x_demo[:1].clone()
        modified[0, -1] = eos_id
        torch.testing.assert_close(probe(modified)[:, :-1], original[:, :-1])
        torch.testing.assert_close(probe.next_logits(x_demo[:1]), original[:, -1])
    del probe
    print("Label alignment, padding and causal attention checks passed.")
    targets_per_epoch = sum(len(t) for p, t in data.encoded["train"])
    positions_per_epoch = sum(len(p) + len(t) - 1 for p, t in data.encoded["train"])
    print(f"Planned per seed for {cfg['epochs']} epochs: "
          f"{cfg['epochs'] * targets_per_epoch:,} supervised target tokens and "
          f"{cfg['epochs'] * positions_per_epoch:,} nonpadding input positions.")
    print(f"M2 trainable parameters: {parameter_count:,} | vocabulary: {data.codec.vocab_size:,}")
    return parameter_count


# Training loss and accuracy
# Cross-entropy (CE) is the mean negative log probability of the correct target token in nats. Lower is better; zero is ideal.
# Perplexity is exp(CE); lower is better, with an ideal value of 1. Compare using the same tokenizer and data.
# Top-1 accuracy is correct next-token predictions / scored target tokens. Higher is better. The model sees the true target prefix.

# A pass is one whole train/validation/test traversal. The clock includes collation, transfer,
# forward/loss/accuracy and, for training, backward + optimizer. Initialization and checkpoint I/O
# fall outside these windows. GPU synchronization prevents undercounting asynchronous work.
# Throughput = actual nonpadding input positions or supervised target tokens / elapsed seconds.
# Higher throughput and lower time are preferable at equal data, model, precision and hardware.
# CUDA memory uses process-level PyTorch allocator peaks in MiB (2**20 bytes). Allocated tracks
# live tensors; reserved includes the caching pool, which may carry over from earlier passes.
# Peaked counters start from memory already in use. Blank memory on CPU/MPS means unmeasured.

def synchronize_model_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def start_model_pass(device):
    synchronize_model_device(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    return time.perf_counter()


def model_pass_profile(device, start, n_inputs, n_targets):
    synchronize_model_device(device)
    elapsed = time.perf_counter() - start
    allocated = reserved = None
    if device.type == "cuda":
        allocated = torch.cuda.max_memory_allocated(device) / 2**20
        reserved = torch.cuda.max_memory_reserved(device) / 2**20
    return {
        "seconds": elapsed, "input_tokens_per_s": n_inputs / elapsed,
        "target_tokens_per_s": n_targets / elapsed,
        "peak_allocated_mib": allocated, "peak_reserved_mib": reserved,
    }


# Interpreting the training log
# CE (nats/target token) shows how much probability the model assigns to human reference tokens.
# A validation CE of 0 would mean probability 1 for every correct token. The grid selects the
# smallest validation CE. A widening train/validation gap can indicate overfitting.
# Perplexity e.g. 4 means a geometric mean correct-token probability of 1/4. Compare on the
# same tokenizer and split. Accuracy is top-1 agreement given the true prefix (100% is ideal).
# Data counts, parameters, epoch number and seeds describe the experiment and have no ideal value.
# Target tokens measure supervision. Input tokens measure positions processed after the causal
# shift, excluding padding. The budget-to-best stops at the chosen epoch. The full budget also
# includes later epochs. All-search budget additionally includes every other candidate and seed.
# Train/validation seconds and peak memory measure cost (lower at equal quality is preferable).
# Tokens/s measures throughput (higher at the same model, precision and workload is preferable).


def run_pass(net, examples, cfg, device, pad_id, optimizer=None, scaler=None, shuffle_seed=None, accuracy=False):
    use_amp, amp_dtype = configure_for_device(device)
    started = start_model_pass(device)
    training = optimizer is not None
    net.train(training)
    nll_sum = torch.zeros((), dtype=torch.float64, device="cpu" if device.type == "mps" else device)
    correct = torch.zeros((), dtype=torch.int64, device=device) if accuracy else None
    prompt_count = target_count = 0
    for inputs, labels, n_prompt, n_target in make_loader(examples, cfg, device, pad_id, shuffle_seed):
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                # Expose the full prompt as context, project only supervised hidden states.
                keep = labels.ne(IGNORE)
                logits = net.project(net.hidden(inputs)[keep])
                batch_nll = F.cross_entropy(logits.float(), labels[keep], reduction="sum")
            if training:
                scaler.scale(batch_nll / n_target).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(net.parameters(), cfg["grad_clip"])
                scaler.step(optimizer)
                scaler.update()
        if accuracy:
            correct += (logits.detach().argmax(dim=-1) == labels[keep]).sum()
        nll_sum += batch_nll.detach().to(device=nll_sum.device, dtype=nll_sum.dtype)
        prompt_count += n_prompt
        target_count += n_target
    ce = nll_sum.item() / target_count
    if not math.isfinite(ce):
        raise FloatingPointError("Nonfinite cross-entropy. Check the learning rate and AMP settings.")
    scored = {}
    if accuracy:
        correct_count = int(correct.item())
        scored = {"correct_target_tokens": correct_count, "top1_pct": 100 * correct_count / target_count}
    return {
        **model_pass_profile(device, started, prompt_count + target_count - len(examples), target_count),
        **scored, "ce": ce, "ppl": math.exp(ce), "examples": len(examples),
        "prompt_tokens": prompt_count, "target_tokens": target_count,
        "input_tokens": prompt_count + target_count - len(examples),
    }


def plan_search(cfg, out, device, data):
    use_amp, amp_dtype = configure_for_device(device)
    FIXED_MODEL_KEYS = ("d_model", "n_heads", "n_layers", "d_ff", "context_len",
                        "batch_size", "epochs", "weight_decay", "grad_clip")
    fixed_settings = {
        "model_revision": 1, "checkpoint_revision": 2, "profiling_revision": 1, "data_signature": data.data_signature, "vocab_size": data.codec.vocab_size,
        "torch_version": str(torch.__version__), "amp": str(amp_dtype) if use_amp else "off",
        "device": torch.cuda.get_device_name(device) if use_amp else str(device),
        **{key: cfg[key] for key in FIXED_MODEL_KEYS},
    }
    rates = list(map(float, cfg["learning_rates"]))
    dropouts = list(map(float, cfg["dropouts"]))
    if not rates or not all(math.isfinite(r) and r > 0 for r in rates) or len(set(rates)) != len(rates):
        raise ValueError("learning_rates must contain distinct finite positive values.")
    if not dropouts or not all(0 <= d < 1 for d in dropouts) or len(set(dropouts)) != len(dropouts):
        raise ValueError("dropouts must contain distinct probabilities in [0, 1).")
    if cfg["epochs"] < 1 or not cfg["train_seeds"] or len(set(cfg["train_seeds"])) != len(cfg["train_seeds"]):
        raise ValueError("Use positive epochs and at least one distinct training seed.")
    grid = [{"candidate": i, "lr": lr, "dropout": dropout}
            for i, (lr, dropout) in enumerate(product(rates, dropouts), start=1)]
    hpo_plan = {
        "fixed_settings": fixed_settings, "candidates": grid, "train_seeds": cfg["train_seeds"],
        "selection": "minimum mean across seeds of within-seed minimum validation target-token CE",
        "ties": "first epoch within seed; first candidate in declared grid across candidates",
        "decoding_checkpoint_seed": cfg["train_seeds"][0],
        "train_pairs": len(data.encoded["train"]), "validation_ce_pairs": len(data.encoded["validation"]),
    }
    (out / "hpo_plan.json").write_text(json.dumps(hpo_plan, indent=2))

    return grid, fixed_settings, hpo_plan


def trial_location(settings, out):
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    return digest, out / f"m2_{digest}"


def save_epoch_checkpoint(snapshot, path):
    # A unique sibling makes replacement atomic on the same filesystem. A failed write
    # leaves the last complete checkpoint in place. Both weights and timings commit together.
    temporary = None
    try:
        with NamedTemporaryFile(mode="wb", dir=path.parent, prefix=path.name + ".",
                                suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            torch.save(snapshot, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_epoch_checkpoint(path, identity, seed, cfg):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state.get("checkpoint_revision") != 2 or state.get("identity") != identity
            or state.get("seed") != seed):
        raise ValueError(f"Checkpoint format or settings differ at {path}.")
    history = state["history"]
    epochs = [row["epoch"] for row in history]
    if (not epochs or len(epochs) > cfg["epochs"] or epochs != list(range(1, len(epochs) + 1))
            or any(row["seed"] != seed for row in history)):
        raise ValueError(f"Inconsistent completed-epoch history at {path}.")
    for row in history:
        for split in ("train", "val"):
            seconds = row[f"{split}_seconds"]
            if not math.isfinite(seconds) or seconds <= 0 or row[f"{split}_target_tokens"] < 1:
                raise ValueError(f"Invalid recorded {split} time or token budget at {path}.")
        if not math.isfinite(row["val_ce"]):
            raise ValueError(f"Invalid validation CE at {path}.")
    best = min(history, key=lambda row: row["val_ce"])
    if state["best_epoch"] != best["epoch"] or state["best_val"] != best["val_ce"]:
        raise ValueError(f"Stored best epoch disagrees with validation history at {path}.")
    return state


def train_seed(seed, settings, identity, directory, cfg, device, data):
    use_amp, amp_dtype = configure_for_device(device)
    torch.manual_seed(seed)
    net = TinyGPT(cfg, data.codec.vocab_size, dropout=settings["dropout"]).to(device)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=settings["lr"], weight_decay=cfg["weight_decay"]
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    history, best_model, best_epoch = [], None, None
    best_val = float("inf")
    path = directory / f"seed_{seed}.pt"
    if path.exists():
        state = read_epoch_checkpoint(path, identity, seed, cfg)
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history, best_model = state["history"], state["best_model"]
        best_val, best_epoch = state["best_val"], state["best_epoch"]
        del state
        print(f"Seed {seed}: loaded {len(history)} completed epochs.")

    for epoch in range(len(history) + 1, cfg["epochs"] + 1):
        # Reset the per-epoch streams so a restarted epoch gets the same shuffle/dropout seed.
        epoch_seed = seed + 1_000_003 * epoch
        torch.manual_seed(epoch_seed)
        train = run_pass(net, data.encoded["train"], cfg, device, data.codec.pad_id, optimizer, scaler, epoch_seed, accuracy=True)
        val = run_pass(net, data.encoded["validation"], cfg, device, data.codec.pad_id, accuracy=True)
        row = {"seed": seed, "epoch": epoch,
               "train_plus_val_seconds": train["seconds"] + val["seconds"]}
        row.update({f"train_{key}": value for key, value in train.items()})
        row.update({f"val_{key}": value for key, value in val.items()})
        history.append(row)
        if val["ce"] < best_val:
            best_val, best_epoch = val["ce"], epoch
            best_model = {k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()}
        snapshot = {
            "checkpoint_revision": 2, "identity": identity, "seed": seed, "model": net.state_dict(),
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "history": history, "best_model": best_model,
            "best_epoch": best_epoch, "best_val": best_val,
        }
        save_epoch_checkpoint(snapshot, path)
        print(f"Seed {seed} | epoch {epoch}/{cfg['epochs']} | "
              f"train CE {train['ce']:.3f} | val CE {val['ce']:.3f} | "
              f"train {train['seconds']:.1f}s | validation {val['seconds']:.1f}s | "
              f"{train['target_tokens_per_s']:,.0f} supervised train tokens/s")
    return history, best_epoch


# Run-level throughput uses total tokens divided by total seconds. Max memory is the largest
# observed process allocator peak within that phase. Full covers every epoch; to-best stops
# immediately after that seed's validation-selected epoch. Reruns read historical clocks.
def phase_summary(frame):
    fields = {"train_plus_val_seconds": float(frame["train_plus_val_seconds"].sum())}
    for phase in ("train", "val"):
        seconds = float(frame[f"{phase}_seconds"].sum())
        fields[f"{phase}_seconds"] = seconds
        for kind in ("input_tokens", "target_tokens"):
            fields[f"{phase}_{kind}_per_s"] = float(frame[f"{phase}_{kind}"].sum()) / seconds
        for kind in ("peak_allocated_mib", "peak_reserved_mib"):
            observed = frame[f"{phase}_{kind}"].dropna()
            fields[f"{phase}_{kind}"] = float(observed.max()) if len(observed) else None
    return fields


def run_search(cfg, device, out, data, parameter_count):
    import pandas as pd
    import matplotlib.pyplot as plt

    grid, fixed_settings, hpo_plan = plan_search(cfg, out, device, data)
    history_frames = []
    trial_rows = []
    for candidate in grid:
        number, rate, dropout = candidate["candidate"], candidate["lr"], candidate["dropout"]
        settings = {**fixed_settings, "lr": rate, "dropout": dropout}
        trial_id, directory = trial_location(settings, out)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "settings.json").write_text(json.dumps(settings, indent=2))
        print(f"Candidate {number}/{len(grid)} | learning rate {rate:g} | dropout {dropout:g}")
        local_frames = []
        for seed in cfg["train_seeds"]:
            history, best_epoch = train_seed(seed, settings, trial_id, directory, cfg, device, data)
            frame = pd.DataFrame(history).assign(**candidate, checkpoint_dir=directory.name)
            local_frames.append(frame)
            epoch_row = frame.loc[frame.epoch == best_epoch].iloc[0]
            result = {
                **candidate, "seed": seed, "best_epoch": best_epoch,
                "completed_epochs": len(frame), "best_train_ce": float(epoch_row.train_ce),
                "best_val_ce": float(epoch_row.val_ce), "best_val_ppl": float(epoch_row.val_ppl),
                "validation_target_tokens": int(epoch_row.val_target_tokens),
                "trainable_parameters": parameter_count, "checkpoint_dir": directory.name,
            }
            for unit in ("prompt_tokens", "target_tokens", "input_tokens"):
                counts = frame[f"train_{unit}"]
                result[f"full_{unit}"] = int(counts.sum())
                result[f"to_best_{unit}"] = int(counts[frame.epoch <= best_epoch].sum())
            for name, window in (("full", frame), ("to_best", frame[frame.epoch <= best_epoch])):
                result.update({f"{name}_{key}": value for key, value in phase_summary(window).items()})
            trial_rows.append(result)
        candidate_history = pd.concat(local_frames, ignore_index=True)
        candidate_history.to_csv(directory / "training_history.csv", index=False)
        history_frames.append(candidate_history)

    hpo_history = pd.concat(history_frames, ignore_index=True)
    hpo_trials = pd.DataFrame(trial_rows)
    for budget in ("full_prompt_tokens", "full_target_tokens", "full_input_tokens",
                   "completed_epochs", "validation_target_tokens"):
        if hpo_trials[budget].nunique() != 1:
            raise AssertionError(f"Grid candidates or training seeds differ on {budget}.")
    hpo_results = hpo_trials.groupby(["candidate", "lr", "dropout"], as_index=False, sort=False).agg(
        train_seeds=("seed", "size"), mean_best_val_ce=("best_val_ce", "mean"),
        sd_best_val_ce=("best_val_ce", "std"), mean_best_val_ppl=("best_val_ppl", "mean"),
        full_target_tokens_per_seed=("full_target_tokens", "first"),
        train_seconds_all_seeds=("full_train_seconds", "sum"),
        val_seconds_all_seeds=("full_val_seconds", "sum"),
        train_plus_val_seconds_all_seeds=("full_train_plus_val_seconds", "sum"),
    ).sort_values(["mean_best_val_ce", "candidate"], ignore_index=True)
    hpo_history.to_csv(out / "hpo_history.csv", index=False)
    hpo_trials.to_csv(out / "hpo_trials.csv", index=False)
    hpo_results.to_csv(out / "hpo_results.csv", index=False)
    print_table(hpo_results)
    print(f"Entire search: {hpo_trials.full_target_tokens.sum():,} supervised target tokens")
    # Validation CE curves show the arithmetic mean over the configured training seeds.
    # Each line uses the same fixed training budget; lower validation CE is better.
    curve_data = (hpo_history.groupby(["candidate", "lr", "dropout", "epoch"], as_index=False)
                  .agg(mean_val_ce=("val_ce", "mean"), sd_val_ce=("val_ce", "std")))
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for (cid, rate, drop), series in curve_data.groupby(["candidate", "lr", "dropout"], sort=True):
        x = series["epoch"].to_numpy()
        y = series["mean_val_ce"].to_numpy()
        line, = ax.plot(x, y, marker="o", linewidth=2.4, label=f"lr {rate:g}, dropout {drop:g}")
        if series["sd_val_ce"].notna().all():
            sd = series["sd_val_ce"].to_numpy()
            ax.fill_between(x, y - sd, y + sd, alpha=.12, color=line.get_color())
    ax.set(title="Validation loss across training configurations", xlabel="Epoch",
           ylabel="Target cross-entropy (nats/token)")
    ax.set_xticks(sorted(curve_data.epoch.unique()))
    ax.grid(axis="y", alpha=.24)
    ax.legend(frameon=False)
    for extension in ("png", "pdf"):
        fig.savefig(out / f"hpo_validation_curves.{extension}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return hpo_results, hpo_trials, hpo_history, fixed_settings, hpo_plan


def select_winner(cfg, out, hpo_results, hpo_trials, hpo_history, fixed_settings, hpo_plan):
    import pandas as pd
    import matplotlib.pyplot as plt

    winner_row = hpo_results.iloc[0]
    winner_id = int(winner_row.candidate)
    winner_settings = {**fixed_settings, "lr": float(winner_row.lr),
                       "dropout": float(winner_row.dropout)}
    winner_identity, model_dir = trial_location(winner_settings, out)
    winner_trials = hpo_trials.loc[hpo_trials.candidate == winner_id].copy()
    winner_manifest = {
        "candidate": winner_id, "settings": winner_settings,
        "selection_rule": hpo_plan["selection"], "tie_break": hpo_plan["ties"],
        "mean_best_val_ce": float(winner_row.mean_best_val_ce),
        "best_epochs": {str(row.seed): int(row.best_epoch) for row in winner_trials.itertuples()},
        "checkpoint_dir": model_dir.name, "checkpoint_seed_for_decoding": cfg["train_seeds"][0],
        "full_target_tokens_all_candidates_all_seeds": int(hpo_trials.full_target_tokens.sum()),
        "full_target_tokens_winner_all_seeds": int(winner_trials.full_target_tokens.sum()),
        "all_search_train_seconds": float(hpo_trials.full_train_seconds.sum()),
        "all_search_validation_seconds": float(hpo_trials.full_val_seconds.sum()),
        "all_search_train_plus_val_seconds": float(hpo_trials.full_train_plus_val_seconds.sum()),
    }
    (out / "hpo_winner.json").write_text(json.dumps(winner_manifest, indent=2))
    training_history = hpo_history.loc[hpo_history.candidate == winner_id].reset_index(drop=True)

    print(f"Locked candidate {winner_id}: lr={winner_settings['lr']:g}, "
          f"dropout={winner_settings['dropout']:g}, mean validation CE={winner_row.mean_best_val_ce:.4f}")
    # Cost windows sum the recorded active train and validation passes, including completed
    # work restored from checkpoints. Data preparation, checkpoint I/O, shutdown time and
    # discarded partial epochs are excluded. Throughput is weighted by actual token counts.
    decode_seed = winner_manifest["checkpoint_seed_for_decoding"]
    decode_best_epoch = winner_manifest["best_epochs"][str(decode_seed)]
    deployed_history = training_history.loc[training_history.seed == decode_seed].sort_values("epoch")
    cost_windows = [
        ("Whole search, all candidates and seeds", hpo_history),
        ("Winning configuration, all seeds", training_history),
        ("Deployed seed, all epochs", deployed_history),
        ("Deployed seed, through selected epoch", deployed_history[deployed_history.epoch <= decode_best_epoch]),
    ]
    cost_rows = []
    for label, window in cost_windows:
        cost_rows.append({
            "scope": label, "candidate_seed_epochs": len(window),
            "train_prompt_tokens": int(window.train_prompt_tokens.sum()),
            "train_target_tokens": int(window.train_target_tokens.sum()),
            "train_input_tokens": int(window.train_input_tokens.sum()),
            "validation_target_tokens": int(window.val_target_tokens.sum()),
            **phase_summary(window),
        })
    training_cost_summary = pd.DataFrame(cost_rows)
    training_cost_summary.to_csv(out / "training_cost_summary.csv", index=False)
    print_table(training_cost_summary[["scope", "train_target_tokens", "train_seconds", "val_seconds",
                                   "train_target_tokens_per_s", "train_peak_allocated_mib",
                                   "train_peak_reserved_mib"]].round(2))

    # Curves correspond to the exact seed used by the translation demonstration. A star marks
    # the checkpoint chosen by minimum validation CE. Accuracy is teacher-forced token accuracy
    # including EOS. Higher is better. A falling train CE with a rising validation CE can reveal
    # overfitting; the decision rule always uses validation CE.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    best_row = deployed_history.loc[deployed_history.epoch == decode_best_epoch].iloc[0]
    for ax, field, title, ylabel in (
        (axes[0], "ce", "Next-token loss", "Cross-entropy (nats/token)"),
        (axes[1], "top1_pct", "Next-token accuracy", "Teacher-forced accuracy (%)"),
    ):
        for split, name, color in (("train", "Training", "#2166ac"), ("val", "Validation", "#b35806")):
            ax.plot(deployed_history.epoch, deployed_history[f"{split}_{field}"], marker="o",
                    color=color, linewidth=2.5, label=name)
        ax.scatter([decode_best_epoch], [best_row[f"val_{field}"]], marker="*", s=200,
                   color="#272727", zorder=4, label="Selected epoch")
        ax.set(title=title, xlabel="Epoch", ylabel=ylabel)
        ax.set_xticks(deployed_history.epoch)
        if field == "top1_pct":
            ax.set_ylim(0, 101)
        ax.grid(axis="y", alpha=.24)
    axes[0].legend(frameon=False)
    fig.suptitle(f"Selected Transformer · training seed {decode_seed}", fontsize=15, fontweight="bold")
    for extension in ("png", "pdf"):
        fig.savefig(out / f"training_curves.{extension}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return winner_manifest, winner_trials


def load_selected_model(out, winner, cfg, vocab_size, device, seed):
    identity, folder = trial_location(winner["settings"], out)
    if folder.name != winner["checkpoint_dir"]:
        raise ValueError("Winning settings disagree with the recorded checkpoint directory.")
    state = read_epoch_checkpoint(folder / f"seed_{seed}.pt", identity, seed, cfg)
    if state["best_epoch"] != winner["best_epochs"][str(seed)]:
        raise ValueError("Saved checkpoint disagrees with the locked best epoch.")
    net = TinyGPT(cfg, vocab_size, dropout=winner["settings"]["dropout"])
    net.load_state_dict(state["best_model"])
    return net.to(device).eval()


def evaluate_held_out(cfg, device, out, data, parameter_count, winner, winner_trials):
    import pandas as pd

    model_dir = out / winner["checkpoint_dir"]
    summary_rows = []
    for result in winner_trials.to_dict("records"):
        frozen = load_selected_model(out, winner, cfg, data.codec.vocab_size, device, result["seed"])
        test = run_pass(frozen, data.encoded["test"], cfg, device, data.codec.pad_id, accuracy=True)
        summary_rows.append({
            **result, "test_teacher_forced_accuracy_pct": test["top1_pct"], "test_correct_target_tokens": test["correct_target_tokens"], "test_ce": test["ce"], "test_ppl": test["ppl"],
            "test_seconds": test["seconds"], "test_target_tokens_per_s": test["target_tokens_per_s"],
            "test_peak_allocated_mib": test["peak_allocated_mib"], "test_peak_reserved_mib": test["peak_reserved_mib"],
            "test_target_tokens": test["target_tokens"], "test_ce_rows": test["examples"],
            "test_source_eligible_rows": len(data.splits["test"]),
        })
        del frozen
    training_summary = pd.DataFrame(summary_rows)
    training_summary.to_csv(model_dir / "training_summary.csv", index=False)
    training_summary.to_csv(out / "training_summary.csv", index=False)
    print(f"Trainable parameters per M2: {parameter_count:,}")
    print(f"Winning configuration, all training seeds: {training_summary.full_target_tokens.sum():,} supervised tokens")
    print_table(training_summary)
    if len(training_summary) > 1:
        print_table(training_summary[["best_val_ce", "test_ce", "test_ppl"]].agg(["mean", "std"]))


def publish_completed_training(out, run_root, run_key, winner):
    """Publish the handoff only after the winner and held-out reports exist on disk."""
    out = Path(out)
    seed = winner["checkpoint_seed_for_decoding"]
    checkpoint_relpath = f"{winner['checkpoint_dir']}/seed_{seed}.pt"
    training_script = "reproducibility/train_transformer.py"
    needed = [
        checkpoint_relpath, training_script, "tokenizer.json", "hpo_winner.json", "settings.json",
        "data_report.json", "training_summary.csv", "shared_splits/validation.tsv",
        "shared_splits/test.tsv",
    ]
    digests = {relative: file_sha256(out / relative) for relative in needed}
    if digests[training_script] != read_json(out / "settings.json")["training_script_sha256"]:
        raise ValueError("The saved training script does not match this run's source identity.")
    marker = {
        "format_version": 1, "run_key": run_key, "completed_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_seed_for_decoding": seed, "checkpoint_relpath": checkpoint_relpath,
        "checkpoint_sha256": digests[checkpoint_relpath],
        "training_script": training_script, "training_script_sha256": digests[training_script],
        "input_sha256": digests,
    }
    write_json(out / "training_complete.json", marker)
    write_json(run_root / "latest_completed_training.json",
               {"run_dir": out.name, "run_key": run_key, "completed_utc": marker["completed_utc"]})
    print(f"Training complete. The decoder can now load {out}.")


@dataclass
class DecodingBundle:
    model: TinyGPT
    cfg: dict
    codec: TextCodec
    splits: dict
    winner_manifest: dict
    training_summary: object

    @property
    def tokenizer(self):
        return self.codec.tokenizer

    @property
    def pad_id(self):
        return self.codec.pad_id

    @property
    def bos_id(self):
        return self.codec.bos_id

    @property
    def eos_id(self):
        return self.codec.eos_id

    @property
    def vocab_size(self):
        return self.codec.vocab_size

    def encode_prompt(self, source):
        return self.codec.encode_prompt(source)

    def decode_target(self, ids):
        return self.codec.decode_target(ids)


def load_for_decoding(run_dir, device):
    """Open a completed run and recover its held-out cohorts, without fitting or downloading."""
    import pandas as pd
    from tokenizers import Tokenizer

    out = Path(run_dir).expanduser().resolve()
    marker_path = out / "training_complete.json"
    if not marker_path.is_file():
        raise FileNotFoundError(f"No completed training handoff at {out}. Run train_transformer.py first.")
    marker = read_json(marker_path)
    if marker.get("format_version") != 1:
        raise ValueError("Unrecognized training handoff format.")
    # Reject overwritten components before constructing any model or translating a source.
    listed = marker["input_sha256"]
    expected_paths = (
        "settings.json", "data_report.json", "hpo_winner.json", "tokenizer.json",
        "training_summary.csv", "shared_splits/validation.tsv", "shared_splits/test.tsv",
        "reproducibility/train_transformer.py",
    )
    for relpath in expected_paths:
        if file_sha256(out / relpath) != listed[relpath]:
            raise ValueError(f"Training artifact changed after completion: {relpath}.")
    cfg = read_json(out / "settings.json")["config"]
    winner = read_json(out / "hpo_winner.json")
    seed = int(winner["checkpoint_seed_for_decoding"])
    identity, folder = trial_location(winner["settings"], out)
    checkpoint_name = f"{folder.name}/seed_{seed}.pt"
    if (folder.name != winner["checkpoint_dir"] or marker["checkpoint_relpath"] != checkpoint_name
            or marker["checkpoint_sha256"] != listed[checkpoint_name]
            or file_sha256(out / checkpoint_name) != listed[checkpoint_name]):
        raise ValueError("Selected checkpoint and verified handoff disagree.")
    codec = TextCodec.from_tokenizer(cfg, Tokenizer.from_file(str(out / "tokenizer.json")))
    data_report = read_json(out / "data_report.json")
    if (codec.vocab_size != winner["settings"]["vocab_size"]
            or data_report["tokenizer_sha256"] != listed["tokenizer.json"]
            or data_report["data_signature"] != winner["settings"]["data_signature"]):
        raise ValueError("Tokenizer, split fingerprint and checkpoint settings disagree.")
    splits = {}
    for split in ("validation", "test"):
        rows = []
        with (out / "shared_splits" / f"{split}.tsv").open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                rows.append({**row, "prompt_ids": codec.encode_prompt(row["source"]),
                             "target_ids": codec.target_ids(row["target"])})
        if len(rows) != data_report["splits"][split]["retained_rows"]:
            raise ValueError(f"Unexpected number of retained {split} rows.")
        splits[split] = rows
    model = load_selected_model(out, winner, cfg, codec.vocab_size, torch.device(device), seed)
    return DecodingBundle(model, cfg, codec, splits, winner, pd.read_csv(out / "training_summary.csv"))


def probe_batch_memory(cfg, device):
    """Measure peak PyTorch CUDA allocation over three full-length synthetic batches."""
    if device.type != "cuda":
        raise ValueError("The VRAM probe uses the CUDA allocator. Run it on the NVIDIA laptop GPU.")
    # Every target nearly fills the context. This stresses both Transformer activations
    # and the target-only output projection. Three updates exercise AdamW's persistent
    # state and the same mixed precision, gradient clipping and accuracy computation as training.
    batch = cfg["batch_size"]
    prompt = [1, 3]
    target_len = cfg["context_len"] - len(prompt)
    if target_len < 1:
        raise ValueError("The memory probe needs a context length of at least 3.")
    target = [3 + i % (cfg["vocab_size"] - 3) for i in range(target_len - 1)] + [2]
    examples = [(prompt, target)] * (3 * batch)
    try:
        torch.manual_seed(cfg["train_seeds"][0])
        model = TinyGPT(cfg, cfg["vocab_size"], dropout=max(cfg["dropouts"])).to(device)
        use_amp, amp_dtype = configure_for_device(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rates"][0],
                                      weight_decay=cfg["weight_decay"])
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
        result = run_pass(model, examples, cfg, device, 0, optimizer=optimizer, scaler=scaler, accuracy=True)
    except torch.cuda.OutOfMemoryError as exc:
        raise SystemExit(f"CUDA ran out of memory at batch {batch}. "
                         f"Try --batch-size {max(1, batch // 2)} or the medium architecture.") from exc
    # Allocated = live PyTorch tensors at their peak; reserved = CUDA allocator pool at
    # its peak. Both are GiB. Leave headroom for other GPU applications and variability.
    print(f"{torch.cuda.get_device_name(device)} | {sum(p.numel() for p in model.parameters()):,} parameters "
          f"| batch {batch} | {cfg['context_len']} total source/target positions per example")
    print(f"Peak allocated: {result['peak_allocated_mib'] / 1024:.2f} GiB | "
          f"peak reserved: {result['peak_reserved_mib'] / 1024:.2f} GiB | "
          f"device total: {torch.cuda.get_device_properties(device).total_memory / 2**30:.2f} GiB")
    print("Probe complete. Temporary weights were discarded. No corpus or checkpoint was written.")


def main(args):
    if sys.version_info < (3, 11):
        raise RuntimeError("This project requires Python 3.11 or newer.")
    if sys.platform == "win32":
        # Some Windows consoles default to a legacy encoding; keep the saved UTF-8 outputs intact.
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(errors="backslashreplace")
    device = select_device()
    if args.check_device:
        check_device(device)
        return

    import matplotlib
    matplotlib.use("Agg")
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg.update(MODEL_SIZES[args.model_size], batch_size=args.batch_size)
    cfg["data_dir"] = str(script_relative(args.data_dir))
    if args.data_mode:
        cfg["data_mode"] = args.data_mode
    validate_config(cfg)
    if args.probe_memory:
        probe_batch_memory(cfg, device)
        return
    run_root = script_relative(args.run_root or f"runs_{args.model_size}")
    print(f"Training {args.model_size}: {cfg['n_layers']} layers, width {cfg['d_model']}, "
          f"{cfg['n_heads']} heads, batch {cfg['batch_size']}.")
    out, versions, run_key = initialize_run(cfg, device, run_root)
    if (out / "training_complete.json").is_file():
        marker = read_json(out / "training_complete.json")
        write_json(run_root / "latest_completed_training.json",
                   {"run_dir": out.name, "run_key": run_key, "completed_utc": marker["completed_utc"]})
        print(f"Verified completed training run: {out}")
        return
    record_prediction(cfg, out)
    data = prepare_data(cfg, out, versions)
    parameter_count = check_model_and_labels(cfg, data)
    search = run_search(cfg, device, out, data, parameter_count)
    winner, trials = select_winner(cfg, out, *search)
    evaluate_held_out(cfg, device, out, data, parameter_count, winner, trials)
    publish_completed_training(out, run_root, run_key, winner)


if __name__ == "__main__":
    main(cli_options)
