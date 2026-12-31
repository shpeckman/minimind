"""Finds the best vocabulary size for MiniMind's 768 x 8 model on the English, code, Crystal and chat corpus
of scripts/prepare_corpus.py.

1. Trains tokenizers of every --sizes on the same --tokenizer_bytes of the corpus.
2. Measures their compression (UTF-8 bytes per token) on the held-out sources and UncheatableEval.
3. For every --train_sizes: tokenizes the corpus, pretrains the model on an equal compute budget, and
   scores it in bits per byte on UncheatableEval and the held-out sources.

Equal compute: a token costs 6 x (body parameters + output layer parameters) FLOPs (the tied embedding
lookup is free), so each run gets --tokens x cost(--reference) / cost(size) tokens. Every other setting is
the same in all runs. Steps whose output exists are skipped, so an interrupted study continues where it
stopped; a pretraining run resumes from its checkpoint.

    python scripts/vocab_study.py --corpus data/vocab-study/corpus --work data/vocab-study
"""
import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def run(command, log_path=None, cwd=ROOT):
    log(" ".join(str(c) for c in command))
    if log_path:
        with open(log_path, "a", encoding="utf-8") as f:
            subprocess.run([str(c) for c in command], cwd=cwd, stdout=f, stderr=subprocess.STDOUT, check=True)
    else:
        subprocess.run([str(c) for c in command], cwd=cwd, check=True)


def body_parameters(hidden_size, num_hidden_layers, vocab_size):
    """Returns the parameters of the model besides its tied embedding and output layer."""
    sys.path.insert(0, str(ROOT))
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    model = MiniMindForCausalLM(MiniMindConfig(hidden_size=hidden_size, num_hidden_layers=num_hidden_layers,
                                               vocab_size=vocab_size, max_position_embeddings=1024))
    return sum(p.numel() for p in model.parameters()) - vocab_size * hidden_size


def compression(tokenizer_dirs, corpus):
    """Returns UTF-8 bytes per token of each tokenizer on each held-out source and UncheatableEval category."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    texts = defaultdict(list)
    for path in sorted((corpus / "holdout").glob("*.jsonl")):
        with open(path, "r", encoding="utf-8") as f:
            texts["holdout_" + path.stem] = [json.loads(line)["text"] for line in f if line.strip()]
    table = pq.read_table(hf_hub_download("Jellyfish042/UncheatableEval-2026-10", "data/test-00000-of-00001.parquet",
                                          repo_type="dataset"), columns=["content", "category"])
    for text, category in zip(table.column("content").to_pylist(), table.column("category").to_pylist()):
        texts[category].append(text)
    result = {}
    for name, folder in tokenizer_dirs.items():
        tokenizer = Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))
        row = {}
        for category, docs in texts.items():
            tokens = sum(len(e.ids) for e in tokenizer.encode_batch(docs, add_special_tokens=False))
            row[category] = sum(len(d.encode("utf-8")) for d in docs) / tokens
        result[name] = row
        log(f"compression {name}: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(row.items()) if k.startswith("holdout_")))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[4096, 8192, 12288, 16384, 24576, 32768])
    parser.add_argument("--train_sizes", type=int, nargs="+", default=[8192, 12288, 16384])
    parser.add_argument("--tokenizer_bytes", type=int, default=400_000_000)
    parser.add_argument("--tokens", type=int, default=300_000_000, help="tokens of the --reference run")
    parser.add_argument("--reference", type=int, default=16384)
    parser.add_argument("--hidden_size", type=int, default=768)
    parser.add_argument("--num_hidden_layers", type=int, default=8)
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=6e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.02)
    args = parser.parse_args()
    work = args.work.resolve()
    corpus = args.corpus.resolve()

    # 1. Tokenizers.
    tokenizers = {}
    for size in sorted(set(args.sizes) | set(args.train_sizes)):
        folder = work / "tokenizers" / f"v{size}"
        if not (folder / "tokenizer_config.json").exists():
            run([PYTHON, "trainer/train_tokenizer.py", "--data", corpus / "train.jsonl", "--max_bytes",
                 args.tokenizer_bytes, "--vocab_size", size, "--out_dir", folder], work / "tokenizers.log")
        tokenizers[f"v{size}"] = folder

    # 2. Compression, with MiniMind's own tokenizer for reference.
    compression_path = work / "compression.json"
    if not compression_path.exists():
        result = compression({"minimind_6400": ROOT / "model", **tokenizers}, corpus)
        compression_path.write_text(json.dumps(result, indent=1))

    # 3. Equal-compute pretraining and scoring.
    body = body_parameters(args.hidden_size, args.num_hidden_layers, args.reference)
    per_step = args.seq_len * args.batch_size * args.accumulation_steps
    budget = 6 * (body + args.reference * args.hidden_size) * args.tokens
    summary = {"body_parameters": body, "flops": budget, "runs": {}}
    for size in args.train_sizes:
        name = f"v{size}"
        run_dir = work / "runs" / name
        run_dir.mkdir(parents=True, exist_ok=True)
        tokens_bin = work / "tokens" / name / "train.bin"
        if not tokens_bin.with_suffix(".json").exists():
            run([PYTHON, "scripts/tokenize_corpus.py", "--tokenizer", tokenizers[name], "--data",
                 corpus / "train.jsonl", "--out", tokens_bin.with_suffix("")], run_dir / "tokenize.log")
        meta = json.loads(tokens_bin.with_suffix(".json").read_text())
        tokens = int(budget / (6 * (body + size * args.hidden_size))) // per_step * per_step
        if tokens > meta["tokens"]:
            raise SystemExit(f"{name}: the budget needs {tokens} tokens, the corpus has {meta['tokens']}")
        weight = run_dir / f"vstudy_{name}_{args.hidden_size}.pth"
        done = run_dir / "trained"
        if not done.exists():
            run([PYTHON, "train_pretrain.py", "--data_format", "packed", "--data_path", tokens_bin,
                 "--tokenizer_path", tokenizers[name], "--vocab_size", size, "--max_tokens", tokens,
                 "--max_seq_len", args.seq_len, "--batch_size", args.batch_size,
                 "--accumulation_steps", args.accumulation_steps, "--learning_rate", args.learning_rate,
                 "--warmup_ratio", args.warmup_ratio, "--epochs", 1, "--hidden_size", args.hidden_size,
                 "--num_hidden_layers", args.num_hidden_layers, "--log_interval", 100, "--save_interval", 1000,
                 "--save_dir", run_dir, "--save_weight", f"vstudy_{name}", "--num_workers", 2, "--from_resume", 1],
                run_dir / "train.log", cwd=ROOT / "trainer")
            done.write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
        scores = run_dir / "bpb.json"
        if not scores.exists():
            run([PYTHON, "scripts/eval_bpb.py", "--weight", weight, "--tokenizer", tokenizers[name], "--vocab_size",
                 size, "--hidden_size", args.hidden_size, "--num_hidden_layers", args.num_hidden_layers,
                 "--holdout", str(corpus / "holdout" / "*.jsonl"), "--out", scores], run_dir / "eval.log")
        result = json.loads(scores.read_text())
        summary["runs"][name] = {"tokens": tokens, "corpus_bytes_per_token": meta["bytes_per_token"],
                                 "bytes_seen": tokens * meta["bytes_per_token"],
                                 "params": body + size * args.hidden_size,
                                 "uncheatable_english_code_bpb": result["uncheatable_english_code_bpb"],
                                 "holdout_bpb": result["holdout_bpb"],
                                 "categories": {c: v["bpb"] for c, v in result["categories"].items()}}
        log(f"{name}: {tokens / 1e6:.0f}M tokens, UncheatableEval {result['uncheatable_english_code_bpb']:.4f} bpb, "
            f"holdout {result['holdout_bpb']:.4f} bpb")
    (work / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
