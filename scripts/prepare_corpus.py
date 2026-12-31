"""Builds the English, code, Crystal and chat corpus for tokenizer training and pretraining.

Downloads public Hugging Face datasets (FineWeb-Edu, Cosmopedia v2, github-code-clean, SmolTalk) and reads
Crystal sources from local folders, takes a byte quota from each source, shuffles the documents together and
writes them as JSON Lines ({"text", "source"}) to OUT/train.jsonl, with held-out documents of each source in
OUT/holdout/SOURCE.jsonl. Crystal folders given with --crystal-holdout go to the holdout only, so held-out
Crystal is from repositories the training data never saw.

    python scripts/prepare_corpus.py --out data/corpus --crystal ~/crystal/src ~/projects \\
        --crystal-holdout ~/projects/some-repo
"""
import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

# Byte quotas of the training data, and of each held-out file.
QUOTAS = {
    "fineweb_edu": 720_000_000,
    "cosmopedia": 150_000_000,
    "python": 225_000_000,
    "code": 225_000_000,
    "crystal": 100_000_000,
    "chat": 75_000_000,
}
HOLDOUT_BYTES = 3_000_000
MAX_CRYSTAL_FILE = 512_000
GENERATED_MARKERS = ("@generated", "DO NOT EDIT", "auto-generated", "automatically generated")


def log(message):
    print(message, file=sys.stderr, flush=True)


def parquet_texts(repo, files, column, row_filter=None, render=None):
    """Yields the texts of *column* in the parquet *files* of dataset *repo*, downloading each when first read."""
    for name in files:
        path = hf_hub_download(repo, name, repo_type="dataset")
        reader = pq.ParquetFile(path)
        columns = [column] + ([row_filter[0]] if row_filter else [])
        for batch in reader.iter_batches(batch_size=2048, columns=columns):
            values = batch.column(column).to_pylist()
            keys = batch.column(row_filter[0]).to_pylist() if row_filter else [None] * len(values)
            for value, key in zip(values, keys):
                if row_filter and not row_filter[1](key):
                    continue
                text = render(value) if render else value
                if text and text.strip():
                    yield text


def take(texts, train_bytes, holdout_bytes):
    """Returns (train, holdout) documents from *texts*: the holdout first, then the training quota."""
    holdout, train, held, used = [], [], 0, 0
    for text in texts:
        size = len(text.encode("utf-8"))
        if held < holdout_bytes:
            holdout.append(text)
            held += size
        elif used < train_bytes:
            train.append(text)
            used += size
        else:
            break
    return train, holdout


def render_chat(messages):
    """Renders a SmolTalk conversation in MiniMind's chat format, without thinking blocks."""
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages if m.get("content"))


def crystal_files(roots, exclude=()):
    """Yields the unique, hand-written Crystal sources below *roots*, skipping the *exclude* folders."""
    seen = set()
    exclude = [Path(e).expanduser().resolve() for e in exclude]
    for root in roots:
        for path in sorted(Path(root).expanduser().resolve().rglob("*.cr")):
            if any(part in (".git", "node_modules", ".shards") for part in path.parts):
                continue
            if any(path.is_relative_to(e) for e in exclude):
                continue
            try:
                data = path.read_bytes()
            except OSError:
                continue
            if len(data) > MAX_CRYSTAL_FILE or any(m.encode() in data[:1024] for m in GENERATED_MARKERS):
                continue
            digest = hashlib.sha1(data).digest()
            if digest in seen:
                continue
            seen.add(digest)
            text = data.decode("utf-8", errors="replace")
            if text.strip():
                yield text


def latest_fineweb_shards(count):
    files = [f for f in HfApi().list_repo_files("HuggingFaceFW/fineweb-edu", repo_type="dataset")
             if f.startswith("data/CC-MAIN-") and f.endswith(".parquet")]
    crawls = sorted({f.split("/")[1] for f in files})
    return sorted(f for f in files if f.split("/")[1] == crawls[-1])[:count]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--crystal", nargs="+", default=[], help="folders of Crystal sources for training")
    parser.add_argument("--crystal-holdout", nargs="*", default=[], help="folders of Crystal sources held out")
    parser.add_argument("--scale", type=float, default=1.0, help="multiplies every training quota")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    quotas = {k: int(v * args.scale) for k, v in QUOTAS.items()}

    sources = {
        "fineweb_edu": lambda: parquet_texts("HuggingFaceFW/fineweb-edu", latest_fineweb_shards(2), "text"),
        "cosmopedia": lambda: parquet_texts("HuggingFaceTB/smollm-corpus",
                                            ["cosmopedia-v2/train-00000-of-00104.parquet"], "text"),
        # Python is a minority of github-code-clean; reading stops at the quota, so the later shards are
        # downloaded only when needed.
        "python": lambda: parquet_texts("codeparrot/github-code-clean",
                                        [f"data/train-{i:05d}-of-00880.parquet" for i in range(24)], "code",
                                        row_filter=("language", lambda l: l == "Python")),
        "code": lambda: parquet_texts("codeparrot/github-code-clean",
                                      [f"data/train-{i:05d}-of-00880.parquet" for i in range(4)], "code",
                                      row_filter=("language", lambda l: l != "Python")),
        "chat": lambda: parquet_texts("HuggingFaceTB/smoltalk", ["data/all/train-00000-of-00009.parquet"],
                                      "messages", render=render_chat),
    }
    train, holdout = [], {}
    for name, texts in sources.items():
        log(f"{name}: reading")
        docs, held = take(texts(), quotas[name], HOLDOUT_BYTES)
        train += [(name, t) for t in docs]
        holdout[name] = held
        log(f"{name}: {sum(len(t.encode()) for t in docs) / 1e6:.0f} MB, {len(docs)} documents")

    # Crystal: the held-out folders only in the holdout; the training files repeated up to the quota.
    unique = list(crystal_files(args.crystal, exclude=args.crystal_holdout))
    holdout["crystal"] = list(crystal_files(args.crystal_holdout))
    unique_bytes = sum(len(t.encode()) for t in unique)
    if unique:
        repeats = max(1, round(quotas["crystal"] / unique_bytes))
        train += [("crystal", t) for _ in range(repeats) for t in unique]
        log(f"crystal: {unique_bytes / 1e6:.0f} MB unique in {len(unique)} files, repeated {repeats}x; "
            f"holdout {sum(len(t.encode()) for t in holdout['crystal']) / 1e6:.1f} MB")

    random.Random(args.seed).shuffle(train)
    (args.out / "holdout").mkdir(parents=True, exist_ok=True)
    with open(args.out / "train.jsonl", "w", encoding="utf-8") as f:
        for source, text in train:
            f.write(json.dumps({"text": text, "source": source}, ensure_ascii=False) + "\n")
    for source, docs in holdout.items():
        with open(args.out / "holdout" / f"{source}.jsonl", "w", encoding="utf-8") as f:
            for text in docs:
                f.write(json.dumps({"text": text, "source": source}, ensure_ascii=False) + "\n")
    total = sum(len(t.encode()) for _, t in train)
    log(f"wrote {len(train)} documents, {total / 1e6:.0f} MB, to {args.out / 'train.jsonl'}")


if __name__ == "__main__":
    main()
