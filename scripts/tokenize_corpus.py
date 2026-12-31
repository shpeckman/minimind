"""Tokenizes a JSON Lines corpus into one flat file of token ids for packed pretraining.

Each document becomes the begin token, its text and the end token, as MiniMind's PretrainDataset frames it;
the documents follow each other without padding. Ids are stored as little-endian uint16 (vocabularies up to
65,536 tokens) in OUT.bin, with OUT.json recording the tokenizer, the token and byte counts and the counts per
source.

    python scripts/tokenize_corpus.py --tokenizer data/tokenizers/v16384 --data data/corpus/train.jsonl \\
        --out data/tokens/v16384/train
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
from tokenizers import Tokenizer

BATCH = 4096


def batches(path):
    """Yields lists of (text, source) from the JSON Lines file *path*."""
    batch = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            batch.append((record["text"], record.get("source", "")))
            if len(batch) == BATCH:
                yield batch
                batch = []
    if batch:
        yield batch


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", required=True, help="folder with tokenizer.json and tokenizer_config.json")
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True, help="path without extension")
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(os.path.join(args.tokenizer, "tokenizer.json"))
    with open(os.path.join(args.tokenizer, "tokenizer_config.json"), "r", encoding="utf-8") as f:
        config = json.load(f)
    names = {key: (value["content"] if isinstance(value, dict) else value)
             for key, value in config.items() if key in ("bos_token", "eos_token")}
    bos, eos = tokenizer.token_to_id(names["bos_token"]), tokenizer.token_to_id(names["eos_token"])
    if tokenizer.get_vocab_size() > 65536:
        raise SystemExit(f"{tokenizer.get_vocab_size()} tokens do not fit in uint16")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tokens, text_bytes, per_source = 0, 0, Counter()
    with open(args.out + ".bin", "wb") as out:
        for batch in batches(args.data):
            encoded = tokenizer.encode_batch([text for text, _ in batch], add_special_tokens=False)
            for (text, source), encoding in zip(batch, encoded):
                ids = np.asarray([bos] + encoding.ids + [eos], dtype="<u2")
                out.write(ids.tobytes())
                tokens += len(ids)
                text_bytes += len(text.encode("utf-8"))
                per_source[source] += len(ids)
            print(f"\r{tokens / 1e6:.1f}M tokens", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    meta = {"tokenizer": os.path.abspath(args.tokenizer), "vocab_size": tokenizer.get_vocab_size(), "tokens": tokens,
            "text_bytes": text_bytes, "bytes_per_token": text_bytes / tokens, "tokens_per_source": dict(per_source),
            "bos_id": bos, "eos_id": eos, "dtype": "uint16"}
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "tokens_per_source"}), file=sys.stderr)


if __name__ == "__main__":
    main()
