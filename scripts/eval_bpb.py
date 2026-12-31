"""Scores a MiniMind model in bits per byte: the negative log-likelihood of each document's text in bits,
divided by its UTF-8 bytes. The measure does not depend on the tokenizer, so models with different
vocabularies compare directly.

Documents are scored on UncheatableEval (https://huggingface.co/datasets/Jellyfish042/UncheatableEval-2026-10,
by category) and on JSON Lines files of {"text"} records (by file name). Each document is the begin token and
its text, scored with sliding windows of --context tokens moved by --stride, so every token but the first few
has at least context - stride tokens before it.

    python scripts/eval_bpb.py --weight out/pretrain_768.pth --tokenizer model --vocab_size 6400 \\
        --holdout data/corpus/holdout/*.jsonl --out results.json
"""
import argparse
import glob
import json
import math
import os
import sys
import time
from collections import defaultdict

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # noqa: E402

UNCHEATABLE = ("Jellyfish042/UncheatableEval-2026-10", "data/test-00000-of-00001.parquet")
# The categories in neither English nor code, reported apart from the headline score.
NON_ENGLISH = {"ao3_nonenglish", "wikipedia_nonenglish"}


def uncheatable_documents(limit=0):
    """Yields (category, text) of UncheatableEval, the first *limit* of each category (0: all)."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    table = pq.read_table(hf_hub_download(*UNCHEATABLE, repo_type="dataset"), columns=["content", "category"])
    seen = defaultdict(int)
    for text, category in zip(table.column("content").to_pylist(), table.column("category").to_pylist()):
        if limit and seen[category] >= limit:
            continue
        seen[category] += 1
        yield category, text


def holdout_documents(paths, limit=0):
    """Yields ("holdout_NAME", text) of the JSON Lines *paths*, the first *limit* of each (0: all)."""
    for path in paths:
        name = "holdout_" + os.path.splitext(os.path.basename(path))[0]
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if limit and i >= limit:
                    break
                if line.strip():
                    yield name, json.loads(line)["text"]


def windows(ids, context, stride):
    """Yields (start, end, first_scored) windows over *ids*: positions first_scored..end-1 are scored there,
    each position from 1 on exactly once."""
    scored = 1
    start = 0
    while scored < len(ids):
        end = min(start + context, len(ids))
        yield start, end, scored
        scored = end
        if end == len(ids):
            break
        start = end - (context - stride)


def load_model(weight, vocab_size, hidden_size=768, num_hidden_layers=8, use_moe=False, context=1024, device="cuda"):
    """Returns the model of the .pth state dict *weight* on *device*, in evaluation mode."""
    config = MiniMindConfig(hidden_size=hidden_size, num_hidden_layers=num_hidden_layers, use_moe=use_moe,
                            vocab_size=vocab_size, max_position_embeddings=max(32768, context))
    model = MiniMindForCausalLM(config)
    state = torch.load(weight, map_location="cpu")
    model.load_state_dict(state.get("model", state), strict=False)
    return model.to(device).eval()


def encode(tokenizer, documents):
    """Returns (category, UTF-8 bytes, token ids with the begin token) of each document, for `score`."""
    return [(category, len(text.encode("utf-8")), [tokenizer.bos_token_id] + tokenizer(text, add_special_tokens=False).input_ids)
            for category, text in documents]


def score(model, encoded, pad_id, context=1024, stride=512, batch_size=16, device="cuda"):
    """Returns the summed negative log-likelihood in nats, the UTF-8 bytes and the scored tokens of the
    documents *encoded* by `encode`, by category."""
    nll, size, tokens = defaultdict(float), defaultdict(int), defaultdict(int)
    pending = []

    def flush():
        if not pending:
            return
        batch = torch.full((len(pending), context), pad_id, dtype=torch.long)
        mask = torch.zeros((len(pending), context), dtype=torch.bool)
        for row, (_, window, first) in enumerate(pending):
            batch[row, :len(window)] = torch.tensor(window)
            mask[row, first:len(window)] = True
        batch, mask = batch.to(device), mask.to(device)
        with torch.no_grad(), torch.autocast(device.split(":")[0], dtype=torch.bfloat16,
                                             enabled=device.startswith("cuda")):
            logits = model(batch).logits.float()
        losses = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), batch[:, 1:].reshape(-1),
                                 reduction="none").view(len(pending), -1)
        for (category, _, _), value in zip(pending, (losses * mask[:, 1:]).sum(1).tolist()):
            nll[category] += value
        pending.clear()

    for category, byte_count, ids in encoded:
        size[category] += byte_count
        tokens[category] += len(ids) - 1
        for start, end, first in windows(ids, context, stride):
            pending.append((category, ids[start:end], first - start))
            if len(pending) == batch_size:
                flush()
    flush()
    return nll, size, tokens


def summarize(nll, size, tokens):
    """Returns the bits per byte of the scores of `score`: on UncheatableEval's English and code
    categories, on all of them, on the holdout files, and per category."""
    def bpb(categories):
        n = sum(size[c] for c in categories)
        return sum(nll[c] for c in categories) / math.log(2) / n if n else None

    uncheatable = sorted(c for c in size if not c.startswith("holdout_"))
    headline = [c for c in uncheatable if c not in NON_ENGLISH]
    return {
        "uncheatable_english_code_bpb": bpb(headline),
        "uncheatable_all_bpb": bpb(uncheatable),
        "holdout_bpb": bpb([c for c in size if c.startswith("holdout_")]),
        "categories": {c: {"bpb": bpb([c]), "bytes": size[c], "bytes_per_token": size[c] / tokens[c]}
                       for c in sorted(size)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weight", required=True, help="a .pth state dict, as the trainers save them")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--vocab_size", type=int, required=True)
    parser.add_argument("--hidden_size", type=int, default=768)
    parser.add_argument("--num_hidden_layers", type=int, default=8)
    parser.add_argument("--use_moe", type=int, default=0)
    parser.add_argument("--holdout", nargs="*", default=[], help="JSON Lines files of {\"text\"} records")
    parser.add_argument("--no_uncheatable", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="documents per category or file, 0 for all")
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", help="write the results as JSON here")
    args = parser.parse_args()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    if len(tokenizer) != args.vocab_size:
        raise SystemExit(f"--vocab_size {args.vocab_size} does not match the tokenizer's {len(tokenizer)} tokens")
    model = load_model(args.weight, args.vocab_size, args.hidden_size, args.num_hidden_layers, bool(args.use_moe),
                       args.context, args.device)
    documents = [] if args.no_uncheatable else list(uncheatable_documents(args.limit))
    documents += list(holdout_documents([p for pattern in args.holdout for p in glob.glob(pattern)], args.limit))

    started = time.time()
    nll, size, tokens = score(model, encode(tokenizer, documents), tokenizer.pad_token_id, args.context, args.stride,
                              args.batch, args.device)
    results = {"weight": os.path.abspath(args.weight), "tokenizer": os.path.abspath(args.tokenizer),
               "vocab_size": args.vocab_size, "context": args.context, "stride": args.stride,
               **summarize(nll, size, tokens), "seconds": time.time() - started}
    text = json.dumps(results, indent=1)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
