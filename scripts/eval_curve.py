"""Scores the weight snapshots of training runs in bits per byte, as learning curves.

Each run folder holds snapshots/t_MTIME.pth (copies of the run's weight file, taken each time the trainer
saved it) and train.log. The trainer saves every --save_interval steps and at the last step, so the steps
of the snapshots are counted back from the last step: the newest snapshot is the last step, and each older
one is the previous save, or several saves earlier when the gap between their times is that many median
save intervals (a snapshot the watcher missed). Every snapshot of every run is scored on the same
documents: the first --limit of each UncheatableEval category and the first --holdout_limit of each holdout
file, so the curves compare point by point.

    python scripts/eval_curve.py --runs data/vocab-study/runs/v8192 data/vocab-study/runs/v16384 \\
        --tokenizers data/vocab-study/tokenizers --holdout "data/corpus/holdout/*.jsonl" --out curves.json
"""
import argparse
import glob
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_bpb import encode, holdout_documents, load_model, score, summarize, uncheatable_documents  # noqa: E402


def snapshot_steps(run, save_interval):
    """Returns (step, path) of the run's snapshots, oldest first."""
    final = int(re.findall(r"\((\d+)/(\d+)\)", (run / "train.log").read_text())[-1][1])
    snapshots = sorted((int(p.stem[2:]), p) for p in (run / "snapshots").glob("t_*.pth"))
    if not snapshots:
        return []
    times = [t for t, _ in snapshots]
    steps = [final]
    i = len(snapshots) - 2
    if final % save_interval and i >= 0:
        # The save at the last step comes right after the save at the last multiple of the interval.
        steps.append(final - final % save_interval)
        i -= 1
    regular = [b - a for a, b in zip(times, times[1:len(times) - (1 if final % save_interval else 0)])]
    interval = statistics.median(regular) if regular else 1
    while i >= 0:
        gap = times[i + 1] - times[i]
        steps.append(steps[-1] - save_interval * max(1, round(gap / interval)))
        i -= 1
    return [(step, path) for step, (_, path) in zip(reversed(steps), snapshots)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", type=Path, required=True, help="run folders, named vSIZE")
    parser.add_argument("--tokenizers", type=Path, required=True, help="folder of the vSIZE tokenizer folders")
    parser.add_argument("--holdout", nargs="*", default=[])
    parser.add_argument("--limit", type=int, default=30, help="documents per UncheatableEval category")
    parser.add_argument("--holdout_limit", type=int, default=100, help="documents per holdout file")
    parser.add_argument("--save_interval", type=int, default=1000)
    parser.add_argument("--tokens_per_step", type=int, default=8192, help="tokens in one logged step")
    parser.add_argument("--every", type=int, default=1, help="score every n-th snapshot, and always the last")
    parser.add_argument("--categories", nargs="*", default=[],
                        help="score only these UncheatableEval categories and holdout_NAME files")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer
    documents = list(uncheatable_documents(args.limit))
    documents += list(holdout_documents([p for pattern in args.holdout for p in glob.glob(pattern)], args.holdout_limit))
    if args.categories:
        documents = [(category, text) for category, text in documents if category in args.categories]
        if not documents:
            raise SystemExit(f"no documents in the categories {', '.join(args.categories)}")
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    for run in args.runs:
        name = run.name
        size = int(name.lstrip("v"))
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizers / name)
        encoded = encode(tokenizer, documents)
        points = {p["step"]: p for p in results.get(name, [])}
        snapshots = snapshot_steps(run, args.save_interval)
        chosen = [s for i, s in enumerate(snapshots) if i % args.every == 0 or i == len(snapshots) - 1]
        for step, path in chosen:
            if step in points:
                continue
            started = time.time()
            model = load_model(path, size, device=args.device)
            summary = summarize(*score(model, encoded, tokenizer.pad_token_id, device=args.device))
            del model
            torch.cuda.empty_cache()
            points[step] = {"step": step, "tokens": step * args.tokens_per_step,
                            "uncheatable_english_code_bpb": summary["uncheatable_english_code_bpb"],
                            "holdout_bpb": summary["holdout_bpb"], "snapshot": path.name}
            results[name] = sorted(points.values(), key=lambda p: p["step"])
            args.out.write_text(json.dumps(results, indent=1))
            print(f"{name} step {step}: UncheatableEval {summary['uncheatable_english_code_bpb']:.4f}, "
                  f"holdout {summary['holdout_bpb']:.4f} ({time.time() - started:.0f}s)", file=sys.stderr, flush=True)
    print(json.dumps({k: len(v) for k, v in results.items()}))


if __name__ == "__main__":
    main()
