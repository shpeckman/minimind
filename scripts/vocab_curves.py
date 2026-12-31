"""Compares the learning curves of scripts/eval_curve.py for runs of equal compute, and extrapolates the gaps.

The runs of scripts/vocab_study.py share one compute budget, so a step's share of its run's last step is its
share of the budget, whatever the vocabulary. The curves are interpolated at the same shares, and each run's
gap to the --base run is fitted as a + b log10(share) over the shares from --fit_from on, then extended to
--target times the study's budget.

The learning rate decays along a cosine over each run, so a step halfway through is not a finished run of
half the budget: the trend of the gaps is a guide, the ends of the runs are the measurement.

    python scripts/vocab_curves.py --curves data/vocab-study/curves.json --base v8192 --target 8.3
"""
import argparse
import json
import math
from pathlib import Path

SHARES = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def interpolate(points, share, key):
    """Returns *key* at *share* of the run's last step, linearly between the nearest points; None outside."""
    final = points[-1]["step"]
    xs = [p["step"] / final for p in points]
    if share < xs[0] - 1e-9 or share > 1 + 1e-9:
        return None
    for (x0, p0), (x1, p1) in zip(zip(xs, points), zip(xs[1:], points[1:])):
        if x0 <= share <= x1:
            t = (share - x0) / (x1 - x0) if x1 > x0 else 0.0
            return p0[key] + t * (p1[key] - p0[key])
    return points[-1][key]


def fit(xs, ys):
    """Returns (a, b, residual standard deviation) of the least-squares line y = a + b x."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    a = my - b * mx
    residual = math.sqrt(sum((y - a - b * x) ** 2 for x, y in zip(xs, ys)) / max(1, n - 2))
    return a, b, residual


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--curves", type=Path, required=True)
    parser.add_argument("--base", default="v8192")
    parser.add_argument("--target", type=float, default=8.3, help="the full run's compute in study budgets")
    parser.add_argument("--fit_from", type=float, default=0.3, help="fit the gaps from this share of the budget on")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    curves = json.loads(args.curves.read_text())
    report = {"base": args.base, "target": args.target, "metrics": {}}
    for key in ("uncheatable_english_code_bpb", "holdout_bpb"):
        table = {name: {s: interpolate(points, s, key) for s in SHARES} for name, points in curves.items()}
        print(f"\n{key}, at shares of the compute budget (gap to {args.base} in parentheses):")
        print("run      " + "".join(f"{s:>16.1f}" for s in SHARES))
        for name in sorted(table, key=lambda n: int(n.lstrip("v"))):
            cells = []
            for s in SHARES:
                value, base = table[name][s], table[args.base][s]
                if value is None:
                    cells.append(f"{'—':>16}")
                elif name == args.base or base is None:
                    cells.append(f"{value:>16.4f}")
                else:
                    cells.append(f"{value:>8.4f} ({value - base:+.4f})")
            print(f"{name:8} " + "".join(cells))
        fits = {}
        for name in table:
            if name == args.base:
                continue
            pairs = [(math.log10(s), table[name][s] - table[args.base][s]) for s in SHARES
                     if s >= args.fit_from and table[name][s] is not None and table[args.base][s] is not None]
            if len(pairs) < 3:
                continue
            a, b, residual = fit([x for x, _ in pairs], [y for _, y in pairs])
            projected = a + b * math.log10(args.target)
            fits[name] = {"gap_at_end": table[name][1.0] - table[args.base][1.0], "slope_per_decade": b,
                          "residual": residual, f"projected_gap_at_{args.target}x": projected}
            print(f"  {name} - {args.base}: gap {fits[name]['gap_at_end']:+.4f} at the end, {b:+.4f} per tenfold "
                  f"compute (residual {residual:.4f}); projected {projected:+.4f} at {args.target}x the budget")
        report["metrics"][key] = {"table": {n: {str(s): v for s, v in t.items()} for n, t in table.items()},
                                  "fits": fits}
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
