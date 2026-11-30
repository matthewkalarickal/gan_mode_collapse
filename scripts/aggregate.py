"""Aggregate per-seed CSVs into mean +- std tables and learning curves.

Expected layout (produced by run_ring.sh / run_ffhq.sh):
    <root>/<dataset>/<variant>/seed<N>/<model>_metrics.csv

Usage:
    python scripts/aggregate.py --root results --dataset ring
    python scripts/aggregate.py --root results --dataset ffhq --latex ffhq_table.tex
    python scripts/aggregate.py --root results --dataset ring --plot coverage --out cov.png

The table uses the LAST row of each CSV (final evaluation). Seeds with missing
files are skipped and the number of seeds used (n) is printed.
"""

import argparse
import csv
import glob
import math
import os
import statistics

VARIANTS = ["baseline", "pairing", "dyngan", "dyngan_noadaptive", "combined"]
METRICS = {
    "ring": ["covered_modes", "high_quality", "normalized_mode_entropy",
             "mean_within_mode_distance", "precision", "recall", "density",
             "coverage", "num_partitions"],
    "grid": None,  # same columns as the ring (filled in below)
    "ffhq": ["fid_train", "fid_val", "precision", "recall", "density", "coverage",
             "covered_bins", "bin_entropy", "bin_tv", "num_partitions"],
}

METRICS["grid"] = METRICS["ring"]


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def load_variant(root, dataset, variant):
    """Returns list of per-seed row lists."""
    runs = []
    for seed_dir in sorted(glob.glob(os.path.join(root, dataset, variant, "seed*"))):
        files = glob.glob(os.path.join(seed_dir, "*_metrics.csv"))
        if not files:
            continue
        with open(files[0], newline="") as fh:
            rows = list(csv.DictReader(fh))
        if rows:
            runs.append(rows)
    return runs


def mean_std(values):
    vals = [v for v in values if not math.isnan(v)]
    if not vals:
        return float("nan"), float("nan"), 0
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return statistics.mean(vals), sd, len(vals)


def build_table(root, dataset, metrics):
    table = {}
    for variant in VARIANTS:
        runs = load_variant(root, dataset, variant)
        if not runs:
            continue
        table[variant] = {m: mean_std([_f(r[-1].get(m)) for r in runs]) for m in metrics}
        table[variant]["_n"] = len(runs)
    return table


def fmt(mean, sd, digits=3):
    if math.isnan(mean):
        return "n/a"
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def print_markdown(table, metrics):
    header = ["variant", "n"] + metrics
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for variant, vals in table.items():
        cells = [variant, str(vals["_n"])] + [fmt(*vals[m][:2]) for m in metrics]
        print("| " + " | ".join(cells) + " |")


def write_latex(table, metrics, path):
    cols = "l" + "c" * len(metrics)
    lines = [r"\begin{tabular}{" + cols + "}", r"\toprule",
             "Variant & " + " & ".join(m.replace("_", r"\_") for m in metrics) + r" \\",
             r"\midrule"]
    for variant, vals in table.items():
        cells = []
        for m in metrics:
            mean, sd, _ = vals[m]
            cells.append("n/a" if math.isnan(mean) else f"${mean:.3f} \\pm {sd:.3f}$")
        lines.append(variant.replace("_", r"\_") + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {path}")


def plot_curves(root, dataset, metric, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot")
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for variant in VARIANTS:
        runs = load_variant(root, dataset, variant)
        if not runs:
            continue
        by_step = {}
        for rows in runs:
            for r in rows:
                v = _f(r.get(metric))
                if not math.isnan(v):
                    by_step.setdefault(int(float(r["step"])), []).append(v)
        steps = sorted(by_step)
        if not steps:
            continue
        mean = [statistics.mean(by_step[s]) for s in steps]
        sd = [statistics.stdev(by_step[s]) if len(by_step[s]) > 1 else 0.0 for s in steps]
        ax.plot(steps, mean, label=f"{variant} (n={len(runs)})")
        ax.fill_between(steps, [m - s for m, s in zip(mean, sd)],
                        [m + s for m, s in zip(mean, sd)], alpha=0.2)
    ax.set_xlabel("step")
    ax.set_ylabel(metric)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print(f"wrote {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results")
    parser.add_argument("--dataset", choices=["ring", "grid", "ffhq"], required=True)
    parser.add_argument("--latex", default=None, help="write a LaTeX tabular here")
    parser.add_argument("--plot", default=None, help="metric name to plot over steps")
    parser.add_argument("--out", default=None, help="output png for --plot")
    args = parser.parse_args()

    metrics = METRICS[args.dataset]
    table = build_table(args.root, args.dataset, metrics)
    if not table:
        print(f"no results found under {args.root}/{args.dataset}")
        return
    print_markdown(table, metrics)
    if args.latex:
        write_latex(table, metrics, args.latex)
    if args.plot:
        plot_curves(args.root, args.dataset, args.plot,
                    args.out or f"{args.dataset}_{args.plot}.png")


if __name__ == "__main__":
    main()
