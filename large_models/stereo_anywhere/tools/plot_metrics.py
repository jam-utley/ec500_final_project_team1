#!/usr/bin/env python3
"""
Comparison plots for eval_middlebury2021.py results.
 
Collects every metrics_*.csv under the given folders (or CSV paths) and treats
each file as one "run" (e.g. S_shared, S_split, S_swap, or S / M / L / XL).
For every metric recorded in the CSVs it draws:
 
  1. overview.png          small multiples: per-scene values (faint) + mean per run
  2. scenes/<metric>.png   per-scene dot plot, one row per scene, one dot per run
  3. delta/<metric>.png    paired difference (run - baseline) per scene, with a
                           two-sided sign test across scenes
  plus report.pdf (every figure, in that order) and summary.csv (the numbers).
 
Usage:
    python tools/plot_metrics.py results/mb2021_S_ln --baseline S_shared --out plots/ln
    python tools/plot_metrics.py results/mb2021_S results/mb2021_M results/mb2021_L --out plots/sizes
 
Needs: numpy, matplotlib (pip install matplotlib).
"""
import argparse
import csv
import glob
import math
import os
import sys
 
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
 
# ----------------------------------------------------------------------------- style
# Categorical slots in fixed order (never cycled). Markers give a second channel
# so runs stay distinguishable without relying on colour alone.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "D", "^", "v", "P", "X", "*"]
BETTER, WORSE, NEUTRAL = "#257de0", "#ec4647", "#bdbdbd"   # diverging pair + gray midpoint
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
 
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "legend.frameon": False,
})
 
# Columns that describe the scene or the bookkeeping, not the method.
NON_METRICS = {"scene", "H", "W", "ndisp"}
HIGHER_IS_BETTER = {"conf_coverage_%"}          # everything else: lower is better
 
 
def label_for(col):
    """Readable axis label for a metric column."""
    prefix, _, name = col.partition("_")
    region = {"all": "all valid GT px", "noc~": "approx. non-occluded px",
              "conf": "model-trusted px",
              # Stereo Anywhere (via sa_log_to_csv.py): the authors' LRC occlusion masks
              "noc": "non-occ. px (LRC mask)",
              "occ": "occluded px (LRC mask)"}.get(prefix)
    if col == "time_s":
        return "inference time (s)"
    if col == "conf_coverage_%":
        return "confidence coverage (% of valid GT px)"
    if col == "gt_valid_%":
        return "valid GT (% of image)"
    if region is None:
        return col
    unit = "% px" if name.startswith("bad") else "px"
    nice = {"epe": "EPE", "rms": "RMS"}.get(name, name.replace("bad", "bad-"))
    return f"{nice} ({unit}), {region}"
 
 
def direction_note(col):
    return "higher is better" if col in HIGHER_IS_BETTER else "lower is better"
 
 
XLIM = {}   # metric -> (lo, hi), filled from --xlim
 
 
def apply_xlim(ax, m, xs, ys, prefix="", dy=5):
    """Restrict the x range for metric m (if requested) and pin any point outside
    it to the edge as an open triangle labelled with its true value (or value
    range, when several share a row), so outliers are flagged, not dropped."""
    if m not in XLIM:
        return
    lo, hi = XLIM[m]
    ax.set_xlim(lo, hi)
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    for mask, edge, mk, ha in ((xs < lo, lo, "<", "left"), (xs > hi, hi, ">", "right")):
        for y in np.unique(ys[mask]):
            vals = xs[mask & (ys == y)]
            txt = f"{vals.min():.3g}" if np.isclose(vals.min(), vals.max(), rtol=5e-3) \
                else f"{vals.min():.3g}–{vals.max():.3g}"
            ax.scatter([edge], [y], marker=mk, s=40, facecolors=SURFACE, edgecolors=TEXT2,
                       linewidths=1.2, zorder=6, clip_on=False)
            ax.annotate(prefix + txt, (edge, y), xytext=(-8 if ha == "right" else 8, dy),
                        textcoords="offset points", ha=ha, fontsize=7, color=TEXT2)
 
 
# ----------------------------------------------------------------------------- data
def find_csvs(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += sorted(glob.glob(os.path.join(p, "metrics_*.csv")))
        elif p.endswith(".csv"):
            files.append(p)
    if not files:
        sys.exit("No metrics_*.csv files found in: " + ", ".join(paths))
    return files
 
 
def load_runs(files):
    """-> {run_label: {scene: {metric: float}}}, run order as found."""
    runs, seen = {}, {}
    for f in files:
        label = os.path.splitext(os.path.basename(f))[0].removeprefix("metrics_")
        if label in seen:   # same filename in two folders: prefix the folder name
            label = f"{os.path.basename(os.path.dirname(os.path.abspath(f)))}/{label}"
        seen[label] = f
        with open(f, newline="") as fh:
            rows = list(csv.DictReader(fh))
        table = {}
        for r in rows:
            vals = {}
            for k, v in r.items():
                if k in NON_METRICS:
                    continue
                try:
                    vals[k] = float(v)
                except (TypeError, ValueError):
                    pass
            table[r["scene"]] = vals
        runs[label] = table
    return runs
 
 
def common_scenes(runs):
    sets = [set(t) for t in runs.values()]
    common = set.intersection(*sets)
    every = set.union(*sets)
    if every - common:
        print(f"[warn] {len(every - common)} scene(s) missing from some runs and dropped: "
              f"{sorted(every - common)}")
    return sorted(common)
 
 
def metric_list(runs, scenes):
    cols = None
    for t in runs.values():
        c = set(next(iter(t.values())).keys())
        cols = c if cols is None else cols & c
    order = list(next(iter(next(iter(runs.values())).values())).keys())
    cols = [c for c in order if c in cols]
    keep, constant = [], []
    for c in cols:
        mat = np.array([[runs[r][s][c] for s in scenes] for r in runs])
        if len(runs) > 1 and np.allclose(mat, mat[0], equal_nan=True):
            constant.append(c)   # identical in every run (e.g. gt_valid_%) - nothing to compare
        else:
            keep.append(c)
    if constant:
        print(f"[info] identical across runs, not plotted: {constant}")
    return keep
 
 
def sign_test(diff):
    """Two-sided exact sign test; zeros dropped. Returns (n_neg, n_pos, p)."""
    d = diff[np.isfinite(diff) & (diff != 0)]
    n, k = len(d), int((d < 0).sum())
    if n == 0:
        return 0, 0, float("nan")
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return k, n - k, min(1.0, 2 * tail)
 
 
# ----------------------------------------------------------------------------- figures
def fig_overview(runs, scenes, metrics):
    labels = list(runs)
    ncol = 4
    nrow = math.ceil(len(metrics) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 0.42 * len(labels) * nrow + 1.1 * nrow + 0.6),
                             squeeze=False)
    rng = np.random.default_rng(0)
    for ax, m in zip(axes.flat, metrics):
        for i, r in enumerate(labels):
            v = np.array([runs[r][s][m] for s in scenes])
            y = len(labels) - 1 - i
            jitter = rng.uniform(-0.18, 0.18, len(v))
            ax.scatter(v, y + jitter, s=9, color=SERIES[i % 8], alpha=0.28, linewidths=0)
            ax.scatter([np.nanmean(v)], [y], s=46, color=SERIES[i % 8], marker=MARKERS[i % 8],
                       edgecolors=SURFACE, linewidths=1.5, zorder=3)
        if m in XLIM:
            pts = [(runs[r][s][m], len(labels) - 1 - i) for i, r in enumerate(labels) for s in scenes]
            apply_xlim(ax, m, [p[0] for p in pts], [p[1] for p in pts], prefix="scene ", dy=5)
            means = [np.nanmean([runs[r][s][m] for s in scenes]) for r in labels]
            apply_xlim(ax, m, means, [len(labels) - 1 - i for i in range(len(labels))],
                       prefix="mean ", dy=-12)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels[::-1])
        ax.set_ylim(-0.6, len(labels) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.set_title(label_for(m), loc="left", fontsize=8.5)
        ax.set_xlabel(direction_note(m), fontsize=7.5)
    for ax in axes.flat[len(metrics):]:
        ax.set_visible(False)
    fig.suptitle(f"All metrics: large marker = mean over {len(scenes)} scenes, faint dots = individual scenes",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig
 
 
def fig_scenes(runs, scenes, m, baseline):
    labels = list(runs)
    base_vals = {s: runs[baseline][s][m] for s in scenes}
    order = sorted(scenes, key=lambda s: (np.nan_to_num(base_vals[s], nan=np.inf)))
    fig, ax = plt.subplots(figsize=(7.2, 0.26 * len(order) + 1.4))
    y = np.arange(len(order))[::-1]
    mat = np.array([[runs[r][s][m] for s in order] for r in labels])
    ax.hlines(y, np.nanmin(mat, 0), np.nanmax(mat, 0), color=NEUTRAL, linewidth=1.5, zorder=1)
    for i, r in enumerate(labels):
        ax.scatter(mat[i], y, s=36, color=SERIES[i % 8], marker=MARKERS[i % 8],
                   edgecolors=SURFACE, linewidths=1.2, zorder=3 + i, label=r)
    apply_xlim(ax, m, mat.ravel(), np.tile(y, len(labels)))
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"{label_for(m)}  ({direction_note(m)})")
    top = 1 - 0.55 / fig.get_figheight()
    fig.suptitle(f"{label_for(m)} per scene (sorted by {baseline}; gray line = spread across runs)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    if len(labels) > 1:
        fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.01, top + 0.005),
                   ncol=min(len(labels), 8), handletextpad=0.3, columnspacing=1.4, fontsize=8.5)
        top -= 0.3 / fig.get_figheight()
    fig.tight_layout(rect=(0, 0, 1, top))
    return fig
 
 
def fig_delta(runs, scenes, m, baseline):
    others = [r for r in runs if r != baseline]
    fig, axes = plt.subplots(1, len(others), figsize=(3.9 * len(others) + 0.9, 0.26 * len(scenes) + 1.8),
                             squeeze=False, sharey=False)
    stats = []
    sign = 1 if m in HIGHER_IS_BETTER else -1     # positive "improvement" = better
    for ax, r in zip(axes.flat, others):
        d = np.array([runs[r][s][m] - runs[baseline][s][m] for s in scenes])
        order = np.argsort(np.nan_to_num(d, nan=0.0))[::-1]
        dd, names = d[order], [scenes[i] for i in order]
        colors = [NEUTRAL if (not np.isfinite(v) or v == 0) else (BETTER if sign * v > 0 else WORSE) for v in dd]
        y = np.arange(len(dd))
        ax.barh(y, np.nan_to_num(dd), height=0.72, color=colors, zorder=2)
        ax.axvline(0, color=TEXT2, linewidth=1, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=7.5)
        ax.grid(axis="y", visible=False)
        k_neg, k_pos, p = sign_test(d)
        n_better = k_pos if sign > 0 else k_neg
        n_worse = k_neg if sign > 0 else k_pos
        ax.set_title(f"{r} − {baseline}", loc="left", pad=16)
        ax.text(0, 1.008,f"better on {n_better}, worse on {n_worse} scenes · median {np.nanmedian(d):+.3g}"
                        f" · sign test p = {p:.2g}",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5, color=TEXT2)
        ax.set_xlabel(f"difference in {label_for(m)}")
        stats.append((r, n_better, n_worse, float(np.nanmedian(d)), float(np.nanmean(d)), p))
    fig.suptitle(f"Paired change vs {baseline}: {label_for(m)}  (blue = better, red = worse; {direction_note(m)})",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.text(0.01, 0.005, "Sign test treats scenes as independent; the 24 pairs come from 11 physical scenes, "
                          "so p-values are optimistic.", fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    return fig, stats
 
 
# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="result folders and/or metrics_*.csv files")
    ap.add_argument("--baseline", default=None,
                    help="run label to compare against (default: a run ending in '_shared', else the first)")
    ap.add_argument("--out", default="plots", help="output folder")
    ap.add_argument("--metrics", nargs="*", default=None, help="only these metric columns")
    ap.add_argument("--dpi", type=int, default=160)
    ap.add_argument("--xlim", nargs="*", default=[], metavar="METRIC=LO,HI",
                    help="restrict the x range of the overview panel and per-scene chart for a "
                         "metric, e.g. --xlim time_s=0.24,0.30; points outside are marked at the edge")
    args = ap.parse_args()
    for spec in args.xlim:
        try:
            name, rng_ = spec.split("=")
            lo, hi = (float(v) for v in rng_.split(","))
        except ValueError:
            sys.exit(f"--xlim {spec!r}: expected METRIC=LO,HI, e.g. time_s=0.24,0.30")
        XLIM[name] = (lo, hi)
 
    runs = load_runs(find_csvs(args.paths))
    if len(runs) > len(SERIES):
        sys.exit(f"{len(runs)} runs found; at most {len(SERIES)} can be told apart. Pass fewer paths.")
    scenes = common_scenes(runs)
    metrics = metric_list(runs, scenes)
    if args.metrics:
        metrics = [m for m in metrics if m in args.metrics]
    baseline = args.baseline or next((r for r in runs if r.endswith("_shared")), next(iter(runs)))
    if baseline not in runs:
        sys.exit(f"--baseline {baseline!r} not among runs: {list(runs)}")
    print(f"runs: {list(runs)} | baseline: {baseline} | scenes: {len(scenes)} | metrics: {len(metrics)}")
 
    os.makedirs(os.path.join(args.out, "scenes"), exist_ok=True)
    if len(runs) > 1:
        os.makedirs(os.path.join(args.out, "delta"), exist_ok=True)
 
    summary = []
    with PdfPages(os.path.join(args.out, "report.pdf")) as pdf:
        fig = fig_overview(runs, scenes, metrics)
        fig.savefig(os.path.join(args.out, "overview.png"), dpi=args.dpi)
        pdf.savefig(fig)
        plt.close(fig)
        for m in metrics:
            safe = m.replace("%", "pct").replace("~", "")
            fig = fig_scenes(runs, scenes, m, baseline)
            fig.savefig(os.path.join(args.out, "scenes", f"{safe}.png"), dpi=args.dpi)
            pdf.savefig(fig)
            plt.close(fig)
            stats = []
            if len(runs) > 1:
                fig, stats = fig_delta(runs, scenes, m, baseline)
                fig.savefig(os.path.join(args.out, "delta", f"{safe}.png"), dpi=args.dpi)
                pdf.savefig(fig)
                plt.close(fig)
            st = {s[0]: s for s in stats}
            for r in runs:
                v = np.array([runs[r][s][m] for s in scenes])
                row = {"metric": m, "run": r, "mean": np.nanmean(v), "median": np.nanmedian(v),
                       "min": np.nanmin(v), "max": np.nanmax(v)}
                if r in st:
                    _, nb, nw, med_d, mean_d, p = st[r]
                    row.update({"vs_baseline_better": nb, "vs_baseline_worse": nw,
                                "median_diff": med_d, "mean_diff": mean_d, "sign_test_p": p})
                summary.append(row)
 
    fields = ["metric", "run", "mean", "median", "min", "max", "vs_baseline_better",
              "vs_baseline_worse", "median_diff", "mean_diff", "sign_test_p"]
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(summary)
    print(f"wrote {args.out}/overview.png, scenes/*.png" + (", delta/*.png" if len(runs) > 1 else "")
          + ", report.pdf, summary.csv")
 
 
if __name__ == "__main__":
    main()
 