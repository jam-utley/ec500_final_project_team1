#!/usr/bin/env python3
"""
Stereo Anywhere vs S2M2 on Middlebury 2021: one graph per metric, both methods
on the same axes.
 
Inputs are the per-scene CSVs the project already produces:
    Stereo Anywhere : sa_log_to_csv.py          -> metrics_stereoanywhere.csv
    S2M2            : eval_middlebury2021.py    -> metrics_<model>_<disp_ln>.csv
 
Each figure is a horizontal grouped bar chart: one row per scene (sorted by the
S2M2 value), the two methods side by side, and a MEAN row on top. The subtitle
gives how many scenes each method wins and the median per-scene difference.
 
Usage:
    python compare_sa_s2m2.py \
        --sa   stereoanywhere/results/compare/metrics_stereoanywhere.csv \
        --s2m2 s2m2/results/mb2021_S/metrics_S_shared.csv \
        --out  plots/sa_vs_s2m2
 
    # also put region metrics that use DIFFERENT occlusion masks on one graph
    # (SA noc_* = authors' LRC masks, S2M2 noc~_* = approximate LR check):
    python compare_sa_s2m2.py --sa ... --s2m2 ... --pair noc_epe=noc~_epe noc_bad2.0=noc~_bad2.0
 
Outputs in --out:
    <metric>.png       one figure per metric
    compare.pdf        all figures
    compare_summary.csv  mean / median / wins per metric
 
Only metrics present in both CSVs are plotted by default: the all_* columns
(valid GT px, full resolution) and time_s (seconds per frame; SA's needs
test_timing.py / test_py_timing.patch, then sa_log_to_csv.py). Columns that
exist in one CSV only (S2M2 conf_*, noc~_*; SA occ_*, noc_*, time_mono_s,
time_stereo_s) are listed and skipped, and a missing time_s is warned about.
 
Needs: numpy, matplotlib.
"""
import argparse
import csv
import glob
import os
import re
import sys
 
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
 
# ----------------------------------------------------------------------------- style
# Same first two categorical slots as s2m2/plot_metrics.py, so colours mean the
# same thing across the project's plots. Orange is < 3:1 against white, so
# identity is also carried by the legend, the mean labels and summary CSV.
COL_SA, COL_S2 = "#257de0", "#f47230"
TEXT, TEXT2, GRID, SURFACE, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#ffffff", "#bdbdbd"
 
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "font.size": 9, "legend.frameon": False,
})
 
NON_METRICS = {"scene", "H", "W", "ndisp", "gt_valid_%"}
HIGHER_IS_BETTER = {"conf_coverage_%"}
BAD = re.compile(r"_bad(\d+(?:\.\d+)?)$")
 
 
def norm(col):
    """'all_bad2' and 'all_bad2.0' -> 'all_bad2.0', so thresholds printed either
    way by the two eval scripts still match."""
    m = BAD.search(col)
    return col[:m.start()] + f"_bad{float(m.group(1))}" if m else col
 
 
def label_for(col):
    if col.startswith("time_"):
        part = {"time_s": "total", "time_mono_s": "mono model", "time_stereo_s": "stereo net"}.get(col, col)
        return f"inference time, {part} (s/frame)"
    prefix, _, name = col.partition("_")
    region = {"all": "all valid GT px", "noc~": "approx. non-occ. px (S2M2 LR check)",
              "noc": "non-occ. px (SA LRC mask)", "occ": "occluded px (SA LRC mask)",
              "conf": "S2M2-trusted px"}.get(prefix, prefix)
    unit = "% px" if name.startswith("bad") else "px"
    nice = {"epe": "EPE", "rms": "RMS"}.get(name, name.replace("bad", "bad-"))
    return f"{nice} ({unit}), {region}"
 
 
# ----------------------------------------------------------------------------- data
def resolve(path, what):
    if os.path.isdir(path):
        hits = sorted(glob.glob(os.path.join(path, "metrics_*.csv")))
        if len(hits) != 1:
            sys.exit(f"--{what} {path}: expected exactly one metrics_*.csv, found {len(hits)}: "
                     f"{[os.path.basename(h) for h in hits]}. Pass the CSV file itself.")
        return hits[0]
    if not os.path.isfile(path):
        sys.exit(f"--{what} {path}: no such file")
    return path
 
 
def load(path):
    """-> {scene: {metric: float}} with normalised column names."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or "scene" not in rows[0]:
        sys.exit(f"{path}: no 'scene' column / no rows")
    table = {}
    for r in rows:
        vals = {}
        for k, v in r.items():
            if k in NON_METRICS:
                continue
            try:
                vals[norm(k)] = float(v)
            except (TypeError, ValueError):
                pass
        table[r["scene"]] = vals
    return table
 
 
def wins(a, b, higher_better):
    """Scenes where a beats b, b beats a (ties and NaNs not counted)."""
    ok = np.isfinite(a) & np.isfinite(b) & (a != b)
    a_better = (a > b) if higher_better else (a < b)
    return int((ok & a_better).sum()), int((ok & ~a_better).sum())
 
 
# ----------------------------------------------------------------------------- figure
def figure(scenes, sa, s2, title, xlabel, names, higher_better):
    order = np.argsort(np.nan_to_num(s2, nan=np.inf))     # best S2M2 scene first (top, under MEAN)
    if higher_better:
        order = order[::-1]
    sa_o, s2_o = sa[order], s2[order]
    rows = ["MEAN"] + [scenes[i] for i in order]
    sa_v = np.r_[np.nanmean(sa), sa_o]
    s2_v = np.r_[np.nanmean(s2), s2_o]
 
    n = len(rows)
    y = np.arange(n)[::-1].astype(float)
    y[0] += 0.6                                           # gap between MEAN and the scenes
    h = 0.38
    fig, ax = plt.subplots(figsize=(7.6, 0.3 * n + 1.9))
    ax.barh(y + h / 2 + 0.01, np.nan_to_num(sa_v), height=h, color=COL_SA, label=names[0], zorder=2)
    ax.barh(y - h / 2 - 0.01, np.nan_to_num(s2_v), height=h, color=COL_S2, label=names[1], zorder=2)
    for v, yy in ((sa_v[0], y[0] + h / 2), (s2_v[0], y[0] - h / 2)):   # labels on the means only
        ax.annotate(f"{v:.3g}", (v, yy), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT, fontweight="bold")
    ax.axhline((y[0] + y[1]) / 2 + 0.05, color=NEUTRAL, linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(rows)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_ylim(y[-1] - 0.7, y[0] + 0.7)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"{xlabel}  ({'higher' if higher_better else 'lower'} is better)")
 
    w_sa, w_s2 = wins(sa, s2, higher_better)
    d = sa - s2
    sub = (f"{names[0]} better on {w_sa}, {names[1]} better on {w_s2} of {len(scenes)} scenes · "
           f"median per-scene diff ({names[0]} − {names[1]}) {np.nanmedian(d):+.3g}")
    fig.suptitle(title, x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    top = 1 - 0.5 / fig.get_figheight()
    fig.text(0.01, top, sub, fontsize=7.8, color=TEXT2, va="top")
    top -= 0.22 / fig.get_figheight()
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.01, top),
               ncol=2, fontsize=8.5, handletextpad=0.4, columnspacing=1.4)
    top -= 0.22 / fig.get_figheight()
    fig.tight_layout(rect=(0, 0, 1, top), pad=0.3)
    return fig, w_sa, w_s2
 
 
# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sa", required=True, help="Stereo Anywhere metrics CSV (or a folder holding exactly one)")
    ap.add_argument("--s2m2", required=True, help="S2M2 metrics CSV (or a folder holding exactly one)")
    ap.add_argument("--sa-name", default="Stereo Anywhere")
    ap.add_argument("--s2m2-name", default=None, help="default: S2M2 + the CSV's run label, e.g. 'S2M2 S_shared'")
    ap.add_argument("--metrics", nargs="*", default=None, help="only these shared columns, e.g. all_epe all_bad2.0")
    ap.add_argument("--pair", nargs="*", default=[], metavar="SA_COL=S2M2_COL",
                    help="also plot columns that differ in name/definition, e.g. noc_epe=noc~_epe")
    ap.add_argument("--out", default="plots/sa_vs_s2m2")
    ap.add_argument("--dpi", type=int, default=160)
    args = ap.parse_args()
 
    sa_path, s2_path = resolve(args.sa, "sa"), resolve(args.s2m2, "s2m2")
    sa_t, s2_t = load(sa_path), load(s2_path)
    s2_name = args.s2m2_name or "S2M2 " + os.path.splitext(os.path.basename(s2_path))[0].removeprefix("metrics_")
    names = (args.sa_name, s2_name)
 
    scenes = sorted(set(sa_t) & set(s2_t))
    only = sorted(set(sa_t) ^ set(s2_t))
    if not scenes:
        sys.exit("The two CSVs share no scene names. Same --datapath / --data_root?")
    if only:
        print(f"[warn] {len(only)} scene(s) in only one CSV, dropped: {only}")
 
    sa_cols = set().union(*(sa_t[s] for s in scenes))
    s2_cols = set().union(*(s2_t[s] for s in scenes))
    shared = sorted(sa_cols & s2_cols, key=lambda c: (c.split("_")[0] != "all", c))
    if args.metrics:
        shared = [c for c in shared if c in {norm(m) for m in args.metrics}]
    print(f"[info] only in SA, skipped:   {sorted(sa_cols - s2_cols)}")
    print(f"[info] only in S2M2, skipped: {sorted(s2_cols - sa_cols)}")
    for col_set, who, fix in ((sa_cols, "Stereo Anywhere", " Run test_timing.py (not test.py) with --verbose, "
                               "then the current sa_log_to_csv.py; older versions ignore time lines."),
                              (s2_cols, "S2M2", "")):
        if "time_s" not in col_set and "time_s" in (sa_cols | s2_cols):
            print(f"[warn] NO TIMING GRAPH: {who} CSV has no time_s column.{fix}")
 
    jobs = [(c, c, label_for(c), label_for(c)) for c in shared]
    for spec in args.pair:
        try:
            a, b = (norm(x) for x in spec.split("="))
        except ValueError:
            sys.exit(f"--pair {spec!r}: expected SA_COL=S2M2_COL")
        if a not in sa_cols or b not in s2_cols:
            sys.exit(f"--pair {spec!r}: {a!r} not in SA CSV or {b!r} not in S2M2 CSV")
        jobs.append((a, b, label_for(a).split(",")[0],
                     f"{a} (SA) vs {b} (S2M2) — different pixel masks, not like-for-like"))
    if not jobs:
        sys.exit("No metrics to plot.")
 
    os.makedirs(args.out, exist_ok=True)
    summary = []
    with PdfPages(os.path.join(args.out, "compare.pdf")) as pdf:
        for a, b, xlabel, title in jobs:
            sa = np.array([sa_t[s].get(a, np.nan) for s in scenes])
            s2 = np.array([s2_t[s].get(b, np.nan) for s in scenes])
            hib = a in HIGHER_IS_BETTER
            if a == b:
                title = f"{label_for(a)}: {names[0]} vs {names[1]}"
            fig, w_sa, w_s2 = figure(scenes, sa, s2, title, xlabel, names, hib)
            key = a if a == b else f"{a}__vs__{b}"
            fig.savefig(os.path.join(args.out, key.replace("%", "pct").replace("~", "-approx") + ".png"), dpi=args.dpi)
            pdf.savefig(fig)
            plt.close(fig)
            summary.append({"metric": key, "sa_mean": np.nanmean(sa), "s2m2_mean": np.nanmean(s2),
                            "sa_median": np.nanmedian(sa), "s2m2_median": np.nanmedian(s2),
                            "median_diff_sa_minus_s2m2": np.nanmedian(sa - s2),
                            "sa_wins": w_sa, "s2m2_wins": w_s2, "n_scenes": len(scenes)})
 
    with open(os.path.join(args.out, "compare_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        for r in summary:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
 
    print(f"\n{'metric':28s} {'SA mean':>10s} {'S2M2 mean':>10s} {'SA wins':>8s} {'S2M2 wins':>10s}")
    for r in summary:
        print(f"{r['metric']:28s} {r['sa_mean']:10.4g} {r['s2m2_mean']:10.4g} {r['sa_wins']:8d} {r['s2m2_wins']:10d}")
    print(f"\nwrote {len(summary)} figures, compare.pdf and compare_summary.csv to {args.out}")
 
 
if __name__ == "__main__":
    main()
 