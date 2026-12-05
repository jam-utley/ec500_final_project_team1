#!/usr/bin/env python3
"""
Turn a Stereo Anywhere `test.py --verbose` log into a per-scene metrics CSV that
s2m2/plot_metrics.py can read (one row per scene, S2M2-style column names).
 
Why this exists: test.py's --csv_path writes ONE row of 24-scene means per run,
so per-scene plots are impossible from it. With --verbose, test.py prints every
scene's metrics as "<index>) <metric>: <value>"; this script parses those lines.
 
Run Stereo Anywhere with --verbose and keep the log:
    python test.py --datapath data/middlebury2021/data --dataset middlebury2021 ... \
        --verbose 2>&1 | tee results/mb21.log
 
Then convert and plot (stereo anywhere alone, or next to S2M2 runs):
    python sa_log_to_csv.py results/mb21.log --datapath data/middlebury2021/data \
        --label stereoanywhere --out results/compare
    python plot_metrics.py results/compare --out plots/sa
    python plot_metrics.py results/compare path/to/s2m2/results/mb2021_S \
        --baseline S_shared --out plots/sa_vs_s2m2
 
Column mapping (Stereo Anywhere name -> CSV column):
    bad K      -> all_badK      (fraction in the log, written here as % of pixels)
    avgerr     -> all_epe       (mean absolute disparity error, px)
    rms        -> all_rms       (px)
    noc ...    -> noc_...       non-occluded px, authors' LRC masks (mask0nocc.png)
    occ ...    -> occ_...       occluded px, authors' LRC masks
    time_s, time_mono_s, time_stereo_s -> same names (seconds). Only present when
               test.py carries the timing patch (test_py_timing.patch); time_s is
               mono + stereo and lines up with S2M2's time_s column.
The all_* columns use the same definitions as S2M2's eval script (valid GT,
|pred - gt| > K for bad-K, full resolution when --oscale 1), so they line up with
its all_* columns. Stereo Anywhere's noc_* use the authors' masks; S2M2's noc~_*
use its own approximate LR check. Different masks, so they are kept apart.
 
noc_rms is dropped by default: losses.py computes it with an operator-precedence
bug (`maskocc==0 & (valid>0)`) that averages invalid pixels in as zero error.
Pass --keep-noc-rms to keep it anyway.
"""
import argparse
import csv
import glob
import os
import re
import sys
 
LINE = re.compile(r"(\d+)\) ((?:occ |noc )?(?:bad \d+(?:\.\d+)?|avgerr|rms)|time_(?:mono_|stereo_)?s): (\S+)")
REGION = {"": "all", "occ": "occ", "noc": "noc"}
NAME = {"avgerr": "epe", "rms": "rms"}
GROUP = ["all", "noc", "occ", "time"]     # column order in the CSV
 
 
def column(sa_key):
    """'noc bad 2.0' -> ('noc_bad2.0', is_fraction); 'time_s' -> ('time_s', False)."""
    if sa_key.startswith("time_"):
        return sa_key, False
    parts = sa_key.split(" ", 1)
    prefix, name = (parts[0], parts[1]) if parts[0] in ("occ", "noc") else ("", sa_key)
    if name.startswith("bad"):
        return f"{REGION[prefix]}_bad{name.split()[1]}", True
    return f"{REGION[prefix]}_{NAME[name]}", False
 
 
def scene_names(datapath):
    """Same ordering as dataloaders/middlebury2021_dataset.py: sorted(glob('*/im0.png'))."""
    files = sorted(glob.glob(os.path.join(datapath, "*/im0.png")))
    if not files:
        sys.exit(f"No */im0.png under {datapath}: pass the folder that holds the scene folders")
    return [os.path.basename(os.path.dirname(f)) for f in files]
 
 
def parse(log_path):
    """-> {index: {column: value}} for the first --tries pass only."""
    with open(log_path, errors="replace") as fh:
        text = fh.read()
    per_scene, repeats = {}, 0
    for m in LINE.finditer(text):   # finditer: tqdm's \r fragments can share a line
        idx, key, raw = int(m.group(1)), m.group(2), m.group(3)
        col, is_frac = column(key)
        try:
            val = float(raw)
        except ValueError:
            continue
        row = per_scene.setdefault(idx, {})
        if col in row:              # a second --tries pass repeats indices: keep the first
            repeats += 1
            continue
        row[col] = 100.0 * val if is_frac else val
    if not per_scene:
        sys.exit(f"No per-scene metric lines in {log_path}. Was test.py run with --verbose?")
    if repeats:
        print(f"[info] {repeats} repeated values ignored (--tries > 1); kept the first pass")
    return per_scene
 
 
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", help="output of test.py --verbose (stdout+stderr)")
    ap.add_argument("--datapath", required=True, help="the --datapath given to test.py")
    ap.add_argument("--label", default="stereoanywhere",
                    help="run name; output is metrics_<label>.csv and the plot legend uses it")
    ap.add_argument("--out", default="results/compare", help="folder for metrics_<label>.csv")
    ap.add_argument("--keep-noc-rms", action="store_true", help="keep the buggy noc_rms column")
    args = ap.parse_args()
 
    names = scene_names(args.datapath)
    per_scene = parse(args.log)
    if max(per_scene) >= len(names):
        sys.exit(f"Log has scene index {max(per_scene)} but {args.datapath} holds {len(names)} "
                 "scenes. Wrong --datapath?")
    if len(per_scene) < len(names):
        print(f"[warn] log covers {len(per_scene)} of {len(names)} scenes (--valsize, or the run stopped)")
 
    cols = sorted({c for r in per_scene.values() for c in r},
                  key=lambda c: (GROUP.index(c.split("_")[0]), c))
    if not args.keep_noc_rms and "noc_rms" in cols:
        cols.remove("noc_rms")
        print("[info] noc_rms dropped (losses.py precedence bug); --keep-noc-rms to keep it")
    if "time_s" not in cols:
        print("[info] no time_* lines in the log: test.py was run without the timing patch")
 
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, f"metrics_{args.label}.csv")
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scene"] + cols)
        for idx in sorted(per_scene):
            w.writerow([names[idx]] + [f"{per_scene[idx].get(c, float('nan')):.6g}" for c in cols])
    print(f"wrote {out_path}: {len(per_scene)} scenes x {len(cols)} metrics")
 
 
if __name__ == "__main__":
    main()
 