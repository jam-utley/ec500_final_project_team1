#!/usr/bin/env python3
"""
Evaluate S2M2 (https://github.com/junhong-3dv/s2m2) on the Middlebury 2021
Mobile stereo datasets (https://vision.middlebury.edu/stereo/data/scenes2021/).
 
Expected data layout (this is what all.zip unpacks to):
    <data_root>/<scene>/im0.png, im1.png, disp0.pfm, disp1.pfm, calib.txt
 
Usage (from the repo root, after `pip install -e .`):
    python tools/eval_middlebury2021.py --data_root data/middlebury2021 \
        --model_type S --out_dir results/mb2021_S
 
Metrics are computed at FULL resolution against disp0.pfm:
  * EPE, RMS, and bad-0.5/1/2/4 (% of pixels with |error| > threshold)
  * "all"   = every pixel with finite, positive GT disparity
  * "noc~"  = an APPROXIMATE non-occluded mask built here by a left-right
              consistency check between disp0.pfm and disp1.pfm (Middlebury
              2021 ships no official occlusion mask). Not an official metric.
  * "conf"  = error restricted to the pixels S2M2 itself trusts
              (pred_conf > 0.1 and pred_occ > 0.5, the same rule as the repo's
              visualize_stereo_results_2d), plus the coverage of that mask.
"""
import argparse
import csv
import os
import re
import sys
import time
 
import cv2
import numpy as np
import torch
 
from s2m2.core.model.s2m2 import S2M2
from s2m2.core.utils.image_utils import image_pad, image_crop
 
MODEL_CONFIG = {  # copied from s2m2/core/utils/model_utils.py::load_model
    "S": (128, 1),
    "M": (192, 2),
    "L": (256, 3),
    "XL": (384, 3),
}
 
 
# ----------------------------------------------------------------------------- I/O
def read_pfm(path):
    """Read a Middlebury PFM file -> float32 array (H, W), top row first."""
    with open(path, "rb") as f:
        header = f.readline().decode("ascii").strip()
        if header not in ("Pf", "PF"):
            raise ValueError(f"{path}: not a PFM file (header {header!r})")
        channels = 1 if header == "Pf" else 3
        dims = f.readline().decode("ascii").strip()
        while dims.startswith("#"):
            dims = f.readline().decode("ascii").strip()
        w, h = map(int, dims.split())
        scale = float(f.readline().decode("ascii").strip())
        endian = "<" if scale < 0 else ">"
        data = np.fromfile(f, dtype=endian + "f4", count=w * h * channels)
    shape = (h, w) if channels == 1 else (h, w, 3)
    return np.flipud(data.reshape(shape)).astype(np.float32)
 
 
def write_pfm(path, disp):
    """Write a single-channel float32 PFM (little-endian), Middlebury convention."""
    disp = np.flipud(np.asarray(disp, dtype="<f4"))
    with open(path, "wb") as f:
        f.write(b"Pf\n")
        f.write(f"{disp.shape[1]} {disp.shape[0]}\n".encode())
        f.write(b"-1\n")
        disp.tofile(f)
 
 
def read_calib(path):
    """Parse Middlebury calib.txt (cam0/cam1 matrices + scalar fields)."""
    calib = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or "=" not in line:
                continue
            key, val = (s.strip() for s in line.split("=", 1))
            if val.startswith("["):
                nums = [float(x) for x in re.split(r"[\s;]+", val.strip("[]").strip()) if x]
                calib[key] = np.array(nums).reshape(3, 3)
            else:
                calib[key] = float(val)
    return calib
 
 
def read_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
 
 
# ----------------------------------------------------------------------------- model
class SplitLayerNorm(torch.nn.Module):
    """Drop-in for DispInit.layer_norm. DispInit.forward calls
    self.layer_norm(...) once on the left and right features stacked along the
    batch axis (left first), then splits them with .chunk(2, dim=0). This module
    normalises each half with its own LayerNorm, so the forward code is untouched."""
 
    def __init__(self, ln_left, ln_right):
        super().__init__()
        self.ln_left, self.ln_right = ln_left, ln_right
 
    def forward(self, x):
        left, right = x.chunk(2, dim=0)
        return torch.cat([self.ln_left(left), self.ln_right(right)], dim=0)
 
 
def apply_disp_ln_variant(model, state, variant, ch):
    """EXPERIMENT. The checkpoint holds disp_init.layer_norm1, which the released
    code never uses. How the trained network used it is unknown; these variants
    are hypotheses to be compared on accuracy:
      shared : repo behaviour, layer_norm on both views (layer_norm1 ignored)
      split  : layer_norm on left,  layer_norm1 on right
      swap   : layer_norm1 on left, layer_norm on right
    """
    if variant == "shared":
        return
    if "disp_init.layer_norm1.weight" not in state:
        sys.exit("--disp_ln split/swap needs disp_init.layer_norm1 in the checkpoint")
    ln0 = model.disp_init.layer_norm                      # already loaded from the checkpoint
    ln1 = torch.nn.LayerNorm(ch, elementwise_affine=True, eps=ln0.eps)
    ln1.load_state_dict({"weight": state["disp_init.layer_norm1.weight"],
                         "bias": state["disp_init.layer_norm1.bias"]})
    model.disp_init.layer_norm = SplitLayerNorm(ln0, ln1) if variant == "split" else SplitLayerNorm(ln1, ln0)
    print(f"[experiment] DispInit LayerNorm variant: {variant}")
 
 
def build_model(weights_dir, model_type, use_positivity, refine_iter, device, disp_ln="shared"):
    ch, ntr = MODEL_CONFIG[model_type]
    ckpt_path = os.path.join(weights_dir, f"CH{ch}NTR{ntr}.pth")
    if not os.path.isfile(ckpt_path):
        sys.exit(f"Checkpoint not found: {ckpt_path}")
    model = S2M2(feature_channels=ch, dim_expansion=1, num_transformer=ntr,
                 use_positivity=use_positivity, refine_iter=refine_iter)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)["state_dict"]
    # The repo's my_load_state_dict uses strict=False, so missing keys pass
    # silently. Report missing/unexpected keys explicitly instead.
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"[warn] missing keys: {len(missing)}, unexpected keys: {len(unexpected)}")
        print("       first missing:", missing[:5], " first unexpected:", unexpected[:5])
    else:
        print(f"Loaded {ckpt_path} (all keys matched)")
    apply_disp_ln_variant(model, state, disp_ln, ch)
    return model.eval().to(device)
 
 
@torch.inference_mode()
def infer(model, left, right, device, fp16):
    """left/right: uint8 RGB (H, W, 3). Returns disp, occ, conf as float32 numpy (H, W)."""
    h, w = left.shape[:2]
    to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)[None].float().to(device)
    l_pad, r_pad = image_pad(to_t(left), 32), image_pad(to_t(right), 32)
    use_amp = fp16 and device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        disp, occ, conf = model(l_pad, r_pad)
    out = [image_crop(x, (h, w)).squeeze().float().cpu().numpy() for x in (disp, occ, conf)]
    return out
 
 
def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
 
 
# ----------------------------------------------------------------------------- metrics
THRESH = (0.5, 1.0, 2.0, 4.0)
 
 
def lr_consistency_mask(d0, d1, tol=1.0):
    """Approximate non-occluded mask: left pixel x with disparity d is kept if the
    right GT disparity at x-d agrees within `tol` px. Invalid GT -> False."""
    h, w = d0.shape
    valid0 = np.isfinite(d0) & (d0 > 0)
    xs = np.arange(w)[None, :].repeat(h, 0)
    xr = np.round(xs - np.where(valid0, d0, 0)).astype(int)
    inside = valid0 & (xr >= 0) & (xr < w)
    rows = np.arange(h)[:, None].repeat(w, 1)
    d1_at = np.full_like(d0, np.nan)
    d1_at[inside] = d1[rows[inside], xr[inside]]
    return inside & np.isfinite(d1_at) & (np.abs(d0 - d1_at) <= tol)
 
 
def error_stats(pred, gt, mask):
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "epe": np.nan, "rms": np.nan, **{f"bad{t}": np.nan for t in THRESH}}
    err = np.abs(pred[mask] - gt[mask]).astype(np.float64)
    stats = {"n": n, "epe": err.mean(), "rms": np.sqrt((err ** 2).mean())}
    for t in THRESH:
        stats[f"bad{t}"] = 100.0 * (err > t).mean()
    return stats
 
 
def colorize(disp, vmin, vmax):
    d = np.clip((disp - vmin) / max(vmax - vmin, 1e-6), 0, 1)
    return cv2.applyColorMap((d * 255).astype(np.uint8), cv2.COLORMAP_JET)
 
 
# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True, help="folder containing the 24 scene folders")
    p.add_argument("--weights_dir", default="weights/pretrain_weights")
    p.add_argument("--model_type", default="S", choices=list(MODEL_CONFIG))
    p.add_argument("--num_refine", type=int, default=3)
    p.add_argument("--scenes", nargs="*", default=None, help="subset, e.g. chess1 artroom1")
    p.add_argument("--scale", type=float, default=1.0,
                   help="run the network at this image scale (e.g. 0.5); prediction is "
                        "upsampled and multiplied by 1/scale before full-res evaluation")
    p.add_argument("--allow_negative", action="store_true",
                   help="disable the positivity clamp (repo default is clamp ON)")
    p.add_argument("--fp32", action="store_true", help="disable fp16 autocast on CUDA")
    p.add_argument("--disp_ln", default="shared", choices=["shared", "split", "swap"],
                   help="EXPERIMENT: how DispInit normalises left/right features "
                        "(shared = repo behaviour; split/swap also use the unused "
                        "disp_init.layer_norm1 from the checkpoint)")
    p.add_argument("--out_dir", default="results/middlebury2021")
    p.add_argument("--no_vis", action="store_true")
    args = p.parse_args()
 
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("[warn] CUDA not available: running on CPU (fp32). Expect this to be very slow.")
    torch.backends.cudnn.benchmark = True
    os.makedirs(args.out_dir, exist_ok=True)
 
    model = build_model(args.weights_dir, args.model_type, not args.allow_negative,
                        args.num_refine, device, args.disp_ln)
 
    scenes = args.scenes or sorted(
        d for d in os.listdir(args.data_root)
        if os.path.isfile(os.path.join(args.data_root, d, "disp0.pfm")))
    if not scenes:
        sys.exit(f"No scene folders with disp0.pfm under {args.data_root}")
 
    rows = []
    for i, scene in enumerate(scenes):
        sdir = os.path.join(args.data_root, scene)
        left, right = read_rgb(os.path.join(sdir, "im0.png")), read_rgb(os.path.join(sdir, "im1.png"))
        gt0 = read_pfm(os.path.join(sdir, "disp0.pfm"))
        calib = read_calib(os.path.join(sdir, "calib.txt"))
        H, W = left.shape[:2]
        assert gt0.shape == (H, W), f"{scene}: GT {gt0.shape} vs image {(H, W)}"
 
        if args.scale != 1.0:
            size = (round(W * args.scale), round(H * args.scale))
            l_in = cv2.resize(left, size, interpolation=cv2.INTER_AREA)
            r_in = cv2.resize(right, size, interpolation=cv2.INTER_AREA)
        else:
            l_in, r_in = left, right
 
        if i == 0:  # warm-up (cudnn autotune / lazy init) so timing is not inflated
            infer(model, l_in, r_in, device, not args.fp32)
        sync(device)
        t0 = time.perf_counter()
        disp, occ, conf = infer(model, l_in, r_in, device, not args.fp32)
        sync(device)
        dt = time.perf_counter() - t0
 
        if args.scale != 1.0:
            disp = cv2.resize(disp, (W, H), interpolation=cv2.INTER_LINEAR) / args.scale
            occ = cv2.resize(occ, (W, H), interpolation=cv2.INTER_LINEAR)
            conf = cv2.resize(conf, (W, H), interpolation=cv2.INTER_LINEAR)
 
        valid = np.isfinite(gt0) & (gt0 > 0)
        disp1_path = os.path.join(sdir, "disp1.pfm")
        noc = lr_consistency_mask(gt0, read_pfm(disp1_path)) if os.path.isfile(disp1_path) else valid
        trusted = (conf > 0.1) & (occ > 0.5)
 
        s_all = error_stats(disp, gt0, valid)
        s_noc = error_stats(disp, gt0, noc)
        s_conf = error_stats(disp, gt0, valid & trusted)
        coverage = 100.0 * (valid & trusted).sum() / max(valid.sum(), 1)
 
        row = {"scene": scene, "H": H, "W": W, "ndisp": calib.get("ndisp", np.nan),
               "gt_valid_%": 100.0 * valid.mean(), "time_s": dt, "conf_coverage_%": coverage}
        for tag, s in (("all", s_all), ("noc~", s_noc), ("conf", s_conf)):
            for k, v in s.items():
                if k != "n":
                    row[f"{tag}_{k}"] = v
        rows.append(row)
        print(f"[{i+1:2d}/{len(scenes)}] {scene:10s} {W}x{H}  {dt:6.2f}s  "
              f"all EPE {s_all['epe']:.3f} bad2 {s_all['bad2.0']:5.2f}%  |  "
              f"noc~ EPE {s_noc['epe']:.3f} bad2 {s_noc['bad2.0']:5.2f}%  |  "
              f"conf-cov {coverage:5.1f}% bad2 {s_conf['bad2.0']:5.2f}%")
 
        write_pfm(os.path.join(args.out_dir, f"{scene}_disp0_S2M2.pfm"), disp)
        if not args.no_vis:
            vmin = calib.get("vmin", np.nanmin(gt0[valid]))
            vmax = calib.get("vmax", np.nanmax(gt0[valid]))
            err = np.where(valid, np.abs(disp - gt0), 0)
            err_vis = cv2.applyColorMap(np.clip(err / 4.0 * 255, 0, 255).astype(np.uint8),
                                        cv2.COLORMAP_INFERNO)
            err_vis[~valid] = 0
            gt_vis = colorize(np.where(valid, gt0, 0), vmin, vmax)
            panel = np.vstack([np.hstack([cv2.cvtColor(left, cv2.COLOR_RGB2BGR), gt_vis]),
                               np.hstack([colorize(disp, vmin, vmax), err_vis])])
            cv2.imwrite(os.path.join(args.out_dir, f"{scene}_panel.jpg"),
                        cv2.resize(panel, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
 
    csv_path = os.path.join(args.out_dir, f"metrics_{args.model_type}_{args.disp_ln}.csv")
    with open(csv_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
 
    keys = ["all_epe", "all_rms", "all_bad0.5", "all_bad1.0", "all_bad2.0", "all_bad4.0",
            "noc~_epe", "noc~_bad2.0", "conf_bad2.0", "conf_coverage_%", "time_s"]
    print("\nMean over", len(rows), "scenes (unweighted average of per-scene values):")
    for k in keys:
        print(f"  {k:16s} {np.nanmean([r[k] for r in rows]):8.3f}")
    print("Per-scene metrics written to", csv_path)
 
 
if __name__ == "__main__":
    main()
 