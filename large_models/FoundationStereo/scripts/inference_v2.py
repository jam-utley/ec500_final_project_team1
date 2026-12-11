# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import os, sys
import argparse
import csv
import logging
import time
from pathlib import Path
from typing import Optional

import imageio
import torch
import cv2
import numpy as np
import open3d as o3d

code_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(f'{code_dir}/../')
from omegaconf import OmegaConf
from core.utils.utils import InputPadder
from Utils import set_logging_format, set_seed, vis_disparity, depth2xyzmap, toOpen3dCloud
from core.foundation_stereo import FoundationStereo

MIDD_LEFT_IMAGE_NAME = 'im0.png'
MIDD_RIGHT_IMAGE_NAME = 'im1.png'
GT_DISP_NAME = 'disp0.png'          # written by dataset_maker_v4.py
GT_VALID_NAME = 'disp0_valid.png'   # written by dataset_maker_v4.py
PRED_DISP_NAME = 'pred_disp0.png'
DISP_SCALE = 64.0                   # must match dataset_maker_v4.py


def resolve_device(device=None) -> torch.device:
  """Return a torch.device. None -> 'cuda' if available, else 'cpu'."""
  if device is None:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
  device = torch.device(device)
  if device.type == 'cuda' and not torch.cuda.is_available():
    raise RuntimeError("device='cuda' requested but CUDA is not available")
  return device


def load_model(ckpt_path, device='cpu', **cfg_overrides):
  """Load FoundationStereo from a checkpoint. Call once and reuse via run_stereo(model=...).

  Args:
    ckpt_path: path to the .pth checkpoint (cfg.yaml must sit next to it).
    device: 'cpu', 'cuda', or a torch.device.
    cfg_overrides: extra config values (e.g. valid_iters=32, hiera=0).

  Returns:
    (model, cfg) tuple.
  """
  device = torch.device(device)
  cfg = OmegaConf.load(f'{os.path.dirname(ckpt_path)}/cfg.yaml')
  if 'vit_size' not in cfg:
    cfg['vit_size'] = 'vitl'
  for k, v in cfg_overrides.items():
    cfg[k] = v
  cfg = OmegaConf.create(cfg)

  model = FoundationStereo(cfg)
  # weights_only=False: newer PyTorch defaults to True, which can reject the full checkpoint dict.
  # Only do this for checkpoints you trust (this one is the official release).
  ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
  logging.info(f"ckpt global_step:{ckpt['global_step']}, epoch:{ckpt['epoch']}")
  model.load_state_dict(ckpt['model'])
  model.to(device)
  model.eval()
  return model, cfg


def save_disparity_png(disp: np.ndarray, path: Path) -> None:
  """Save disparity (pixels) as a 16-bit PNG with value = disp * DISP_SCALE."""
  disp = np.nan_to_num(disp, nan=0.0, posinf=0.0, neginf=0.0)
  if disp.max() * DISP_SCALE > 65535:
    logging.warning(f"{path}: disparity exceeds 16-bit range, clipping")
  scaled = np.clip(np.round(disp * DISP_SCALE), 0, 65535).astype(np.uint16)
  cv2.imwrite(str(path), scaled)


def read_ndisp(scene_dir: Path) -> Optional[int]:
  """Read ndisp (the scene's max disparity at full resolution) from calib.txt."""
  calib = scene_dir / 'calib.txt'
  if not calib.exists():
    return None
  for line in calib.read_text().splitlines():
    if line.startswith('ndisp='):
      return int(float(line.split('=')[1]))
  return None


def _load_gt(scene_dir: Path):
  gt_path = scene_dir / GT_DISP_NAME
  valid_path = scene_dir / GT_VALID_NAME
  if not (gt_path.exists() and valid_path.exists()):
    logging.warning(f"{scene_dir.name}: GT PNGs not found, skipping metrics")
    return None, None
  gt = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED).astype(np.float32) / DISP_SCALE
  valid = cv2.imread(str(valid_path), cv2.IMREAD_UNCHANGED) > 0
  return gt, valid


def _metrics(pred, gt, valid) -> dict:
  err = np.abs(pred[valid] - gt[valid])
  return dict(rmse=float(np.sqrt(np.mean(err ** 2))),
              bad2=float((err > 2.0).mean()),
              n_valid=int(valid.sum()))


def evaluate(pred: np.ndarray, scene_dir: Path) -> Optional[dict]:
  """Compare a full-resolution predicted disparity (pixels) with the GT PNGs."""
  gt, valid = _load_gt(scene_dir)
  if gt is None:
    return None
  if pred.shape != gt.shape:
    raise ValueError(f"{scene_dir.name}: pred {pred.shape} != gt {gt.shape}")
  return _metrics(pred, gt, valid)


def evaluate_lowres(pred_low: np.ndarray, scene_dir: Path) -> Optional[dict]:
  """Score at the resolution the model ran at, by downscaling the GT to match."""
  gt, valid = _load_gt(scene_dir)
  if gt is None:
    return None
  H, W = pred_low.shape
  ratio = W / gt.shape[1]   # equals scale, up to rounding
  # Nearest-neighbor so valid/invalid and fg/bg pixels are never blended
  gt_low = cv2.resize(gt, (W, H), interpolation=cv2.INTER_NEAREST) * ratio
  valid_low = cv2.resize(valid.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
  return _metrics(pred_low, gt_low, valid_low)


def run_stereo(
    data_dir=f'{code_dir}/../dataset',
    intrinsic_file=f'{code_dir}/../assets/K.txt',
    ckpt_dir=f'{code_dir}/../pretrained_models/23-51-11/model_best_bp2.pth',
    out_dir=f'{code_dir}/../output/',
    scale=1.0,
    hiera=0,
    z_far=10.0,
    valid_iters=12,
    max_disp=320,
    get_pc=False,
    remove_invisible=True,
    denoise_cloud=False,
    denoise_nb_points=30,
    denoise_radius=0.03,
    visualize=False,
    device=None,
    model=None,
    seed=0,
):
  """Run FoundationStereo on every Middlebury scene folder in data_dir.

  For each scene (a folder containing im0.png / im1.png) this writes, under
  out_dir/<scene>/: pred_disp0.png (16-bit, disparity * DISP_SCALE, at the
  ground-truth resolution), left.png, right.png and disp_vis.png. If the GT PNGs
  from dataset_maker_v4.py are present, RMSE / bad-2.0 are computed over the
  valid GT pixels, both at full resolution and at the inference resolution, and a
  summary is written to out_dir/metrics.csv.

  Args:
    data_dir: top-level folder holding one sub-folder per scene.
    intrinsic_file: text file; line 1 = flattened 3x3 K, line 2 = baseline (m).
      Only used with get_pc, and it is NOT per-scene, so leave get_pc off for Middlebury.
    ckpt_dir: path to the pretrained checkpoint (ignored if `model` is given).
    out_dir: output directory (created if missing, never deleted).
    scale: downsize factor, must be <= 1. The saved prediction is resized back to the
      GT resolution and its values multiplied by 1/scale.
    hiera: use hierarchical inference (intended for high-res images, >1K).
    z_far: max depth (m) kept in the point cloud.
    valid_iters: number of flow-field updates in the forward pass.
    max_disp: maximum disparity (in pixels at the resized resolution).
    get_pc: compute and save depth + point cloud (not meaningful for Middlebury, see above).
    remove_invisible: drop points seen in only one of the two images (point cloud only).
    denoise_cloud: apply radius outlier removal to the point cloud.
    denoise_nb_points, denoise_radius: parameters for outlier removal.
    visualize: show the OpenCV window / Open3D viewer for every scene (blocks until closed).
    device: 'cpu' / 'cuda' / torch.device, or None to auto-select. Ignored if `model` is given.
    model: a preloaded model from load_model(), to avoid reloading per call.
    seed: random seed (None to skip).

  Returns:
    dict mapping scene name -> dict(disp, time, metrics, metrics_low).
  """
  assert scale <= 1, "scale must be <=1"
  if seed is not None:
    set_seed(seed)

  if model is None:
    model, _ = load_model(ckpt_dir, device=resolve_device(device))
  device = next(model.parameters()).device
  logging.info(f"Using device: {device}")
  model.args.max_disp = max_disp

  out_path = Path(out_dir)
  out_path.mkdir(parents=True, exist_ok=True)

  scenes = sorted(d for d in Path(data_dir).iterdir()
                  if d.is_dir() and (d / MIDD_LEFT_IMAGE_NAME).exists())
  if not scenes:
    raise SystemExit(f"No scene folders with {MIDD_LEFT_IMAGE_NAME} found in {data_dir}")
  logging.info(f"Found {len(scenes)} scenes")

  results = {}
  inference_times = []

  for scene_dir in scenes:
    name = scene_dir.name
    scene_out = out_path / name
    scene_out.mkdir(parents=True, exist_ok=True)
    logging.info(f"=== {name} ===")

    # ---- load images ----
    img0 = imageio.imread(scene_dir / MIDD_LEFT_IMAGE_NAME)
    img1 = imageio.imread(scene_dir / MIDD_RIGHT_IMAGE_NAME)
    if len(img0.shape) == 2:
      img0 = np.tile(img0[..., None], (1, 1, 3))
      img1 = np.tile(img1[..., None], (1, 1, 3))
    img0 = img0[..., :3]
    img1 = img1[..., :3]
    gt_H, gt_W = img0.shape[:2]   # original (GT) resolution

    ndisp = read_ndisp(scene_dir)
    if ndisp is not None and ndisp * scale > max_disp:
      logging.warning(f"{name}: ndisp={ndisp} (x{scale} = {ndisp * scale:.0f}) "
                      f"exceeds max_disp={max_disp}; far-range errors are likely")

    img0 = cv2.resize(img0, fx=scale, fy=scale, dsize=None)
    img1 = cv2.resize(img1, dsize=(img0.shape[1], img0.shape[0]))
    H, W = img0.shape[:2]
    img0_ori = img0.copy()
    img1_ori = img1.copy()
    logging.info(f"img0: {img0.shape}")
    imageio.imwrite(scene_out / 'left.png', img0)
    imageio.imwrite(scene_out / 'right.png', img1)

    img0 = torch.as_tensor(img0).to(device).float()[None].permute(0, 3, 1, 2)
    img1 = torch.as_tensor(img1).to(device).float()[None].permute(0, 3, 1, 2)
    padder = InputPadder(img0.shape, divis_by=32, force_square=False)
    img0, img1 = padder.pad(img0, img1)

    # ---- inference ----
    if device.type == 'cuda':
      torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
      if not hiera:
        disp = model.forward(img0, img1, iters=valid_iters, test_mode=True)
      else:
        disp = model.run_hierachical(img0, img1, iters=valid_iters, test_mode=True, small_ratio=0.5)
    if device.type == 'cuda':
      torch.cuda.synchronize()   # GPU work is async; wait before stopping the clock
    inference_time = time.perf_counter() - start
    logging.info(f"forward done in {inference_time:.4f} s")
    inference_times.append(inference_time)

    disp = padder.unpad(disp.float())
    disp = disp.data.cpu().numpy().reshape(H, W).clip(0, None)

    # ---- save prediction at GT resolution, in the same format as the GT PNG ----
    if (H, W) != (gt_H, gt_W):
      # Disparity is in pixels, so rescale the values along with the image size
      disp_full = cv2.resize(disp, (gt_W, gt_H), interpolation=cv2.INTER_LINEAR) * (gt_W / W)
    else:
      disp_full = disp
    save_disparity_png(disp_full, scene_out / PRED_DISP_NAME)

    metrics = evaluate(disp_full, scene_dir)
    metrics_low = evaluate_lowres(disp, scene_dir)   # disp = prediction at inference resolution
    if metrics:
      logging.info(f"{name}: RMSE={metrics['rmse']:.3f}px  bad2={metrics['bad2'] * 100:.2f}%")
    if metrics_low:
      logging.info(f"{name}: low-res RMSE={metrics_low['rmse']:.3f}px  "
                   f"bad2={metrics_low['bad2'] * 100:.2f}%")

    # ---- disparity visualization ----
    vis = vis_disparity(disp)
    vis = np.concatenate([img0_ori, img1_ori, vis], axis=1)
    imageio.imwrite(scene_out / 'disp_vis.png', vis)
    if visualize:
      s = 1280 / vis.shape[1]
      resized_vis = cv2.resize(vis, (int(vis.shape[1] * s), int(vis.shape[0] * s)))
      cv2.imshow('disp', resized_vis[:, :, ::-1])
      cv2.waitKey(0)

    # ---- depth / point cloud (optional; uses the single intrinsic_file, not per-scene calib) ----
    if get_pc:
      disp_pc = disp.copy()
      if remove_invisible:
        yy, xx = np.meshgrid(np.arange(disp_pc.shape[0]), np.arange(disp_pc.shape[1]), indexing='ij')
        disp_pc[(xx - disp_pc) < 0] = np.inf

      with open(intrinsic_file, 'r') as f:
        lines = f.readlines()
        K = np.array(list(map(float, lines[0].rstrip().split()))).astype(np.float32).reshape(3, 3)
        baseline = float(lines[1])
      K[:2] *= scale
      depth = K[0, 0] * baseline / disp_pc
      np.save(scene_out / 'depth_meter.npy', depth)

      xyz_map = depth2xyzmap(depth, K)
      pcd = toOpen3dCloud(xyz_map.reshape(-1, 3), img0_ori.reshape(-1, 3))
      pts = np.asarray(pcd.points)
      keep_mask = (pts[:, 2] > 0) & (pts[:, 2] <= z_far)
      keep_ids = np.arange(len(pts))[keep_mask]
      pcd = pcd.select_by_index(keep_ids)
      o3d.io.write_point_cloud(str(scene_out / 'cloud.ply'), pcd)
      logging.info(f"PCL saved to {scene_out}")

      if denoise_cloud:
        logging.info("[Optional step] denoise point cloud...")
        _, ind = pcd.remove_radius_outlier(nb_points=denoise_nb_points, radius=denoise_radius)
        pcd = pcd.select_by_index(ind)
        o3d.io.write_point_cloud(str(scene_out / 'cloud_denoise.ply'), pcd)

      if visualize:
        logging.info("Visualizing point cloud. Press ESC to exit.")
        viewer = o3d.visualization.Visualizer()
        viewer.create_window()
        viewer.add_geometry(pcd)
        viewer.get_render_option().point_size = 1.0
        viewer.get_render_option().background_color = np.array([0.5, 0.5, 0.5])
        viewer.run()
        viewer.destroy_window()

    results[name] = dict(disp=disp_full, time=inference_time, metrics=metrics,
                         metrics_low=metrics_low)

    # Full-resolution Middlebury scenes are big; release GPU memory between scenes
    del img0, img1
    if device.type == 'cuda':
      torch.cuda.empty_cache()

  if visualize:
    cv2.destroyAllWindows()

  # ---- summary ----
  with open(out_path / 'metrics.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['scene', 'rmse_px', 'bad2', 'n_valid', 'rmse_lowres_px', 'bad2_lowres', 'time_s'])
    for name, r in results.items():
      m = r['metrics'] or {}
      ml = r['metrics_low'] or {}
      writer.writerow([name, m.get('rmse', ''), m.get('bad2', ''), m.get('n_valid', ''),
                       ml.get('rmse', ''), ml.get('bad2', ''), f"{r['time']:.4f}"])

  rmses = [r['metrics']['rmse'] for r in results.values() if r['metrics']]
  if rmses:
    print(f"Mean RMSE (full-res) over {len(rmses)} scenes: {np.mean(rmses):.3f} px")
  rmses_low = [r['metrics_low']['rmse'] for r in results.values() if r['metrics_low']]
  if rmses_low:
    print(f"Mean RMSE (inference-res) over {len(rmses_low)} scenes: {np.mean(rmses_low):.3f} px")
  if inference_times:
    print(f"Median inference time: {np.median(inference_times):.4f} s")
    if len(inference_times) > 1:
      print(f"Mean excluding first (warm-up) run: {np.mean(inference_times[1:]):.4f} s")
  print(f"Per-scene results: {out_path / 'metrics.csv'}")

  return results
