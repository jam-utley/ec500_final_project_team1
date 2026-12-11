# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import os, sys
code_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(f'{code_dir}/../')

import argparse
import csv
import logging
import time
from pathlib import Path
from typing import Optional, Union

import cv2
import imageio
import numpy as np
import torch
import yaml
from omegaconf import OmegaConf

from core.utils.utils import InputPadder
from Utils import (
    AMP_DTYPE, set_logging_format, set_seed, vis_disparity,
    depth2xyzmap, toOpen3dCloud, o3d,
)
print(AMP_DTYPE)
MIDD_LEFT_IMAGE_NAME = 'im0.png'
MIDD_RIGHT_IMAGE_NAME = 'im1.png'
GT_DISP_NAME = 'disp0.png'          # written by dataset_maker_v4.py
GT_VALID_NAME = 'disp0_valid.png'   # written by dataset_maker_v4.py
PRED_DISP_NAME = 'pred_disp0.png'
DISP_SCALE = 64.0                   # must match dataset_maker_v4.py


def resolve_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
  """Return a torch.device. None -> 'cuda' if available, else 'cpu'."""
  if device is None:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
  device = torch.device(device)
  if device.type == 'cuda' and not torch.cuda.is_available():
    raise RuntimeError("device='cuda' requested but CUDA is not available")
  return device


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


def evaluate(pred: np.ndarray, scene_dir: Path) -> Optional[dict]:
  """Compare a full-resolution predicted disparity (pixels) with the GT PNGs."""
  gt_path = scene_dir / GT_DISP_NAME
  valid_path = scene_dir / GT_VALID_NAME
  if not (gt_path.exists() and valid_path.exists()):
    logging.warning(f"{scene_dir.name}: GT PNGs not found, skipping metrics")
    return None
  gt = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED).astype(np.float32) / DISP_SCALE
  valid = cv2.imread(str(valid_path), cv2.IMREAD_UNCHANGED) > 0
  if pred.shape != gt.shape:
    raise ValueError(f"{scene_dir.name}: pred {pred.shape} != gt {gt.shape}")
  err = np.abs(pred[valid] - gt[valid])
  return dict(rmse=float(np.sqrt(np.mean(err ** 2))),
              bad2=float((err > 2.0).mean()),
              n_valid=int(valid.sum()))


def evaluate_lowres(pred_low: np.ndarray, scene_dir: Path) -> Optional[dict]:
  """Score at the resolution the model ran at, by downscaling the GT to match."""
  gt_path = scene_dir / GT_DISP_NAME
  valid_path = scene_dir / GT_VALID_NAME
  if not (gt_path.exists() and valid_path.exists()):
    return None
  gt = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED).astype(np.float32) / DISP_SCALE
  valid = cv2.imread(str(valid_path), cv2.IMREAD_UNCHANGED) > 0

  H, W = pred_low.shape
  ratio = W / gt.shape[1]   # equals args.scale, up to rounding
  # Nearest-neighbor so valid/invalid and fg/bg pixels are never blended
  gt_low = cv2.resize(gt, (W, H), interpolation=cv2.INTER_NEAREST) * ratio
  valid_low = cv2.resize(valid.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0

  err = np.abs(pred_low[valid_low] - gt_low[valid_low])
  return dict(rmse=float(np.sqrt(np.mean(err ** 2))),
              bad2=float((err > 2.0).mean()),
              n_valid=int(valid_low.sum()))


def run_stereo(
    model_dir: str = f'{code_dir}/../weights/23-36-37/model_best_bp2_serialize.pth',
    data_dir: str = f'{code_dir}/dataset',
    intrinsic_file: str = f'{code_dir}/../demo_data/K.txt',
    out_dir: str = '/home/bowen/debug/stereo_output',
    remove_invisible: int = 1,
    denoise_cloud: int = 0,
    denoise_nb_points: int = 30,
    denoise_radius: float = 0.03,
    scale: float = 1.0,
    hiera: int = 0,
    get_pc: bool = False,
    valid_iters: int = 8,
    max_disp: int = 320,
    zfar: float = 100.0,
    device: Optional[Union[str, torch.device]] = None,
    visualize: bool = False,
    seed: int = 0,
) -> dict:
  """Run stereo inference on every Middlebury scene folder in data_dir.

  For each scene (a folder containing im0.png / im1.png) this writes, under
  out_dir/<scene>/: pred_disp0.png (16-bit, disparity * DISP_SCALE, at the
  ground-truth resolution), left.png, right.png and disp_vis.png. If the GT PNGs
  from dataset_maker_v4.py are present, RMSE / bad-2.0 are computed over the
  valid GT pixels and a summary is written to out_dir/metrics.csv.

  Args:
    model_dir: path to the serialized model (.pth). A cfg.yaml must sit next to it.
    data_dir: top-level folder holding one sub-folder per scene.
    intrinsic_file: text file; line 1 = flattened 3x3 K, line 2 = baseline (meters).
      Only used with get_pc, and it is NOT per-scene, so leave get_pc off for Middlebury.
    out_dir: output directory (created if missing, never deleted).
    remove_invisible: set disparity to inf where the right-image match falls outside the image
      (only affects the point cloud, not the saved PNG).
    denoise_cloud: apply voxel downsample + radius outlier removal to the cloud.
    denoise_nb_points / denoise_radius: radius outlier removal parameters.
    scale: resize factor applied to the input images. The saved prediction is resized
      back to the GT resolution and its values multiplied by 1/scale.
    hiera: use hierarchical inference (run_hierachical) instead of the normal forward.
    get_pc: save the point cloud (and depth map).
    valid_iters: number of flow-field updates during the forward pass.
    max_disp: maximum disparity (in pixels at the resized resolution).
    zfar: max depth to include in the point cloud.
    device: 'cuda', 'cuda:1', 'cpu', ... or None to auto-select.
    visualize: show the OpenCV window / Open3D viewer for every scene (blocks until closed).
    seed: random seed.

  Returns:
    dict mapping scene name -> dict(disp, time, metrics).
  """
  set_logging_format()
  set_seed(seed)

  device = resolve_device(device)
  logging.info(f"Using device: {device}")

  out_path = Path(out_dir)
  out_path.mkdir(parents=True, exist_ok=True)

  # Merge the model's cfg.yaml with the call arguments (call arguments win)
  call_args = dict(
      model_dir=model_dir, data_dir=data_dir,
      intrinsic_file=intrinsic_file, out_dir=out_dir,
      remove_invisible=remove_invisible, denoise_cloud=denoise_cloud,
      denoise_nb_points=denoise_nb_points, denoise_radius=denoise_radius,
      scale=scale, hiera=hiera, get_pc=get_pc, valid_iters=valid_iters,
      max_disp=max_disp, zfar=zfar, device=str(device),
  )
  with open(f'{os.path.dirname(model_dir)}/cfg.yaml', 'r') as ff:
    cfg: dict = yaml.safe_load(ff)
  for k, v in call_args.items():
    if v is not None:
      cfg[k] = v
  args = OmegaConf.create(cfg)
  logging.info(f"args:\n{args}")

  scenes = sorted(d for d in Path(args.data_dir).iterdir()
                  if d.is_dir() and (d / MIDD_LEFT_IMAGE_NAME).exists())
  if not scenes:
    raise SystemExit(f"No scene folders with {MIDD_LEFT_IMAGE_NAME} found in {args.data_dir}")
  logging.info(f"Found {len(scenes)} scenes")

  results = {}
  inference_times = []

  with torch.no_grad():
    model = torch.load(args.model_dir, map_location='cpu', weights_only=False)
    model.args.valid_iters = args.valid_iters
    model.args.max_disp = args.max_disp
    model.to(device)
    model.eval()
    print(next(model.parameters()).dtype)
    print("\n\n\n\n\n\n\n")

    for scene_dir in scenes:
      name = scene_dir.name
      scene_out = out_path / name
      scene_out.mkdir(parents=True, exist_ok=True)
      logging.info(f"=== {name} ===")

      # ---- Load images ----
      img0 = imageio.imread(scene_dir / MIDD_LEFT_IMAGE_NAME)
      img1 = imageio.imread(scene_dir / MIDD_RIGHT_IMAGE_NAME)
      if len(img0.shape) == 2:
        img0 = np.tile(img0[..., None], (1, 1, 3))
        img1 = np.tile(img1[..., None], (1, 1, 3))
      img0 = img0[..., :3]
      img1 = img1[..., :3]
      gt_H, gt_W = img0.shape[:2]   # original (GT) resolution

      ndisp = read_ndisp(scene_dir)
      if ndisp is not None and ndisp * args.scale > args.max_disp:
        logging.warning(f"{name}: ndisp={ndisp} (x{args.scale} = {ndisp * args.scale:.0f}) "
                        f"exceeds max_disp={args.max_disp}; far-range errors are likely")

      img0 = cv2.resize(img0, fx=args.scale, fy=args.scale, dsize=None)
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

      # ---- Forward ----
      logging.info("Start forward, 1st time run can be slow due to compilation")
      use_amp = device.type in ('cuda', 'cpu')
      use_amp = False # for ONNX comparison test
      if device.type == 'cuda':
        torch.cuda.synchronize()
      start = time.perf_counter()
      #with torch.amp.autocast(device.type, enabled=use_amp, dtype=AMP_DTYPE):
      with torch.amp.autocast(device.type, enabled=False, dtype=AMP_DTYPE):
        if not args.hiera:
          disp = model.forward(img0, img1, iters=args.valid_iters, test_mode=True,
                               optimize_build_volume='pytorch1')
        else:
          disp = model.run_hierachical(img0, img1, iters=args.valid_iters,
                                       test_mode=True, small_ratio=0.5)
      if device.type == 'cuda':
        torch.cuda.synchronize()   # GPU work is async; wait before stopping the clock
      inference_time = time.perf_counter() - start
      logging.info(f"forward done in {inference_time:.4f} s")
      inference_times.append(inference_time)

      disp = padder.unpad(disp.float())
      disp = disp.data.cpu().numpy().reshape(H, W).clip(0, None)

      # ---- Save prediction at GT resolution, in the same format as the GT PNG ----
      if (H, W) != (gt_H, gt_W):
        # Disparity is in pixels, so rescale the values along with the image size
        disp_full = cv2.resize(disp, (gt_W, gt_H), interpolation=cv2.INTER_LINEAR) * (gt_W / W)
      else:
        disp_full = disp
      save_disparity_png(disp_full, scene_out / PRED_DISP_NAME)
      metrics = evaluate(disp_full, scene_dir)
      if metrics:
        logging.info(f"{name}: RMSE={metrics['rmse']:.3f}px  bad2={metrics['bad2'] * 100:.2f}%")
      metrics_low = evaluate_lowres(disp, scene_dir)   # disp = prediction at inference resolution
      if metrics_low:
        logging.info(f"{name}: low-res RMSE={metrics_low['rmse']:.3f}px")

      # ---- Disparity visualization ----
      disp_vis = vis_disparity(disp, min_val=None, max_val=None, cmap=None,
                               color_map=cv2.COLORMAP_TURBO)
      disp_vis = np.concatenate([img0_ori, img1_ori, disp_vis], axis=1)
      imageio.imwrite(scene_out / 'disp_vis.png', disp_vis)
      if visualize:
        s = 1280 / disp_vis.shape[1]
        resized_vis = cv2.resize(disp_vis, (int(disp_vis.shape[1] * s), int(disp_vis.shape[0] * s)))
        cv2.imshow('disp', resized_vis[:, :, ::-1])
        cv2.waitKey(0)

      # ---- Point cloud (optional; uses the single intrinsic_file, not per-scene calib) ----
      depth = None
      pcd = None
      if args.get_pc:
        disp_pc = disp.copy()
        if args.remove_invisible:
          yy, xx = np.meshgrid(np.arange(disp_pc.shape[0]), np.arange(disp_pc.shape[1]), indexing='ij')
          disp_pc[(xx - disp_pc) < 0] = np.inf

        with open(args.intrinsic_file, 'r') as f:
          lines = f.readlines()
          K = np.array(list(map(float, lines[0].rstrip().split()))).astype(np.float32).reshape(3, 3)
          baseline = float(lines[1])
        K[:2] *= args.scale
        depth = K[0, 0] * baseline / disp_pc
        np.save(scene_out / 'depth_meter.npy', depth)
        xyz_map = depth2xyzmap(depth, K)
        pcd = toOpen3dCloud(xyz_map.reshape(-1, 3), img0_ori.reshape(-1, 3))
        points = np.asarray(pcd.points)
        keep_mask = (points[:, 2] > 0) & (points[:, 2] <= args.zfar)
        keep_ids = np.arange(len(points))[keep_mask]
        pcd = pcd.select_by_index(keep_ids)
        o3d.io.write_point_cloud(str(scene_out / 'cloud.ply'), pcd)
        logging.info(f"PCL saved to {scene_out}")

        if args.denoise_cloud:
          logging.info("[Optional step] denoise point cloud...")
          pcd = pcd.voxel_down_sample(voxel_size=0.001)
          cl, ind = pcd.remove_radius_outlier(nb_points=args.denoise_nb_points,
                                              radius=args.denoise_radius)
          inlier_cloud = pcd.select_by_index(ind)
          o3d.io.write_point_cloud(str(scene_out / 'cloud_denoise.ply'), inlier_cloud)
          pcd = inlier_cloud

        if visualize:
          logging.info("Visualizing point cloud. Press ESC to exit.")
          viewer = o3d.visualization.Visualizer()
          viewer.create_window()
          viewer.add_geometry(pcd)
          viewer.get_render_option().point_size = 1.0
          viewer.get_render_option().background_color = np.array([0.5, 0.5, 0.5])
          ctr = viewer.get_view_control()
          ctr.set_front([0, 0, -1])
          idx = np.asarray(pcd.points)[:, 2].argmin()
          ctr.set_lookat(np.asarray(pcd.points)[idx])
          ctr.set_up([0, -1, 0])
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

  # ---- Summary ----
  with open(out_path / 'metrics.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['scene', 'rmse_px', 'bad2', 'n_valid', 'rmse_lowres_px', 'time_s'])
    for name, r in results.items():
      m = r['metrics'] or {}
      ml = r['metrics_low'] or {}
      writer.writerow([name, m.get('rmse', ''), m.get('bad2', ''), m.get('n_valid', ''),
                       ml.get('rmse', ''), f"{r['time']:.4f}"])

  rmses = [r['metrics']['rmse'] for r in results.values() if r['metrics']]
  if rmses:
    print(f"Mean RMSE (full-res) over {len(rmses)} scenes: {np.mean(rmses):.3f} px")
  rmses_low = [r['metrics_low']['rmse'] for r in results.values() if r['metrics_low']]
  if rmses_low:
    print(f"Mean RMSE (inference-res) over {len(rmses_low)} scenes: {np.mean(rmses_low):.3f} px")
  if inference_times:
    print(f"Mean inference time: {np.mean(inference_times):.4f} s")
    if len(inference_times) > 1:
      print(f"Mean excluding first (warm-up) run: {np.mean(inference_times[1:]):.4f} s")
  print(f"Per-scene results: {out_path / 'metrics.csv'}")

  return results


def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument('--model_dir', default=f'{code_dir}/../weights/23-36-37/model_best_bp2_serialize.pth', type=str)
  parser.add_argument('--data_dir', default=f'{code_dir}/dataset', type=str, help='top level Middlebury dataset directory')
  parser.add_argument('--intrinsic_file', default=f'{code_dir}/../demo_data/K.txt', type=str, help='camera intrinsic matrix and baseline file (only used with --get_pc)')
  parser.add_argument('--out_dir', default='/home/bowen/debug/stereo_output', type=str)
  parser.add_argument('--remove_invisible', default=1, type=int)
  parser.add_argument('--denoise_cloud', default=0, type=int)
  parser.add_argument('--denoise_nb_points', type=int, default=30, help='number of points to consider for radius outlier removal')
  parser.add_argument('--denoise_radius', type=float, default=0.03, help='radius to use for outlier removal')
  parser.add_argument('--scale', default=1, type=float)
  parser.add_argument('--hiera', default=0, type=int)
  parser.add_argument('--get_pc', type=int, default=0, help='save point cloud output (needs per-scene calibration to be meaningful for Middlebury)')
  parser.add_argument('--valid_iters', type=int, default=8, help='number of flow-field updates during forward pass')
  parser.add_argument('--max_disp', type=int, default=576, help='maximum disparity')
  parser.add_argument('--zfar', type=float, default=100, help="max depth to include in point cloud")
  parser.add_argument('--device', type=str, default=None, help="e.g. 'cuda', 'cuda:1', 'cpu'. Default: cuda if available, else cpu")
  parser.add_argument('--visualize', type=int, default=0, help='show the OpenCV and Open3D windows for every scene')
  return parser.parse_args()


if __name__ == "__main__":
  run_stereo(**vars(parse_args()))
