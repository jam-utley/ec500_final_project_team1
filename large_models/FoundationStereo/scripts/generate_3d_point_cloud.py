# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import os, sys
import logging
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
  ckpt = torch.load(ckpt_path, map_location=device)
  logging.info(f"ckpt global_step:{ckpt['global_step']}, epoch:{ckpt['epoch']}")
  model.load_state_dict(ckpt['model'])
  model.to(device)
  model.eval()
  return model, cfg


def run_stereo(
    left_file=f'{code_dir}/../assets/left.png',
    right_file=f'{code_dir}/../assets/right.png',
    intrinsic_file=f'{code_dir}/../assets/K.txt',
    ckpt_dir=f'{code_dir}/../pretrained_models/23-51-11/model_best_bp2.pth',
    out_dir=f'{code_dir}/../output/',
    scale=1.0,
    hiera=0,
    z_far=10.0,
    valid_iters=12,
    get_pc=True,
    remove_invisible=True,
    denoise_cloud=True,
    denoise_nb_points=30,
    denoise_radius=0.03,
    visualize=False,
    save_outputs=True,
    device='cpu',
    model=None,
    seed=0,
):
  """Run FoundationStereo on a stereo pair.

  Args:
    left_file, right_file: paths to the left/right images.
    intrinsic_file: text file; line 1 = flattened 3x3 K, line 2 = baseline (m).
    ckpt_dir: path to the pretrained checkpoint (ignored if `model` is given).
    out_dir: where to write vis.png, depth_meter.npy, cloud*.ply.
    scale: downsize factor, must be <= 1.
    hiera: use hierarchical inference (for high-res images, >1K).
    z_far: max depth (m) kept in the point cloud.
    valid_iters: number of flow-field updates in the forward pass.
    get_pc: compute (and optionally save) depth + point cloud.
    remove_invisible: drop points seen in only one of the two images.
    denoise_cloud: apply radius outlier removal to the point cloud.
    denoise_nb_points, denoise_radius: parameters for outlier removal.
    visualize: open an Open3D window to view the cloud (blocking).
    save_outputs: write files to out_dir. Set False to just get return values.
    device: 'cpu' / 'cuda' / torch.device. Ignored if `model` is given.
    model: a preloaded model from load_model(), to avoid reloading per call.
    seed: random seed (None to skip).

  Returns:
    dict with keys:
      'disp'      (H, W) float32 disparity
      'vis'       (H, 2W, 3) uint8 image: left image next to disparity colormap
      'depth'     (H, W) depth in meters (only if get_pc)
      'K'         (3, 3) intrinsics adjusted for `scale` (only if get_pc)
      'pcd'       open3d PointCloud, denoised if requested (only if get_pc)
  """
  assert scale <= 1, "scale must be <=1"
  if seed is not None:
    set_seed(seed)

  if model is None:
    model, _ = load_model(ckpt_dir, device=device)
  device = next(model.parameters()).device

  if save_outputs:
    os.makedirs(out_dir, exist_ok=True)

  # ---- load images ----
  img0 = imageio.imread(left_file)
  img1 = imageio.imread(right_file)
  img0 = cv2.resize(img0, fx=scale, fy=scale, dsize=None)
  img1 = cv2.resize(img1, fx=scale, fy=scale, dsize=None)
  H, W = img0.shape[:2]
  img0_ori = img0.copy()
  logging.info(f"img0: {img0.shape}")

  img0 = torch.as_tensor(img0).to(device).float()[None].permute(0, 3, 1, 2)
  img1 = torch.as_tensor(img1).to(device).float()[None].permute(0, 3, 1, 2)
  padder = InputPadder(img0.shape, divis_by=32, force_square=False)
  img0, img1 = padder.pad(img0, img1)

  # ---- inference ----
  with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
    if not hiera:
      disp = model.forward(img0, img1, iters=valid_iters, test_mode=True)
    else:
      disp = model.run_hierachical(img0, img1, iters=valid_iters, test_mode=True, small_ratio=0.5)
  disp = padder.unpad(disp.float())
  disp = disp.data.cpu().numpy().reshape(H, W)

  vis = vis_disparity(disp)
  vis = np.concatenate([img0_ori, vis], axis=1)
  result = {'disp': disp.copy(), 'vis': vis}
  if save_outputs:
    imageio.imwrite(f'{out_dir}/vis.png', vis)
    logging.info(f"Output saved to {out_dir}")

  if not get_pc:
    return result

  # ---- depth / point cloud ----
  if remove_invisible:
    yy, xx = np.meshgrid(np.arange(disp.shape[0]), np.arange(disp.shape[1]), indexing='ij')
    us_right = xx - disp
    disp[us_right < 0] = np.inf

  with open(intrinsic_file, 'r') as f:
    lines = f.readlines()
    K = np.array(list(map(float, lines[0].rstrip().split()))).astype(np.float32).reshape(3, 3)
    baseline = float(lines[1])
  K[:2] *= scale
  depth = K[0, 0] * baseline / disp
  if save_outputs:
    np.save(f'{out_dir}/depth_meter.npy', depth)

  xyz_map = depth2xyzmap(depth, K)
  pcd = toOpen3dCloud(xyz_map.reshape(-1, 3), img0_ori.reshape(-1, 3))
  pts = np.asarray(pcd.points)
  keep_mask = (pts[:, 2] > 0) & (pts[:, 2] <= z_far)
  keep_ids = np.arange(len(pts))[keep_mask]
  pcd = pcd.select_by_index(keep_ids)
  if save_outputs:
    o3d.io.write_point_cloud(f'{out_dir}/cloud.ply', pcd)
    logging.info(f"PCL saved to {out_dir}")

  if denoise_cloud:
    logging.info("[Optional step] denoise point cloud...")
    _, ind = pcd.remove_radius_outlier(nb_points=denoise_nb_points, radius=denoise_radius)
    pcd = pcd.select_by_index(ind)
    if save_outputs:
      o3d.io.write_point_cloud(f'{out_dir}/cloud_denoise.ply', pcd)

  if visualize:
    logging.info("Visualizing point cloud. Press ESC to exit.")
    viewer = o3d.visualization.Visualizer()
    viewer.create_window()
    viewer.add_geometry(pcd)
    viewer.get_render_option().point_size = 1.0
    viewer.get_render_option().background_color = np.array([0.5, 0.5, 0.5])
    viewer.run()
    viewer.destroy_window()

  result.update({'depth': depth, 'K': K, 'pcd': pcd})
  return result


if __name__ == "__main__":
  # Minimal usage example
  set_logging_format()
  out = run_stereo(visualize=True)
  print({k: getattr(v, 'shape', type(v)) for k, v in out.items()})
