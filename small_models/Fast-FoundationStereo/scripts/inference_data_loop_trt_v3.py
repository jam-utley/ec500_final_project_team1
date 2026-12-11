# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""
Fast FoundationStereo data loop for the single ONNX model / TRT engine produced
by make_single_onnx.py.

Developed based on run_demo_single_trt.py. Functionalized version of that CLI code

Claude AI was used for various system processing syntax
"""

import os, sys, argparse

if hasattr(os, 'sched_getaffinity'):   # Linux only
  _LAUNCH_CORES = sorted(os.sched_getaffinity(0))
else:
  _LAUNCH_CORES = list(range(os.cpu_count() or 1))

_THREAD_ENV_VARS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                    'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')


def _resolve_num_cores(n) -> int:
  """n <= 0 -> all launch cores; n above that is clamped with a warning."""
  n = int(n)
  avail = len(_LAUNCH_CORES)
  if n <= 0:
    return avail
  if n > avail:
    print(f'[num_cores] requested {n} cores but only {avail} are available to this '
          f'process; using {avail}', file=sys.stderr)
    return avail
  return n


def _apply_affinity_and_env(n: int) -> None:
  for v in _THREAD_ENV_VARS:
    os.environ[v] = str(n)
  if hasattr(os, 'sched_setaffinity'):
    os.sched_setaffinity(0, set(_LAUNCH_CORES[:n]))


def _cli_num_cores():
  if __name__ != '__main__':
    return None
  pre = argparse.ArgumentParser(add_help=False)
  pre.add_argument('--num_cores', type=int, default=None)
  return pre.parse_known_args()[0].num_cores


_requested = _cli_num_cores()
if _requested is None:
  _requested = os.environ.get('FFS_NUM_CORES', 1)
NUM_CORES = _resolve_num_cores(_requested)
_apply_affinity_and_env(NUM_CORES)

code_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(f'{code_dir}/../')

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

import onnxruntime as ort
ort.preload_dlls()


def set_num_cores(n) -> int:
  """ Required for testing varying number of corners but originally was due to 
  SCC repeated thread closings due to overuse of CPUs. Claude assisted in development
  """
  global NUM_CORES
  NUM_CORES = _resolve_num_cores(n)
  _apply_affinity_and_env(NUM_CORES)
  torch.set_num_threads(NUM_CORES)
  cv2.setNumThreads(NUM_CORES)
  try:
    from threadpoolctl import threadpool_limits
    threadpool_limits(NUM_CORES)   # applied on construction, stays in effect
  except ImportError:
    pass
  return NUM_CORES


set_num_cores(NUM_CORES)
try:
  torch.set_num_interop_threads(1)
except RuntimeError:
  pass  # already initialised

from Utils import (
    set_logging_format, set_seed, vis_disparity,
    depth2xyzmap, toOpen3dCloud, o3d,
)

MIDD_LEFT_IMAGE_NAME = 'im0.png'
MIDD_RIGHT_IMAGE_NAME = 'im1.png'
GT_DISP_NAME = 'disp0.png'
GT_VALID_NAME = 'disp0_valid.png'
PRED_DISP_NAME = 'pred_disp0.png'
DISP_SCALE = 64.0                   # matches value from dataset_maker_v4

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def resolve_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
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


def downsample_gt(gt: np.ndarray, valid: np.ndarray, out_hw: tuple,
                  method: str = 'nearest') -> tuple:
  """Downsample a left-view GT disparity map and its valid mask to out_hw = (H, W).

  Disparity is a horizontal pixel offset, so its values are rescaled by the width
  ratio only (out_W / gt_W), even when the image is stretched non-uniformly.

  method:
    'nearest' - pick one GT sample per output pixel. Never blends across depth
                edges or invalid pixels; the usual choice for disparity GT.
    'area'    - average the valid GT samples in each output pixel's footprint and
                keep only output pixels whose footprint is fully valid. Less
                aliasing, but averages across depth discontinuities.
  """
  H, W = out_hw
  gt_H, gt_W = gt.shape
  if H > gt_H or W > gt_W:
    raise ValueError(f"cannot downsample GT {gt.shape} to larger size {out_hw}")
  w_ratio = W / gt_W

  if method == 'nearest':
    gt_ds = cv2.resize(gt, (W, H), interpolation=cv2.INTER_NEAREST)
    valid_ds = cv2.resize(valid.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
  elif method == 'area':
    wts = valid.astype(np.float32)
    num = cv2.resize(np.where(valid, gt, 0).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    den = cv2.resize(wts, (W, H), interpolation=cv2.INTER_AREA)
    gt_ds = num / np.maximum(den, 1e-6)
    valid_ds = den > 0.999
  else:
    raise ValueError(f"unknown method {method!r}")

  return gt_ds * w_ratio, valid_ds


def evaluate(pred: np.ndarray, scene_dir: Path, method: str = 'nearest',
             bad_thresh: float = 2.0) -> Optional[dict]:
  """Compare a predicted left-view disparity (pixels) with the left-view GT (disp0).

  The GT is downsampled to the prediction's resolution, so pred can be the raw
  model-resolution output. If pred already has the GT's shape, the GT is used
  as is. Errors and bad_thresh are in pixels at the prediction's resolution.
  """
  gt_path = scene_dir / GT_DISP_NAME
  valid_path = scene_dir / GT_VALID_NAME
  if not (gt_path.exists() and valid_path.exists()):
    logging.warning(f"{scene_dir.name}: GT PNGs not found, skipping metrics")
    return None
  gt = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED).astype(np.float32) / DISP_SCALE
  valid = cv2.imread(str(valid_path), cv2.IMREAD_UNCHANGED) > 0
  if valid.shape != gt.shape:
    raise ValueError(f"{scene_dir.name}: valid {valid.shape} != gt {gt.shape}")

  if pred.shape != gt.shape:
    gt, valid = downsample_gt(gt, valid, pred.shape, method)

  valid &= np.isfinite(pred)
  if not valid.any():
    logging.warning(f"{scene_dir.name}: no valid pixels after downsampling")
    return None
  err = np.abs(pred[valid] - gt[valid])
  return dict(rmse=float(np.sqrt(np.mean(err ** 2))),
              bad2=float((err > bad_thresh).mean()),
              n_valid=int(valid.sum()),
              eval_h=int(pred.shape[0]), eval_w=int(pred.shape[1]))

class SingleEngineTrtRunner:
  """Minimal TensorRT runner for a single engine with named I/O (CUDA only)."""

  def __init__(self, engine_path: str, device: torch.device):
    import tensorrt as trt
    if device.type != 'cuda':
      raise RuntimeError('A TensorRT engine needs a CUDA device; use the .onnx file for CPU.')
    self.trt = trt
    self.device = device
    torch.cuda.set_device(device)
    self.logger = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, 'rb') as f:
      self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(f.read())
    if self.engine is None:
      raise RuntimeError(
          f'Failed to deserialize TRT engine from {engine_path}. '
          f'This usually means the engine was built with a different '
          f'TensorRT version (yours: {trt.__version__}). '
          f'Rebuild with:  trtexec --onnx=<your .onnx> '
          f'--saveEngine={engine_path} --fp16')
    self.context = self.engine.create_execution_context()
    self.out_names = [
        self.engine.get_tensor_name(i)
        for i in range(self.engine.num_io_tensors)
        if self.engine.get_tensor_mode(self.engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT
    ]

  def _trt_to_torch_dtype(self, dt):
    trt = self.trt
    mapping = {
        trt.DataType.FLOAT: torch.float32,
        trt.DataType.HALF: torch.float16,
        trt.DataType.BF16: torch.bfloat16,
        trt.DataType.INT32: torch.int32,
        trt.DataType.INT8: torch.int8,
        trt.DataType.BOOL: torch.bool,
    }
    if dt not in mapping:
      raise RuntimeError(f'Unsupported TRT dtype: {dt}')
    return mapping[dt]

  def __call__(self, inputs: dict) -> dict:
    feed = {}
    for name, tensor in inputs.items():
      expected = self._trt_to_torch_dtype(self.engine.get_tensor_dtype(name))
      # TRT reads raw device pointers, so inputs must live on the GPU
      feed[name] = tensor.to(self.device, dtype=expected).contiguous()
      self.context.set_input_shape(name, tuple(feed[name].shape))

    outputs = {}
    for name in self.out_names:
      shape = tuple(self.context.get_tensor_shape(name))
      dtype = self._trt_to_torch_dtype(self.engine.get_tensor_dtype(name))
      outputs[name] = torch.empty(shape, device=self.device, dtype=dtype)

    for name, tensor in {**feed, **outputs}.items():
      self.context.set_tensor_address(name, int(tensor.data_ptr()))

    stream = torch.cuda.current_stream(self.device)
    assert self.context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return outputs


class OnnxRuntimeRunner:
  """Run inference via ONNX Runtime on the requested device."""

  def __init__(self, onnx_path: str, device: torch.device, num_threads: Optional[int] = None):
    num_threads = NUM_CORES if num_threads is None else num_threads
    providers = []
    if device.type == 'cuda':
      if 'CUDAExecutionProvider' in ort.get_available_providers():
        providers.append(('CUDAExecutionProvider', {'device_id': device.index or 0}))
      else:
        logging.warning('CUDA requested but onnxruntime has no CUDAExecutionProvider; using CPU')
    providers.append('CPUExecutionProvider')
    logging.info(f'ONNX Runtime providers: {providers}')
    so = ort.SessionOptions()
    so.intra_op_num_threads = num_threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.add_session_config_entry('session.intra_op.allow_spinning', '0')  # idle threads don't busy-wait
    self.session = ort.InferenceSession(onnx_path, sess_options=so, providers=providers)
    self.input_names = [inp.name for inp in self.session.get_inputs()]
    self.output_names = [out.name for out in self.session.get_outputs()]

  def __call__(self, inputs: dict) -> dict:
    feed = {}
    for name in self.input_names:
      tensor = inputs[name]
      if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu().float().numpy()
      feed[name] = tensor
    raw_outputs = self.session.run(self.output_names, feed)   # synchronous
    return {name: torch.as_tensor(arr) for name, arr in zip(self.output_names, raw_outputs)}


def normalize_imagenet(img_uint8: np.ndarray) -> np.ndarray:
  """Apply ImageNet normalization: (img/255 - mean) / std."""
  return ((img_uint8.astype(np.float32) / 255.0) - IMAGENET_MEAN) / IMAGENET_STD


def find_model(model_dir: str) -> str:
  """Return model_dir if it is a model file, else find an .engine/.onnx inside it (prefer .engine)."""
  if os.path.isfile(model_dir):
    return model_dir
  for ext in ('.engine', '.onnx'):
    for f in sorted(os.listdir(model_dir)):
      if f.endswith(ext):
        return os.path.join(model_dir, f)
  raise FileNotFoundError(
      f'No .engine or .onnx file found in {model_dir}. Run make_single_onnx.py first.')


def resolve_config(model_path: str, config_file: str) -> str:
  """Find the YAML config matching the model file."""
  model_dir = os.path.dirname(model_path)
  base = os.path.splitext(os.path.basename(model_path))[0]
  for p in (os.path.join(model_dir, f'{base}.yaml'),
            os.path.join(model_dir, config_file),
            os.path.join(model_dir, 'onnx.yaml')):
    if os.path.exists(p):
      return p
  raise FileNotFoundError(f'No .yaml config found for {model_path}. Run make_single_onnx.py first.')


def load_runner(model_path: str, device: torch.device, num_threads: Optional[int] = None):
  if model_path.endswith('.onnx'):
    return OnnxRuntimeRunner(model_path, device, num_threads)
  return SingleEngineTrtRunner(model_path, device)

def run_stereo(
    model_dir: str = f'{code_dir}/output_single_onnx',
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
    config_file: str = f'{code_dir}/output/config.yml',
    num_cores: Optional[int] = None,
) -> dict:
  """Run ONNX / TensorRT stereo inference on every Middlebury scene folder in data_dir.
  """
  set_logging_format()
  set_seed(seed)
  torch.autograd.set_grad_enabled(False)

  if num_cores is not None and _resolve_num_cores(num_cores) != NUM_CORES:
    set_num_cores(num_cores)
  if hasattr(os, 'sched_getaffinity'):
    logging.info(f"Using {NUM_CORES} CPU core(s): {sorted(os.sched_getaffinity(0))}")
  else:
    logging.info(f"Using {NUM_CORES} CPU thread(s)")

  device = resolve_device(device)
  logging.info(f"Using device: {device}")

  out_path = Path(out_dir)
  out_path.mkdir(parents=True, exist_ok=True)

  # ---- Model + config ----
  model_path = find_model(model_dir)
  cfg_path = resolve_config(model_path, config_file)
  with open(cfg_path, 'r') as f:
    cfg: dict = yaml.safe_load(f)
  target_h, target_w = cfg['image_size']
  model_max_disp = cfg.get('max_disp', max_disp)
  logging.info(f"Model: {model_path}  config: {cfg_path}  resolution: {target_h} x {target_w}")

  for k, v in (('valid_iters', valid_iters), ('max_disp', max_disp)):
    if k in cfg and cfg[k] != v:
      logging.warning(f"{k}={v} ignored: model was exported with {k}={cfg[k]}")

  runner = load_runner(model_path, device, NUM_CORES)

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

    # ---- Load images ----
    img0 = imageio.imread(scene_dir / MIDD_LEFT_IMAGE_NAME)
    img1 = imageio.imread(scene_dir / MIDD_RIGHT_IMAGE_NAME)
    if img0.ndim == 2:
      img0 = np.tile(img0[..., None], (1, 1, 3))
      img1 = np.tile(img1[..., None], (1, 1, 3))
    img0 = img0[..., :3]
    img1 = img1[..., :3]
    gt_H, gt_W = img0.shape[:2]   # original (GT) resolution

    # ---- Stretch to the model resolution ----
    fx = target_w / gt_W
    fy = target_h / gt_H
    ndisp = read_ndisp(scene_dir)
    if ndisp is not None and ndisp * fx > model_max_disp:
      logging.warning(f"{name}: ndisp={ndisp} (x{fx:.3f} = {ndisp * fx:.0f}) "
                      f"exceeds max_disp={model_max_disp}; far-range errors are likely")
    if (gt_H, gt_W) != (target_h, target_w):
      logging.info(f"Resizing {gt_H}x{gt_W} -> {target_h}x{target_w} (fx={fx:.4f}, fy={fy:.4f})")
      img0 = cv2.resize(img0, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
      img1 = cv2.resize(img1, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    H, W = img0.shape[:2]
    img0_ori = img0.copy()
    img1_ori = img1.copy()
    imageio.imwrite(scene_out / 'left.png', img0)
    imageio.imwrite(scene_out / 'right.png', img1)

    # ---- Preprocess: ImageNet normalize -> NCHW float tensor ----
    t_left = torch.as_tensor(normalize_imagenet(img0))[None].permute(0, 3, 1, 2).contiguous()
    t_right = torch.as_tensor(normalize_imagenet(img1))[None].permute(0, 3, 1, 2).contiguous()

    # ---- Forward ----
    logging.info("Start forward, 1st run can be slow due to TRT/ORT warm-up")
    start = time.perf_counter()
    outputs = runner({'left_image': t_left, 'right_image': t_right})
    inference_time = time.perf_counter() - start   # both backends return after the GPU finishes
    logging.info(f"forward done in {inference_time:.4f} s")
    inference_times.append(inference_time)

    # Disparity in pixels of the model-resolution image
    disp = outputs['disparity'].float().cpu().numpy().reshape(H, W).clip(0, None)

    # ---- Save prediction at GT resolution, in the same format as the GT PNG ----
    if (H, W) != (gt_H, gt_W):
      # Disparity is horizontal, so its values scale with the width ratio
      disp_full = cv2.resize(disp, (gt_W, gt_H), interpolation=cv2.INTER_LINEAR) * (gt_W / W)
    else:
      disp_full = disp
    save_disparity_png(disp_full, scene_out / PRED_DISP_NAME)
    # Evaluate at the model resolution against downsampled left-view GT
    metrics = evaluate(disp, scene_dir)
    if metrics:
      logging.info(f"{name}: RMSE={metrics['rmse']:.3f}px  bad2={metrics['bad2'] * 100:.2f}%")

    # ---- Disparity visualization ----
    disp_vis = vis_disparity(disp, color_map=cv2.COLORMAP_TURBO)
    disp_vis = np.concatenate([img0_ori, img1_ori, disp_vis], axis=1)
    imageio.imwrite(scene_out / 'disp_vis.png', disp_vis)
    if visualize:
      s = 1280 / disp_vis.shape[1]
      resized_vis = cv2.resize(disp_vis, (int(disp_vis.shape[1] * s), int(disp_vis.shape[0] * s)))
      cv2.imshow('disp', resized_vis[:, :, ::-1])
      cv2.waitKey(0)

    # ---- Point cloud (not used for inference) ----
    if get_pc:
      disp_pc = disp.copy()
      if remove_invisible:
        _, xx = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
        disp_pc[(xx - disp_pc) < 0] = np.inf

      with open(intrinsic_file, 'r') as f:
        lines = f.readlines()
        K = np.array(list(map(float, lines[0].rstrip().split()))).astype(np.float32).reshape(3, 3)
        baseline = float(lines[1])
      # disp_pc is at the model resolution, so K is scaled to that resolution too
      K[:2] *= np.array([fx, fy], dtype=np.float32)[:, None]
      depth = K[0, 0] * baseline / disp_pc
      np.save(scene_out / 'depth_meter.npy', depth)
      xyz_map = depth2xyzmap(depth, K)
      pcd = toOpen3dCloud(xyz_map.reshape(-1, 3), img0_ori.reshape(-1, 3))
      points = np.asarray(pcd.points)
      keep_mask = (points[:, 2] > 0) & (points[:, 2] <= zfar)
      pcd = pcd.select_by_index(np.where(keep_mask)[0])
      o3d.io.write_point_cloud(str(scene_out / 'cloud.ply'), pcd)
      logging.info(f"PCL saved to {scene_out}")

      if denoise_cloud:
        logging.info("[Optional step] denoise point cloud...")
        pcd = pcd.voxel_down_sample(voxel_size=0.001)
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
        ctr = viewer.get_view_control()
        ctr.set_front([0, 0, -1])
        idx = np.asarray(pcd.points)[:, 2].argmin()
        ctr.set_lookat(np.asarray(pcd.points)[idx])
        ctr.set_up([0, -1, 0])
        viewer.run()
        viewer.destroy_window()

    results[name] = dict(disp=disp_full, time=inference_time, metrics=metrics)

    del t_left, t_right, outputs
    if device.type == 'cuda':
      torch.cuda.empty_cache()

  if visualize:
    cv2.destroyAllWindows()

  # ---- Summary ----
  with open(out_path / 'metrics.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['scene', 'rmse_px', 'bad2', 'n_valid', 'time_s'])
    for name, r in results.items():
      m = r['metrics'] or {}
      writer.writerow([name, m.get('rmse', ''), m.get('bad2', ''), m.get('n_valid', ''),
                       f"{r['time']:.4f}"])

  rmses = [r['metrics']['rmse'] for r in results.values() if r['metrics']]
  if rmses:
    print(f"Mean RMSE over {len(rmses)} scenes: {np.mean(rmses):.3f} px")
  if inference_times:
    print(f"Mean inference time: {np.mean(inference_times):.4f} s")
    if len(inference_times) > 1:
      print(f"Mean excluding first (warm-up) run: {np.mean(inference_times[1:]):.4f} s")
  print(f"Per-scene results: {out_path / 'metrics.csv'}")

  return results