"""
Static INT4 (QDQ) quantization of the Fast-FoundationStereo single ONNX model
with ONNX Runtime, calibrated on Middlebury-style scene folders.

Preprocessing matches inference_data_loop_trt_v2.py exactly: read im0.png / im1.png,
stretch to the model's fixed image_size (from the YAML next to the model), ImageNet
normalise, NCHW float32. Inputs are named left_image / right_image.

The quantized model is written next to the original, together with a copy of the
YAML config under the new name, so inference_data_loop_trt_v2.py can load it directly:

  python quantize_ffs_int4.py --data_dir /path/to/scenes --num_samples 20
  python inference_data_loop_trt_v2.py --model_dir <...>/fast_foundationstereo_int4.onnx \
      --data_dir /path/to/scenes --out_dir out_int4 --device cpu
"""

import argparse
import logging
import shutil
from collections import Counter
from pathlib import Path

import cv2
import imageio
import numpy as np
import onnx
import onnxruntime as ort
import yaml
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                      QuantFormat, QuantType, quantize_static)

MODEL = '/projectnb/ec500wc/students/bmarc/Models/Fast-FoundationStereo/output/23-36-37/fast_foundationstereo.onnx'
DATA_DIR = '/projectnb/ec500wc/students/bmarc/dataset/'

LEFT_NAME, RIGHT_NAME = 'im0.png', 'im1.png'
LEFT_INPUT, RIGHT_INPUT = 'left_image', 'right_image'
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def find_config(model_path: Path, explicit: str = None) -> Path:
  if explicit:
    return Path(explicit)
  for p in (model_path.with_suffix('.yaml'), model_path.parent / 'onnx.yaml',
            model_path.parent / 'config.yml'):
    if p.exists():
      return p
  raise FileNotFoundError(f'No YAML config found next to {model_path}; pass --config')


def pick_scenes(data_dir: Path, n: int):
  scenes = sorted(d for d in data_dir.iterdir() if d.is_dir() and (d / LEFT_NAME).exists())
  if not scenes:
    raise SystemExit(f'No scene folders with {LEFT_NAME} found in {data_dir}')
  if n < len(scenes):  # evenly spaced subset
    scenes = [scenes[i] for i in np.linspace(0, len(scenes) - 1, n).astype(int)]
  return scenes


class SceneCalibrationReader(CalibrationDataReader):
  """Feeds one stereo pair per get_next() call, preprocessed like the inference script."""

  def __init__(self, scenes, h, w):
    self.scenes, self.h, self.w = scenes, h, w
    self._it = None

  def _load(self, path: Path) -> np.ndarray:
    img = imageio.imread(path)
    if img.ndim == 2:
      img = np.tile(img[..., None], (1, 1, 3))
    img = cv2.resize(img[..., :3], (self.w, self.h), interpolation=cv2.INTER_LINEAR)
    x = ((img.astype(np.float32) / 255.0) - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

  def get_next(self):
    if self._it is None:
      self._it = iter(self.scenes)
    scene = next(self._it, None)
    if scene is None:
      return None
    logging.info(f'calibrating on {scene.name}')
    return {LEFT_INPUT: self._load(scene / LEFT_NAME), RIGHT_INPUT: self._load(scene / RIGHT_NAME)}

  def rewind(self):
    self._it = None


def check_inputs(model_path: Path, h: int, w: int):
  m = onnx.load(str(model_path), load_external_data=False)
  init = {i.name for i in m.graph.initializer}
  inputs = {i.name: [d.dim_value for d in i.type.tensor_type.shape.dim]
            for i in m.graph.input if i.name not in init}
  logging.info(f'model inputs: {inputs}')
  for name in (LEFT_INPUT, RIGHT_INPUT):
    if name not in inputs:
      raise SystemExit(f'Input {name!r} not in model; found {list(inputs)}')
    shp = inputs[name]
    if len(shp) == 4 and all(s > 0 for s in shp) and shp[2:] != [h, w]:
      raise SystemExit(f'{name} shape {shp} does not match config image_size {h}x{w}')


def count_ops(path: Path) -> Counter:
  m = onnx.load(str(path), load_external_data=False)
  return Counter(n.op_type for n in m.graph.node)


def fusion_report(model_path: Path):
  """Load the model on CPU with full graph optimisation and report which convs became QLinearConv."""
  tmp = model_path.with_name(model_path.stem + '_ortopt.onnx')
  so = ort.SessionOptions()
  so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
  so.optimized_model_filepath = str(tmp)
  ort.InferenceSession(str(model_path), so, providers=['CPUExecutionProvider'])
  ops = count_ops(tmp)
  tmp.unlink(missing_ok=True)
  for op in ('QLinearConv', 'Conv', 'ConvTranspose', 'QuantizeLinear', 'DequantizeLinear'):
    print(f'  {op:18s} {ops.get(op, 0)}')
  print('QLinearConv = convs that will run with INT4 kernels. Remaining Conv/ConvTranspose run in FP32;')
  print('if most convs are not QLinearConv, expect little or no speedup.')


def main():
  ap = argparse.ArgumentParser(description='INT4 static quantization of Fast-FoundationStereo ONNX')
  ap.add_argument('--model', default=MODEL)
  ap.add_argument('--data_dir', default=DATA_DIR, help='Middlebury-style dataset dir (scene folders with im0.png / im1.png)')
  ap.add_argument('--out', default=None, help='default: <model>_int4.onnx next to the model')
  ap.add_argument('--config', default=None, help='YAML with image_size; default: found next to the model')
  ap.add_argument('--num_samples', type=int, default=20, help='scenes used for calibration (10-30 is usually enough)')
  ap.add_argument('--method', choices=['minmax', 'percentile', 'entropy'], default='minmax')
  ap.add_argument('--op_types', nargs='+', default=['Conv'], help='op types to quantize')
  ap.add_argument('--exclude', nargs='*', default=[], help='node names to keep in FP32 (e.g. final disparity head)')
  ap.add_argument('--no_check', action='store_true', help='skip the post-quantization fusion report')
  args = ap.parse_args()
  logging.basicConfig(level=logging.INFO, format='%(message)s')

  src = Path(args.model)
  out = Path(args.out) if args.out else src.with_name(src.stem + '_int4.onnx')
  cfg_path = find_config(src, args.config)
  with open(cfg_path) as f:
    h, w = yaml.safe_load(f)['image_size']
  logging.info(f'config {cfg_path}: model resolution {h} x {w}')
  check_inputs(src, h, w)

  # Optional ORT pre-processing (shape inference / graph cleanup); fall back to the raw model
  prep = src.with_name(src.stem + '_prep.onnx')
  try:
    from onnxruntime.quantization.shape_inference import quant_pre_process
    quant_pre_process(str(src), str(prep), skip_symbolic_shape=True)
    quant_src = prep
  except Exception as e:
    logging.warning(f'pre-processing failed ({e}); quantizing the original model')
    quant_src = src

  scenes = pick_scenes(Path(args.data_dir), args.num_samples)
  logging.info(f'calibrating on {len(scenes)} scenes')
  reader = SceneCalibrationReader(scenes, h, w)

  method = {'minmax': CalibrationMethod.MinMax,
            'percentile': CalibrationMethod.Percentile,
            'entropy': CalibrationMethod.Entropy}[args.method]

  quantize_static(
      str(quant_src), str(out), reader,
      quant_format=QuantFormat.QDQ,
      per_channel=True,
      weight_type=QuantType.QInt4,
      activation_type=QuantType.QUInt8,
      calibrate_method=method,
      op_types_to_quantize=args.op_types,
      nodes_to_exclude=args.exclude,
  )
  prep.unlink(missing_ok=True)

  # Keep the config alongside so inference_data_loop_trt_v2.py finds <model>.yaml
  shutil.copy(cfg_path, out.with_suffix('.yaml'))
  print(f'\nWrote {out}  ({out.stat().st_size / 1e6:.1f} MB, original {src.stat().st_size / 1e6:.1f} MB)')

  if not args.no_check:
    print('\nOps after ORT graph optimisation (CPU):')
    fusion_report(out)


if __name__ == '__main__':
  main()
