import traceback
from inference_v2 import run_stereo
import os
from Utils import set_logging_format
import time

DATASET_PATH = '/projectnb/ec500wc/students/bmarc/dataset/'
LEFT_IMAGE = 'im0.png'
RIGHT_IMAGE = 'im1.png'
CALIB_FILE = 'Adirondack-perfect/calib.txt'
DEVICE = 'cpu' # cpu or cuda
#MODEL = '/projectnb/ec500wc/students/bmarc/Models/FoundationStereo/pretrained_models/23-51-11//model_best_bp2.pth'
MODEL = '/projectnb/ec500wc/students/bmarc/Models/FoundationStereo/pretrained_models/11-33-40/model_best_bp2.pth'

import re
from pathlib import Path


def convert_calib(calib_path, out0="K0.txt", out1="K1.txt", baseline_to_meters=True):
    """Convert a Middlebury-style calib.txt into two K.txt-style files (one per camera).
    Claude written

    Output format (matching K.txt):
        line 1: row-major 3x3 intrinsic matrix, space-separated (trailing space)
        line 2: baseline
    """
    params = {}
    for line in Path(calib_path).read_text().splitlines():
        if "=" in line:
            key, val = line.split("=", 1)
            params[key.strip()] = val.strip()

    def parse_matrix(s):
        rows = re.search(r"\[(.*)\]", s).group(1).split(";")
        return [float(x) for row in rows for x in row.split()]

    baseline = float(params["baseline"])
    if baseline_to_meters:
        baseline /= 1000.0  # Middlebury baseline is in mm

    for key, out in (("cam0", out0), ("cam1", out1)):
        K = parse_matrix(params[key])
        line1 = " ".join(str(v) for v in K) + " "
        Path(out).write_text(f"{line1}\n{baseline}")

if __name__ == "__main__":
    try:
        set_logging_format()
        k0_file = DATASET_PATH + "K0.txt"
        k1_file = DATASET_PATH + "K1.txt"
        convert_calib(DATASET_PATH + CALIB_FILE, out0=k0_file,
                    out1=k1_file)
        start = time.perf_counter()
        result = run_stereo(
                #left_file=DATASET_PATH+LEFT_IMAGE, 
                #right_file=DATASET_PATH+RIGHT_IMAGE,
                data_dir = DATASET_PATH,
                intrinsic_file=k0_file,
                ckpt_dir=MODEL,
                out_dir=DATASET_PATH,
                visualize=False,
                scale = 0.25,
                device=DEVICE,
                get_pc = False,
                #save_outputs=False
                )
        end = time.perf_counter()
        print(f"3D mapping took {end - start:.4f} seconds")
    except:
        traceback.print_exc()
