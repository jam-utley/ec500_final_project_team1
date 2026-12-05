"""
Large-array version of op_timing.py.
 
Goal: amortise Python/numpy call overhead so the measured time reflects the
cost of the arithmetic itself, reported per element / per FLOP / per output.
 
Groups
  1. Element-wise float64 add, mul, div on arrays filled with a and b
       - "cache" size : arrays fit in L1/L2, call repeated REPS times per sample
                        -> close to compute throughput of the SIMD kernel
       - "dram"  size : arrays far larger than cache
                        -> limited by memory bandwidth, not the FPU
  2. Matrix multiplications on MM_N x MM_N matrices made by tiling the 5x5 A, B
  3. 2D convolution of CONV_N x CONV_N tiled A, B with the 3x3 kernel C
 
Outputs
  op_timing_large_results.csv : time (ns) of every iteration for every
                                operation, final row = averages
  op_timing_large_summary.csv : mean/median time and derived per-unit costs
  terminal                    : the summary table
 
Requires: numpy, scipy (threadpoolctl optional, for reporting BLAS threads)
"""
 
import os
 
# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
N_ITER = 1000          # timed iterations per operation
WARMUP = 5             # untimed iterations first (library init, page faults, cache fill)
 
N_CACHE = 4096         # elements per array for in-cache element-wise ops (3 arrays = 96 KiB)
REPS_CACHE = 200       # calls per timed sample for the in-cache ops
N_DRAM = 2**24         # elements per array for out-of-cache ops (128 MiB each, 384 MiB total)
 
MM_TILE = 100          # matrices are np.tile(A, (MM_TILE, MM_TILE)) -> 500 x 500
CONV_TILE = 200        # conv inputs are np.tile(A, (CONV_TILE, CONV_TILE)) -> 1000 x 1000
CONV_MODE = "full"
 
BLAS_THREADS = None    # e.g. 1 for single-core cost; None = library default (all cores)
CPU_GHZ = None         # set to your core clock (e.g. 2.4 for a Pi 5) to also get cycles/unit
 
CSV_PATH = "op_timing_large_results.csv"
SUMMARY_PATH = "op_timing_large_summary.csv"
 
# Thread count has to be fixed before numpy loads the BLAS library.
if BLAS_THREADS is not None:
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = str(BLAS_THREADS)
 
import csv      # noqa: E402
import time     # noqa: E402
 
import numpy as np                    # noqa: E402
from scipy.signal import convolve2d   # noqa: E402
 
# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
a = np.float64(17.649873164579664)
b = np.float64(99.155649887571545)
 
A = np.array([[a, b, b, a, a],
              [b, b, b, a, b],
              [b, a, b, a, a],
              [a, b, a, a, a],
              [a, a, a, a, a]], dtype=np.float64)
 
B = np.array([[b, a, b, b, a],
              [a, b, b, b, a],
              [b, a, a, a, b],
              [b, b, b, b, b],
              [b, a, a, b, b]], dtype=np.float64)
 
C = np.array([[1, 0, 1],
              [0, 1, 0],
              [1, 0, 1]], dtype=np.float64)
 
# Element-wise operands. Output arrays are preallocated so allocation isn't timed.
xa_c, xb_c, out_c = np.full(N_CACHE, a), np.full(N_CACHE, b), np.empty(N_CACHE)
xa_d, xb_d, out_d = np.full(N_DRAM, a), np.full(N_DRAM, b), np.empty(N_DRAM)
 
# Large matrices built from the original 5x5 patterns (C-contiguous copies).
AL = np.ascontiguousarray(np.tile(A, (MM_TILE, MM_TILE)))
BL = np.ascontiguousarray(np.tile(B, (MM_TILE, MM_TILE)))
MM_N = AL.shape[0]
out_mm = np.empty((MM_N, MM_N))
 
AC = np.ascontiguousarray(np.tile(A, (CONV_TILE, CONV_TILE)))
BC = np.ascontiguousarray(np.tile(B, (CONV_TILE, CONV_TILE)))
CONV_N = AC.shape[0]
conv_out_elems = convolve2d(AC, C, mode=CONV_MODE).size
 
 
# ----------------------------------------------------------------------------
# Operations: name -> (callable, calls per sample, work units per call, unit, flops per unit)
# The callable performs `calls per sample` calls; the recorded time is divided by
# that so every CSV value is the time of ONE call.
# ----------------------------------------------------------------------------
def repeat(fn, n):
    def run():
        for _ in range(n):
            fn()
    return run
 
 
mm_flops = 2 * MM_N**3   # nominal multiply-add count for an N x N x N product
 
operations = {
    # in-cache element-wise
    "add_cache": (repeat(lambda: np.add(xa_c, xb_c, out=out_c), REPS_CACHE), REPS_CACHE, N_CACHE, "element", 1),
    "mul_cache": (repeat(lambda: np.multiply(xa_c, xb_c, out=out_c), REPS_CACHE), REPS_CACHE, N_CACHE, "element", 1),
    "div_cache": (repeat(lambda: np.divide(xa_c, xb_c, out=out_c), REPS_CACHE), REPS_CACHE, N_CACHE, "element", 1),
    # out-of-cache element-wise
    "add_dram":  (lambda: np.add(xa_d, xb_d, out=out_d), 1, N_DRAM, "element", 1),
    "mul_dram":  (lambda: np.multiply(xa_d, xb_d, out=out_d), 1, N_DRAM, "element", 1),
    "div_dram":  (lambda: np.divide(xa_d, xb_d, out=out_d), 1, N_DRAM, "element", 1),
    # matrix multiplication (transpose inside the call; numpy passes it to BLAS as a flag, no copy)
    "matmul_A_B":  (lambda: np.matmul(AL, BL, out=out_mm), 1, mm_flops, "FLOP", 1),
    "matmul_AT_B": (lambda: np.matmul(AL.T, BL, out=out_mm), 1, mm_flops, "FLOP", 1),
    "matmul_AT_A": (lambda: np.matmul(AL.T, AL, out=out_mm), 1, mm_flops, "FLOP", 1),
    "matmul_BT_B": (lambda: np.matmul(BL.T, BL, out=out_mm), 1, mm_flops, "FLOP", 1),
    "matmul_BT_A": (lambda: np.matmul(BL.T, AL, out=out_mm), 1, mm_flops, "FLOP", 1),
    "matmul_B_A":  (lambda: np.matmul(BL, AL, out=out_mm), 1, mm_flops, "FLOP", 1),
    # 2D convolution (direct method; 9 multiply-adds per output pixel nominal)
    "conv_A_C": (lambda: convolve2d(AC, C, mode=CONV_MODE), 1, conv_out_elems, "output px", 2 * C.size),
    "conv_B_C": (lambda: convolve2d(BC, C, mode=CONV_MODE), 1, conv_out_elems, "output px", 2 * C.size),
}
names = list(operations.keys())
 
# ----------------------------------------------------------------------------
# Timing loop (each operation run back-to-back for all iterations)
# ----------------------------------------------------------------------------
timer = time.perf_counter_ns
times = {n: np.empty(N_ITER, dtype=np.float64) for n in names}
 
print(f"Matmul size {MM_N}x{MM_N}, conv input {CONV_N}x{CONV_N} ({CONV_MODE}), "
      f"cache arrays {N_CACHE}, DRAM arrays {N_DRAM}")
try:
    from threadpoolctl import threadpool_info
    blas = [p for p in threadpool_info() if p.get("user_api") == "blas"]
    if blas:
        print(f"BLAS: {blas[0].get('internal_api')} {blas[0].get('version')}, "
              f"threads = {blas[0].get('num_threads')}")
except ImportError:
    pass
 
for name in names:
    fn, calls, _, _, _ = operations[name]
    print(f"  timing {name} ...", flush=True)
    for _ in range(WARMUP):
        fn()
    for i in range(N_ITER):
        t0 = timer()
        fn()
        t1 = timer()
        times[name][i] = (t1 - t0) / calls
 
# ----------------------------------------------------------------------------
# Averages, each in its own variable (ns per call)
# ----------------------------------------------------------------------------
avg_add_cache = times["add_cache"].mean()
avg_mul_cache = times["mul_cache"].mean()
avg_div_cache = times["div_cache"].mean()
avg_add_dram  = times["add_dram"].mean()
avg_mul_dram  = times["mul_dram"].mean()
avg_div_dram  = times["div_dram"].mean()
avg_mm_AB     = times["matmul_A_B"].mean()
avg_mm_ATB    = times["matmul_AT_B"].mean()
avg_mm_ATA    = times["matmul_AT_A"].mean()
avg_mm_BTB    = times["matmul_BT_B"].mean()
avg_mm_BTA    = times["matmul_BT_A"].mean()
avg_mm_BA     = times["matmul_B_A"].mean()
avg_conv_AC   = times["conv_A_C"].mean()
avg_conv_BC   = times["conv_B_C"].mean()
 
averages = [avg_add_cache, avg_mul_cache, avg_div_cache,
            avg_add_dram, avg_mul_dram, avg_div_dram,
            avg_mm_AB, avg_mm_ATB, avg_mm_ATA, avg_mm_BTB, avg_mm_BTA, avg_mm_BA,
            avg_conv_AC, avg_conv_BC]
 
# ----------------------------------------------------------------------------
# Per-iteration CSV, final row = averages
# ----------------------------------------------------------------------------
with open(CSV_PATH, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["iteration"] + [f"{n}_ns" for n in names])
    for i in range(N_ITER):
        w.writerow([i + 1] + [f"{times[n][i]:.1f}" for n in names])
    w.writerow(["average"] + [f"{v:.1f}" for v in averages])
 
# ----------------------------------------------------------------------------
# Summary: per-unit cost and throughput
# ----------------------------------------------------------------------------
rows = []
for n, avg in zip(names, averages):
    _, _, units, unit, flops_per_unit = operations[n]
    med = float(np.median(times[n]))
    ns_per_unit = avg / units
    gflops = units * flops_per_unit / avg          # FLOP per ns == GFLOP/s
    cycles = ns_per_unit * CPU_GHZ if CPU_GHZ else None
    rows.append((n, avg, med, unit, ns_per_unit, cycles, gflops))
 
with open(SUMMARY_PATH, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["operation", "mean_ns_per_call", "median_ns_per_call", "unit",
                "ns_per_unit", "cycles_per_unit", "GFLOP_per_s"])
    for n, avg, med, unit, npu, cyc, gf in rows:
        w.writerow([n, f"{avg:.1f}", f"{med:.1f}", unit, f"{npu:.6g}",
                    "" if cyc is None else f"{cyc:.4g}", f"{gf:.3f}"])
 
print(f"\nResults over {N_ITER} iterations (warm-up {WARMUP})")
hdr = f"{'operation':<13}{'mean/call':>14}{'median/call':>14}  {'cost per unit':>22}{'GFLOP/s':>10}"
if CPU_GHZ:
    hdr += f"{'cycles/unit':>13}"
print(hdr)
print("-" * len(hdr))
for n, avg, med, unit, npu, cyc, gf in rows:
    line = (f"{n:<13}{avg / 1e3:>11.2f} us{med / 1e3:>11.2f} us"
            f"  {npu:>11.4g} ns/{unit:<9}{gf:>10.2f}")
    if CPU_GHZ:
        line += f"{cyc:>13.3g}"
    print(line)
print(f"\nPer-iteration times: {CSV_PATH}\nSummary:             {SUMMARY_PATH}")
 