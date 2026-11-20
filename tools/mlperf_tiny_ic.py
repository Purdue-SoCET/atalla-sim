#!/usr/bin/env python3
"""MLPerf Tiny image classification (ResNet-8 on CIFAR-10) on the MEISSA
datapath, against the official reference models and the benchmark's 85%
top-1 target.

Three kinds of rows come out, all on the same images:

  TFLite references   the official FP32 model and the official INT8 model as
                      TFLite itself runs them (what MLPerf Tiny submitters
                      report), with both the optimized and the reference
                      kernels
  Atalla INT8         the official INT8 model's weights and activations, every
                      matrix multiply done the way the array does it -- exact
                      INT8 products, exact integer column sums over 32 terms --
                      then one of the array's output paths:
                        int32       32-bit lanes, exact (expected to match
                                    TFLite bit for bit)
                        fp16/*      int -> FP32 -> FP16 reducer (2^-4 offset),
                                    16-bit lanes; K tiles added in FP16 or FP32
                        bf16/*      same through the BF16 reducer
                      Everything that is not a GEMM (requantize, residual add,
                      pool) is done exactly as TFLite does it, or in FP32 on
                      the vector core for the float-output paths.
  Atalla float        the official FP32 model with weights and activations in
                      the array's own formats (BF16, FP16, E5M2): exact
                      products, FP32 tree, the format's reducer, K tiles added
                      in the format or in FP32

Accuracy is reported on the 200 official performance samples (the number a
submission is judged on) and on the whole 10 000-image test set. The INT8 rows
are also compared with the TFLite reference kernels image by image: fraction
of identical predictions and of bit-identical logits.

The cycle model runs the first few performance samples end to end for the
cycle count per inference (the array alone: weight loads, streaming, drain;
no DMA or vector core) and to confirm it agrees with the vectorized model
bit for bit on every tile.

Needs tensorflow (reading the .tflite files, the TFLite reference runs), the
MLPerf Tiny repository and the CIFAR-10 python batches:

    git clone --depth 1 https://github.com/mlcommons/tiny.git third_party/mlperf-tiny
    curl -L https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz | tar xz -C data

    tools/mlperf_tiny_ic.py                       # everything, ~15 min
    tools/mlperf_tiny_ic.py --n-images 1000 --cycle-images 2   # quick look

Writes logs/mlperf_tiny/resnet8_cifar10.csv (the table), .json (table and
run details) and _preds.npz (every row's predictions, for later analysis).
"""
import argparse
import csv
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

# One BLAS thread per process: the GEMMs here are tall and thin, and the
# image batches run in parallel processes instead (--jobs).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
TOOLS_DIR = REPO_ROOT / "tools"
for d in (SRC_DIR, TOOLS_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import int8_accuracy_sweep as sweep                      # noqa: E402  rnd, float_pass
import tflite_int8 as tfl                                # noqa: E402
from systolic_array.systolic_array_meissa import SystolicArrayMEISSA  # noqa: E402

T = 32                      # array size: one pass is a 32-term sum
TARGET_TOP1 = 85.0          # MLPerf Tiny closed division, image classification
IC_DIR = "benchmark/training/image_classification"
MODELS = {"fp32": IC_DIR + "/trained_models/pretrainedResnet.tflite",
          "int8": IC_DIR + "/trained_models/pretrainedResnet_quant.tflite"}

# name: (array dtype, reducer / int_output, exponent offset, K-tile accumulation)
INT_PATHS = {
    "int32":     (None,   0, "exact"),
    "fp16/fp16": ("fp16", -4, "fp16"),
    "fp16/fp32": ("fp16", -4, "fp32"),
    "bf16/bf16": ("bf16", 0, "bf16"),
    "bf16/fp32": ("bf16", 0, "fp32"),
}
FLOAT_PATHS = {              # name: (format, K-tile accumulation)
    "BF16 bf16/fp32": ("bf16", "fp32"),
    "BF16 bf16/bf16": ("bf16", "bf16"),
    "FP16 fp16/fp32": ("fp16", "fp32"),
    "FP16 fp16/fp16": ("fp16", "fp16"),
    "E5M2 fp16/fp32": ("e5m2", "fp32"),
}
ROW_BLOCK = 8192             # rows per tree32 call (memory)


# --- data -----------------------------------------------------------------------
def load_cifar10_test(cifar_dir: Path):
    with open(cifar_dir / "test_batch", "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)     # NHWC uint8
    return np.ascontiguousarray(x), np.asarray(d[b"labels"], dtype=np.int64)


def pad_k(x, axis):
    short = (-x.shape[axis]) % T
    if not short:
        return x
    shape = list(x.shape)
    shape[axis] = short
    return np.concatenate([x, np.zeros(shape, dtype=x.dtype)], axis=axis)


def pad_n(W):
    short = (-W.shape[1]) % T
    return W if not short else np.concatenate([W, np.zeros((W.shape[0], short), W.dtype)], 1)


# --- what the array outputs, vectorized ------------------------------------------
def passes_int(A, W, out, off):
    """Pass values [KT, M, Npad] for INT8 A [M, K], W [K, N]: the exact 32-term
    integer sums, then the output path (int32: as is; else int -> FP32 ->
    2^off -> reducer format)."""
    A = pad_k(A.astype(np.float64), 1)
    W = pad_n(pad_k(W.astype(np.float64), 0))
    KT = A.shape[1] // T
    P = np.empty((KT, A.shape[0], W.shape[1]), dtype=np.float64)
    for t in range(KT):
        P[t] = A[:, t * T:(t + 1) * T] @ W[t * T:(t + 1) * T]     # exact: < 2^53
    if out is None:
        return P
    return sweep.rnd(np.ldexp(P, off), out)


def passes_float(A, W, fmt):
    """Pass values for A, W already in `fmt`: exact products, FP32 tree, the
    format's reducer (BF16 -> BF16, FP16 / E5M2 -> FP16)."""
    A = pad_k(A.astype(np.float64), 1)
    W = pad_n(pad_k(W.astype(np.float64), 0))
    KT, M = A.shape[1] // T, A.shape[0]
    P = np.empty((KT, M, W.shape[1]), dtype=np.float64)
    for t in range(KT):
        for r in range(0, M, ROW_BLOCK):
            P[t, r:r + ROW_BLOCK] = sweep.float_pass(
                A[r:r + ROW_BLOCK, t * T:(t + 1) * T], W[t * T:(t + 1) * T], fmt)
    return P


def accumulate(P, acc, off, N):
    """Add the K tiles' pass values on the vector core, rounding to `acc`
    after every add; undo the exponent offset (exact)."""
    if acc == "exact":
        return np.rint(P.sum(axis=0)[:, :N]).astype(np.int64)
    s = np.zeros(P.shape[1:], dtype=np.float64)
    for t in range(P.shape[0]):
        s = sweep.rnd(s + P[t], acc)
    return np.ldexp(s, -off)[:, :N]


def int_gemm(name):
    out, off, acc = INT_PATHS[name]
    return lambda A, W: accumulate(passes_int(A, W, out, off), acc, off, W.shape[1])


def float_gemm(name):
    fmt, acc = FLOAT_PATHS[name]
    return lambda A, W: accumulate(passes_float(A, W, fmt), acc, 0, W.shape[1])


# --- the cycle model ------------------------------------------------------------
class ArrayRunner:
    """Every GEMM of a network through one SystolicArrayMEISSA, tile by tile:
    shift in a 32 x 32 weight tile (32 cycles), stream the M rows, wait for
    the last result, next tile. Counts cycles and checks every tile against
    the vectorized model."""

    def __init__(self, dtype, int_output=None, off=0):
        self.dtype = dtype
        # The Python reference path for every format, so the cycle counts of
        # the INT8 rows (Python only) and the float rows are counted alike:
        # the native kernel comes out a cycle or two per tile lower.
        self.sa = SystolicArrayMEISSA(size=T, dtype=dtype, use_mixed_adder=False,
                                      int_output=int_output, int_exp_offset=off,
                                      use_native=False)
        self.cycles = 0
        self.tiles = 0
        self.mismatches = 0
        self.values = 0

    def _tick(self):
        self.sa.tick(float(self.cycles))
        self.cycles += 1

    def tile(self, A_t, W_t):
        sa = self.sa
        n0 = len(sa.get_buffer())
        for c in range(T):                       # first pushed lands in the last column
            assert sa.enqueue_weights(W_t[:, T - 1 - c].tolist(), dtype=self.dtype)
            sa.set_control(weight_en=True, mac_shift=False, start=False, stall=False)
            self._tick()
        sa.set_control(weight_en=False, mac_shift=True, start=True, stall=False)
        M, sent = A_t.shape[0], 0
        while len(sa.get_buffer()) < n0 + M:
            if sent < M and sa.enqueue(A_t[sent].tolist(), dtype=self.dtype):
                sent += 1
            self._tick()
        self.tiles += 1
        return np.asarray(sa.get_buffer()[n0:n0 + M], dtype=np.float64)

    def passes(self, A, W, expect):
        """Pass values [KT, M, Npad] from the array; `expect` is the vectorized
        model's answer for the same A, W."""
        A = pad_k(A.astype(np.float64), 1)
        W = pad_n(pad_k(W.astype(np.float64), 0))
        KT, NT = A.shape[1] // T, W.shape[1] // T
        P = np.empty_like(expect)
        for t in range(KT):
            for n in range(NT):
                got = self.tile(A[:, t * T:(t + 1) * T], W[t * T:(t + 1) * T, n * T:(n + 1) * T])
                P[t, :, n * T:(n + 1) * T] = got
        self.mismatches += int((P != expect).sum())
        self.values += P.size
        assert self.sa.overflow_count == 0
        return P

    def int_gemm(self, name):
        out, off, acc = INT_PATHS[name]

        def gemm(A, W):
            P = self.passes(A, W, passes_int(A, W, out, off))
            return accumulate(P, acc, off, W.shape[1])
        return gemm

    def float_gemm(self, name):
        fmt, acc = FLOAT_PATHS[name]

        def gemm(A, W):
            P = self.passes(A, W, passes_float(A, W, fmt))
            return accumulate(P, acc, 0, W.shape[1])
        return gemm


# --- TFLite itself --------------------------------------------------------------
def tflite_run(model_path, images, reference_kernels=False, logits_tensor=None):
    """Predictions (argmax of the model output) and, if asked, one intermediate
    tensor per image."""
    import tensorflow as tf
    kw = {}
    if reference_kernels:
        kw["experimental_op_resolver_type"] = tf.lite.experimental.OpResolverType.BUILTIN_REF
    if logits_tensor is not None:
        kw["experimental_preserve_all_tensors"] = True
    it = tf.lite.Interpreter(model_path=str(model_path), **kw)
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    out = it.get_output_details()[0]
    preds = np.empty(len(images), dtype=np.int64)
    logits = None
    for i, img in enumerate(images):
        it.set_tensor(inp["index"], img[None].astype(inp["dtype"]))
        it.invoke()
        preds[i] = int(np.argmax(it.get_tensor(out["index"])[0]))
        if logits_tensor is not None:
            v = it.get_tensor(logits_tensor)[0]
            if logits is None:
                logits = np.empty((len(images),) + v.shape, dtype=v.dtype)
            logits[i] = v
    return preds, logits


# --- the runs -------------------------------------------------------------------
_GRAPHS = {}


def _init_worker(g_int, g_f32):
    _GRAPHS["int"], _GRAPHS["f32"] = g_int, g_f32
    np.seterr(over="ignore", invalid="ignore")


def _job(args):
    """One batch of images through one path (a worker process, or inline)."""
    kind, name, xb = args
    if kind == "int":
        return tfl.run_int8(_GRAPHS["int"], xb, int_gemm(name))
    fmt = FLOAT_PATHS[name][0]
    store = lambda v: sweep.rnd(v, fmt).astype(np.float32)   # noqa: E731
    return tfl.run_float(_GRAPHS["f32"], xb, float_gemm(name), store)


def run_batches(pool, kind, name, x, batch):
    jobs = [(kind, name, x[i:i + batch]) for i in range(0, len(x), batch)]
    results = pool.map(_job, jobs, chunksize=1) if pool is not None else map(_job, jobs)
    outs, stats = [], {"macs": 0, "nonfinite": 0}
    for o, s in results:
        outs.append(o)
        for k in stats:
            stats[k] += s[k]
    return np.concatenate(outs), stats


def file_sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]


def git_head(path):
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--tiny", default=str(REPO_ROOT / "third_party" / "mlperf-tiny"),
                    help="clone of github.com/mlcommons/tiny")
    ap.add_argument("--cifar", default=str(REPO_ROOT / "data" / "cifar-10-batches-py"))
    ap.add_argument("--n-images", type=int, default=10000,
                    help="test images beyond the 200 performance samples")
    ap.add_argument("--cycle-images", type=int, default=5,
                    help="performance samples run through the cycle model")
    ap.add_argument("--batch", type=int, default=100, help="images per job (float paths: 1/4)")
    ap.add_argument("--jobs", type=int, default=8, help="worker processes")
    ap.add_argument("--out", default=str(REPO_ROOT / "logs" / "mlperf_tiny"))
    args = ap.parse_args()
    t_start = time.time()

    tiny, cifar = Path(args.tiny), Path(args.cifar)
    x_all, y_all = load_cifar10_test(cifar)
    perf_idx = np.load(tiny / IC_DIR / "perf_samples_idxs.npy")
    sel = np.unique(np.concatenate([perf_idx, np.arange(min(args.n_images, len(x_all)))]))
    x, y = x_all[sel], y_all[sel]
    perf_pos = np.searchsorted(sel, perf_idx)          # positions of the 200 in sel
    x_int8 = (x.astype(np.int64) - 128).astype(np.int8)
    x_f32 = x.astype(np.float32)
    print(f"{len(sel)} test images ({len(perf_idx)} performance samples)", flush=True)

    g_int = tfl.load_tflite(tiny / MODELS["int8"])
    g_f32 = tfl.load_tflite(tiny / MODELS["fp32"])
    fc_out = g_int.op_output("FULLY_CONNECTED")
    _init_worker(g_int, g_f32)
    pool = Pool(args.jobs, initializer=_init_worker, initargs=(g_int, g_f32)) if args.jobs > 1 else None

    rows, preds_all = [], {}

    def add_row(name, group, preds, logits=None, **extra):
        top1_perf = 100.0 * np.mean(preds[perf_pos] == y[perf_pos])
        top1_all = 100.0 * np.mean(preds == y)
        row = dict(config=name, group=group, top1_perf200=round(top1_perf, 2),
                   top1_full=round(top1_all, 2), n_full=len(sel), target_top1=TARGET_TOP1,
                   meets_target=bool(top1_perf >= TARGET_TOP1), **extra)
        rows.append(row)
        preds_all[name] = preds
        if logits is not None:
            preds_all[name + " logits"] = logits
        print(f"  {name:36s} top-1 perf200 {top1_perf:6.2f}%  full {top1_all:6.2f}%"
              + (f"  cycles {extra['sa_cycles_per_inference']}" if "sa_cycles_per_inference" in extra else ""),
              flush=True)
        return row

    # -- TFLite references -------------------------------------------------------
    print("TFLite references", flush=True)
    p, _ = tflite_run(tiny / MODELS["fp32"], x_f32)
    add_row("TFLite FP32 model", "reference", p, lane_bits=32)
    p_ref, logits_ref = tflite_run(tiny / MODELS["int8"], x_int8, reference_kernels=True,
                                   logits_tensor=fc_out)
    p_opt, _ = tflite_run(tiny / MODELS["int8"], x_int8)      # TF 2.14 default: XNNPACK
    add_row("TFLite INT8 model (default kernels, XNNPACK)", "reference", p_opt, lane_bits=32,
            agree_tflite_int8_pct=round(100.0 * np.mean(p_opt == p_ref), 3))
    add_row("TFLite INT8 model (reference kernels)", "reference", p_ref, logits_ref,
            lane_bits=32, agree_tflite_int8_pct=100.0, logits_exact_pct=100.0, logit_mae_lsb=0.0)

    def compare(preds, logits=None):
        d = dict(agree_tflite_int8_pct=round(100.0 * np.mean(preds == p_ref), 3))
        if logits is not None:
            diff = logits.astype(np.int64) - logits_ref.astype(np.int64)
            d.update(logits_exact_pct=round(100.0 * np.mean(diff == 0), 3),
                     logit_mae_lsb=round(float(np.abs(diff).mean()), 4),
                     logit_max_err_lsb=int(np.abs(diff).max()))
        return d

    # -- Atalla, vectorized ---------------------------------------------------------
    print("Atalla INT8 output paths (official INT8 model)", flush=True)
    int_rows = {}
    for name in INT_PATHS:
        logits, st = run_batches(pool, "int", name, x_int8, args.batch)
        preds = logits.argmax(axis=1)
        out, off, acc = INT_PATHS[name]
        int_rows[name] = add_row(
            f"Atalla INT8 {name}", "atalla-int8", preds, logits,
            lane_bits=32 if out is None else 16, array_output=out or "int32",
            k_tile_accumulate=acc, exp_offset=off, macs_per_inference=st["macs"] // len(sel),
            nonfinite=st["nonfinite"], **compare(preds, logits))

    print("Atalla float formats (official FP32 model)", flush=True)
    float_rows = {}
    for name, (fmt, acc) in FLOAT_PATHS.items():
        logits, st = run_batches(pool, "float", name, x_f32, max(1, args.batch // 4))
        preds = logits.argmax(axis=1)
        float_rows[name] = add_row(
            f"Atalla {name}", "atalla-float", preds, lane_bits=16, array_output=fmt,
            k_tile_accumulate=acc, macs_per_inference=st["macs"] // len(sel),
            nonfinite=st["nonfinite"], **compare(preds))

    if pool is not None:
        pool.close()

    # -- the cycle model ------------------------------------------------------------
    n_cyc = min(args.cycle_images, len(perf_idx))
    print(f"cycle model, {n_cyc} performance samples", flush=True)
    cyc = {}
    xi, xf = x_int8[perf_pos[:n_cyc]], x_f32[perf_pos[:n_cyc]]

    def one_at_a_time(run, x):
        # Single stream, as MLPerf Tiny measures: every image reloads every
        # weight tile. A batch would amortize the loads and drains.
        return np.concatenate([run(x[i:i + 1])[0] for i in range(len(x))])

    for name, (out, off, acc) in (("int32", INT_PATHS["int32"]),
                                  ("fp16/fp16", INT_PATHS["fp16/fp16"])):
        t0 = time.time()
        ar = ArrayRunner("int8", int_output=out, off=off)
        gemm = ar.int_gemm(name)
        logits = one_at_a_time(lambda xb: tfl.run_int8(g_int, xb, gemm), xi)
        same = int((logits == preds_all[f"Atalla INT8 {name} logits"][perf_pos[:n_cyc]]).all())
        cyc[name] = dict(cycles=ar.cycles // n_cyc, tiles=ar.tiles // n_cyc,
                         mismatches=ar.mismatches, values=ar.values, same_logits=same,
                         seconds=round(time.time() - t0))
        print(f"  int8 {name}: {cyc[name]}", flush=True)
    for name, (fmt, acc) in (("BF16 bf16/fp32", FLOAT_PATHS["BF16 bf16/fp32"]),):
        t0 = time.time()
        ar = ArrayRunner(fmt)
        store = lambda v, fmt=fmt: sweep.rnd(v, fmt).astype(np.float32)   # noqa: E731
        gemm = ar.float_gemm(name)
        logits = one_at_a_time(lambda xb: tfl.run_float(g_f32, xb, gemm, store), xf)
        same = int((logits.argmax(axis=1) == preds_all[f"Atalla {name}"][perf_pos[:n_cyc]]).all())
        cyc[name] = dict(cycles=ar.cycles // n_cyc, tiles=ar.tiles // n_cyc,
                         mismatches=ar.mismatches, values=ar.values, same_preds=same,
                         seconds=round(time.time() - t0))
        print(f"  {name}: {cyc[name]}", flush=True)
    assert all(c["mismatches"] == 0 for c in cyc.values()), "cycle model != vectorized model"

    # Cycles depend only on the tiling and whether a converter stage is in the
    # path, so the measured counts cover every row of the same kind.
    for name, row in int_rows.items():
        src = "int32" if INT_PATHS[name][0] is None else "fp16/fp16"
        row.update(sa_cycles_per_inference=cyc[src]["cycles"], cycles_measured=(name == src),
                   array_utilization_pct=round(100.0 * row["macs_per_inference"]
                                               / (cyc[src]["cycles"] * T * T), 1))
    for name, row in float_rows.items():
        row.update(sa_cycles_per_inference=cyc["BF16 bf16/fp32"]["cycles"],
                   cycles_measured=(name == "BF16 bf16/fp32"),
                   array_utilization_pct=round(100.0 * row["macs_per_inference"]
                                               / (cyc["BF16 bf16/fp32"]["cycles"] * T * T), 1))

    # -- outputs --------------------------------------------------------------------
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["config", "group", "top1_perf200", "top1_full", "n_full", "target_top1",
            "meets_target", "agree_tflite_int8_pct", "logits_exact_pct", "logit_mae_lsb",
            "logit_max_err_lsb", "lane_bits", "array_output", "k_tile_accumulate",
            "exp_offset", "macs_per_inference", "sa_cycles_per_inference",
            "array_utilization_pct", "cycles_measured", "nonfinite"]
    with open(out_dir / "resnet8_cifar10.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    meta = dict(benchmark="MLPerf Tiny v1.x image classification, closed division",
                model="ResNet-8 (pretrainedResnet_quant.tflite / pretrainedResnet.tflite)",
                model_sha256={k: file_sha(tiny / v) for k, v in MODELS.items()},
                mlperf_tiny_commit=git_head(tiny), atalla_sim_commit=git_head(REPO_ROOT),
                n_images=int(len(sel)), perf_samples=int(len(perf_idx)),
                cycle_model=cyc, seconds=round(time.time() - t_start),
                date=time.strftime("%Y-%m-%d"))
    (out_dir / "resnet8_cifar10.json").write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))
    np.savez_compressed(out_dir / "resnet8_cifar10_preds.npz", sel=sel, labels=y,
                        perf_pos=perf_pos, **{k.replace(" ", "_").replace("/", "-"): v
                                              for k, v in preds_all.items()})
    print(f"wrote {out_dir}/resnet8_cifar10.{{csv,json}} in {meta['seconds']} s")


if __name__ == "__main__":
    np.seterr(over="ignore", invalid="ignore")
    main()
