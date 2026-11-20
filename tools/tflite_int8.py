"""A TFLite model as numpy: the graph reader, TensorFlow Lite's own INT8
arithmetic, and a layer-by-layer runner whose matrix multiplies are supplied
by the caller -- so a quantized model can be run with its GEMMs replaced by a
model of the MEISSA array and everything else done exactly as TFLite does it.

What TFLite does in a fully-integer (INT8) model, reproduced here bit for bit
(tensorflow/lite/kernels/internal/reference/integer_ops/*.h and
kernels/internal/common.h, TF 2.14):

  CONV_2D / FULLY_CONNECTED
      acc  = sum((a - zp_in) * w) + bias                      exact int32
      y    = clamp(mul_by_qmult(acc, q[n], shift[n]) + zp_out)  per channel
      q, shift = quantize_multiplier(s_in * s_w[n] / s_out)   Q31 fixed point
  ADD    both inputs rescaled to a common Q20 fixed point, added, rescaled
  AVERAGE_POOL_2D  integer mean, half away from zero
  RESHAPE  nothing;  SOFTMAX  not reproduced (argmax of the logits instead)

`mul_by_qmult` is gemmlowp's SaturatingRoundingDoublingHighMul followed by
RoundingDivideByPOT, which is what every TFLite integer kernel rounds with.

The array multiplies the stored INT8 activations as they are: the zero point
is folded into the bias instead, bias' = bias - zp_in * sum_k w[k, n], which
is exact and the usual deployment trick (a - zp_in does not fit in 8 bits).

Reading the model needs tensorflow (for its flatbuffer schema module); running
one does not.
"""
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

INT8_MIN, INT8_MAX = -128, 127


# --- the flatbuffer -----------------------------------------------------------
@dataclass
class Tensor:
    index: int
    name: str
    shape: Tuple[int, ...]
    dtype: np.dtype
    scale: Optional[np.ndarray]        # float32, one per channel or one
    zero_point: Optional[np.ndarray]   # int64, same length as scale
    qdim: int                          # the per-channel axis
    data: Optional[np.ndarray]         # constants only


@dataclass
class Op:
    name: str
    inputs: List[int]
    outputs: List[int]
    options: Dict[str, int] = field(default_factory=dict)


@dataclass
class Graph:
    tensors: List[Tensor]
    ops: List[Op]
    inputs: List[int]
    outputs: List[int]

    def op_output(self, name: str) -> int:
        """Index of the (single) output tensor of the one op called `name`."""
        hits = [op for op in self.ops if op.name == name]
        if len(hits) != 1:
            raise ValueError(f"{len(hits)} {name} ops in the graph")
        return hits[0].outputs[0]


def load_tflite(path) -> Graph:
    """Read a .tflite file: tensors with their quantization and constant data,
    operators with the options the runner needs (stride, padding, fused
    activation, pool window)."""
    from tensorflow.lite.python import schema_py_generated as fb

    buf = bytearray(open(path, "rb").read())
    model = fb.Model.GetRootAsModel(buf, 0)
    sg = model.Subgraphs(0)

    np_types = {fb.TensorType.FLOAT32: np.dtype(np.float32),
                fb.TensorType.INT32: np.dtype(np.int32),
                fb.TensorType.INT8: np.dtype(np.int8),
                fb.TensorType.UINT8: np.dtype(np.uint8),
                fb.TensorType.INT64: np.dtype(np.int64)}
    tensors = []
    for i in range(sg.TensorsLength()):
        t = sg.Tensors(i)
        dt = np_types[t.Type()]
        shape = tuple(int(d) for d in t.ShapeAsNumpy())
        q = t.Quantization()
        scale = zp = None
        qdim = 0
        if q is not None and q.ScaleLength():
            scale = np.asarray(q.ScaleAsNumpy(), dtype=np.float32)
            zp = np.asarray(q.ZeroPointAsNumpy(), dtype=np.int64)
            qdim = int(q.QuantizedDimension())
        data = None
        b = model.Buffers(t.Buffer())
        if b.DataLength():
            data = np.frombuffer(b.DataAsNumpy().tobytes(),
                                 dtype=dt.newbyteorder("<")).reshape(shape)
        tensors.append(Tensor(i, t.Name().decode(), shape, dt, scale, zp, qdim, data))

    names = {v: k for k, v in vars(fb.BuiltinOperator).items() if not k.startswith("_")}
    ops = []
    for j in range(sg.OperatorsLength()):
        op = sg.Operators(j)
        oc = model.OperatorCodes(op.OpcodeIndex())
        code = max(int(oc.DeprecatedBuiltinCode()), int(oc.BuiltinCode()))
        name = names[code]
        opts: Dict[str, int] = {}
        tab = op.BuiltinOptions()
        if tab is not None:
            if name == "CONV_2D":
                o = fb.Conv2DOptions(); o.Init(tab.Bytes, tab.Pos)
                opts = dict(stride_h=o.StrideH(), stride_w=o.StrideW(), padding=o.Padding(),
                            act=o.FusedActivationFunction(),
                            dil_h=o.DilationHFactor() or 1, dil_w=o.DilationWFactor() or 1)
            elif name == "AVERAGE_POOL_2D":
                o = fb.Pool2DOptions(); o.Init(tab.Bytes, tab.Pos)
                opts = dict(stride_h=o.StrideH(), stride_w=o.StrideW(), padding=o.Padding(),
                            act=o.FusedActivationFunction(),
                            filter_h=o.FilterHeight(), filter_w=o.FilterWidth())
            elif name == "ADD":
                o = fb.AddOptions(); o.Init(tab.Bytes, tab.Pos)
                opts = dict(act=o.FusedActivationFunction())
            elif name == "FULLY_CONNECTED":
                o = fb.FullyConnectedOptions(); o.Init(tab.Bytes, tab.Pos)
                opts = dict(act=o.FusedActivationFunction())
        ops.append(Op(name, [int(i) for i in op.InputsAsNumpy()],
                      [int(i) for i in op.OutputsAsNumpy()], opts))
    return Graph(tensors, ops, [int(i) for i in sg.InputsAsNumpy()],
                 [int(i) for i in sg.OutputsAsNumpy()])


# --- TFLite's fixed-point arithmetic ------------------------------------------
# tflite::ActivationFunctionType and tflite::Padding
ACT_NONE, ACT_RELU, ACT_RELU_N1_TO_1, ACT_RELU6 = 0, 1, 2, 3
PAD_SAME, PAD_VALID = 0, 1


def quantize_multiplier(m: float) -> Tuple[int, int]:
    """QuantizeMultiplier: a positive double as a Q31 significand and a shift
    (m = q * 2**(shift - 31)), rounded half away from zero."""
    if m == 0.0:
        return 0, 0
    q, shift = math.frexp(m)                      # q in [0.5, 1)
    q_fixed = int(math.floor(abs(q) * (1 << 31) + 0.5)) * (1 if q >= 0 else -1)
    if q_fixed == (1 << 31):
        q_fixed //= 2
        shift += 1
    if shift < -31:
        return 0, 0
    return q_fixed, shift


def quantize_multipliers(ms: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    qs, ss = zip(*(quantize_multiplier(float(m)) for m in ms))
    return np.asarray(qs, dtype=np.int64), np.asarray(ss, dtype=np.int64)


def _trunc_div_pow2(v: np.ndarray, k: int) -> np.ndarray:
    """C integer division by 2**k: toward zero."""
    return np.sign(v) * (np.abs(v) >> k)


def mul_by_qmult(x, q, shift) -> np.ndarray:
    """MultiplyByQuantizedMultiplier(x, q, shift) for int32 x (int64 here, in
    int32 range), q and shift broadcastable to x. Double rounding, as TFLite
    without TFLITE_SINGLE_ROUNDING: the high 32 bits of 2 * x * q, rounded,
    then a rounding arithmetic right shift."""
    x = np.asarray(x, dtype=np.int64)
    q = np.asarray(q, dtype=np.int64)
    shift = np.asarray(shift, dtype=np.int64)
    left = np.maximum(shift, 0)
    right = np.maximum(-shift, 0)
    ab = np.left_shift(x, left) * q
    nudge = np.where(ab >= 0, 1 << 30, 1 - (1 << 30))
    hi = _trunc_div_pow2(ab + nudge, 31)        # SaturatingRoundingDoublingHighMul
    mask = np.left_shift(np.int64(1), right) - 1  # RoundingDivideByPOT
    rem = hi & mask
    thr = (mask >> 1) + (hi < 0)
    return np.right_shift(hi, right) + (rem > thr)


def activation_range(act: int, scale: float, zp: int) -> Tuple[int, int]:
    """CalculateActivationRangeQuantized for int8."""
    lo, hi = INT8_MIN, INT8_MAX
    qz = lambda v: zp + int(math.floor(v / float(scale) + 0.5))

    if act == ACT_RELU:
        lo = max(lo, qz(0.0))
    elif act == ACT_RELU6:
        lo, hi = max(lo, qz(0.0)), min(hi, qz(6.0))
    elif act == ACT_RELU_N1_TO_1:
        lo, hi = max(lo, qz(-1.0)), min(hi, qz(1.0))
    return lo, hi


def requantize(acc, q, shift, zp, lo, hi) -> np.ndarray:
    """int32 accumulator -> int8 output, the conv / FC way."""
    return np.clip(mul_by_qmult(acc, q, shift) + zp, lo, hi).astype(np.int8)


def add_int8(a: np.ndarray, sa: float, za: int, b: np.ndarray, sb: float, zb: int,
             so: float, zo: int, act: int) -> np.ndarray:
    """reference_ops::Add for int8 (kernels/add.cc: left_shift 20)."""
    left_shift = 20
    twice_max = 2.0 * float(max(np.float32(sa), np.float32(sb)))
    qa, sha = quantize_multiplier(float(np.float32(sa)) / twice_max)
    qb, shb = quantize_multiplier(float(np.float32(sb)) / twice_max)
    qo, sho = quantize_multiplier(twice_max / ((1 << left_shift) * float(np.float32(so))))
    assert sha <= 0 and shb <= 0 and sho <= 0
    xa = (a.astype(np.int64) - za) << left_shift
    xb = (b.astype(np.int64) - zb) << left_shift
    raw = mul_by_qmult(xa, qa, sha) + mul_by_qmult(xb, qb, shb)
    lo, hi = activation_range(act, so, zo)
    return np.clip(mul_by_qmult(raw, qo, sho) + zo, lo, hi).astype(np.int8)


def avgpool_int8(x: np.ndarray, fh: int, fw: int, sh: int, sw: int, padding: int,
                 act: int, scale: float, zp: int) -> np.ndarray:
    """reference_integer_ops::AveragePool: integer mean over the valid part of
    the window, rounded half away from zero."""
    N, H, W, C = x.shape
    OH, OW, pads = conv_geometry(H, W, fh, fw, sh, sw, padding)
    pt, pb, pl, pr = pads
    out = np.zeros((N, OH, OW, C), dtype=np.int64)
    for oy in range(OH):
        y0, y1 = max(oy * sh - pt, 0), min(oy * sh - pt + fh, H)
        for ox in range(OW):
            x0, x1 = max(ox * sw - pl, 0), min(ox * sw - pl + fw, W)
            acc = x[:, y0:y1, x0:x1, :].astype(np.int64).sum(axis=(1, 2))
            cnt = (y1 - y0) * (x1 - x0)
            out[:, oy, ox, :] = np.where(acc > 0, (acc + cnt // 2) // cnt,
                                         -((-acc + cnt // 2) // cnt))
    lo, hi = activation_range(act, scale, zp)
    return np.clip(out, lo, hi).astype(np.int8)


# --- convolution as a matrix multiply -------------------------------------
def conv_geometry(H, W, kh, kw, sh, sw, padding, dh=1, dw=1):
    """Output size and (top, bottom, left, right) padding, as TFLite's
    ComputePaddingHeightWidth: SAME splits the total with the extra row at
    the bottom / right."""
    ekh, ekw = (kh - 1) * dh + 1, (kw - 1) * dw + 1
    if padding == PAD_SAME:
        OH, OW = -(-H // sh), -(-W // sw)
        th = max((OH - 1) * sh + ekh - H, 0)
        tw = max((OW - 1) * sw + ekw - W, 0)
        pads = (th // 2, th - th // 2, tw // 2, tw - tw // 2)
    else:
        OH, OW = (H - ekh) // sh + 1, (W - ekw) // sw + 1
        pads = (0, 0, 0, 0)
    return OH, OW, pads


def im2col(x: np.ndarray, kh, kw, sh, sw, pads, fill) -> np.ndarray:
    """[N, H, W, C] -> [N, OH * OW, kh * kw * C], K ordered (ky, kx, c) to match
    TFLite's [Cout, kh, kw, Cin] filters. Padding holds `fill` (the input's
    zero point, so padded taps contribute (zp - zp) * w = 0 after the fold)."""
    N, H, W, C = x.shape
    pt, pb, pl, pr = pads
    OH = (H + pt + pb - kh) // sh + 1
    OW = (W + pl + pr - kw) // sw + 1
    xp = np.full((N, H + pt + pb, W + pl + pr, C), fill, dtype=x.dtype)
    xp[:, pt:pt + H, pl:pl + W, :] = x
    cols = np.empty((N, OH, OW, kh, kw, C), dtype=x.dtype)
    for ky in range(kh):
        for kx in range(kw):
            cols[:, :, :, ky, kx, :] = xp[:, ky:ky + sh * OH:sh, kx:kx + sw * OW:sw, :]
    return cols.reshape(N, OH * OW, kh * kw * C)


# --- running a graph ---------------------------------------------------------
# gemm(A[M, K], W[K, N]) -> [M, N]: the exact int64 sum, or a float64 array of
# whatever the modelled array + vector core produced instead.
Gemm = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _scales(t: Tensor):
    return t.scale.astype(np.float64), t.zero_point


def _matmul_layer(g: Graph, op: Op, A: np.ndarray, zp_in: int, s_in: float, gemm: Gemm,
                  stats: Dict[str, int]) -> np.ndarray:
    """Shared by CONV_2D (A = im2col patches) and FULLY_CONNECTED (A = x)."""
    wt, bt, ot = g.tensors[op.inputs[1]], g.tensors[op.inputs[2]], g.tensors[op.outputs[0]]
    Wm = wt.data.reshape(wt.shape[0], -1).T.astype(np.int64)      # [K, Cout]
    bias = bt.data.astype(np.int64)
    fold = bias - zp_in * Wm.sum(axis=0)                           # exact
    s_w, _ = _scales(wt)
    s_out, zp_out = float(ot.scale[0]), int(ot.zero_point[0])
    # per-channel: double(s_in) * double(s_w[n]) / double(s_out)
    # per-tensor (FC): double(float(s_in * s_w)) / double(s_out), as kernel_util.cc
    if len(s_w) > 1:
        eff = float(np.float32(s_in)) * s_w / s_out
    else:
        eff = np.array([float(np.float32(s_in) * np.float32(s_w[0])) / s_out])
    lo, hi = activation_range(op.options.get("act", ACT_NONE), s_out, zp_out)
    M, K = A.shape
    stats["macs"] += M * K * Wm.shape[1]
    S = gemm(A, Wm)
    if np.issubdtype(S.dtype, np.integer):
        q, sh = quantize_multipliers(eff)
        return requantize(S + fold, q, sh, zp_out, lo, hi)
    # A float sum (16-bit lane paths): the vector core finishes in FP32.
    stats["nonfinite"] += int((~np.isfinite(S)).sum())
    S = np.where(np.isfinite(S), S, 0.0)
    y = np.rint((S.astype(np.float32) + fold.astype(np.float32)) * eff.astype(np.float32))
    return np.clip(y + zp_out, lo, hi).astype(np.int8)


def run_int8(g: Graph, x: np.ndarray, gemm: Gemm) -> Tuple[np.ndarray, Dict[str, int]]:
    """Run a fully-integer graph on a batch x [N, ...] of int8 inputs. Returns
    the int8 logits (the FULLY_CONNECTED output; SOFTMAX is monotonic, so
    argmax is unchanged) and {"macs", "nonfinite"}."""
    vals: Dict[int, np.ndarray] = {g.inputs[0]: x}
    stats = {"macs": 0, "nonfinite": 0}
    logits = None
    for op in g.ops:
        it = g.tensors[op.inputs[0]]
        a = vals[op.inputs[0]]
        s_in, zp_in = float(it.scale[0]), int(it.zero_point[0])
        if op.name == "CONV_2D":
            o = op.options
            wt = g.tensors[op.inputs[1]]
            _, kh, kw, _ = wt.shape
            N, H, W, C = a.shape
            OH, OW, pads = conv_geometry(H, W, kh, kw, o["stride_h"], o["stride_w"],
                                         o["padding"], o["dil_h"], o["dil_w"])
            A = im2col(a, kh, kw, o["stride_h"], o["stride_w"], pads, zp_in)
            y = _matmul_layer(g, op, A.reshape(N * OH * OW, -1), zp_in, s_in, gemm, stats)
            out = y.reshape(N, OH, OW, -1)
        elif op.name == "FULLY_CONNECTED":
            out = _matmul_layer(g, op, a.reshape(a.shape[0], -1), zp_in, s_in, gemm, stats)
            logits = out
        elif op.name == "ADD":
            bt, ot = g.tensors[op.inputs[1]], g.tensors[op.outputs[0]]
            b = vals[op.inputs[1]]
            out = add_int8(a, s_in, zp_in, b, float(bt.scale[0]), int(bt.zero_point[0]),
                           float(ot.scale[0]), int(ot.zero_point[0]),
                           op.options.get("act", ACT_NONE))
        elif op.name == "AVERAGE_POOL_2D":
            o = op.options
            out = avgpool_int8(a, o["filter_h"], o["filter_w"], o["stride_h"], o["stride_w"],
                               o["padding"], o.get("act", ACT_NONE), s_in, zp_in)
        elif op.name == "RESHAPE":
            out = a.reshape((a.shape[0],) + tuple(g.tensors[op.outputs[0]].shape[1:]))
        elif op.name == "SOFTMAX":
            out = a                     # argmax only; see the module docstring
        else:
            raise NotImplementedError(op.name)
        vals[op.outputs[0]] = out
    return logits, stats


def run_float(g: Graph, x: np.ndarray, gemm: Gemm, store: Callable[[np.ndarray], np.ndarray]
              ) -> Tuple[np.ndarray, Dict[str, int]]:
    """Run a float graph with every GEMM done by `gemm` and every activation
    tensor passed through `store` on its way to the next layer (rounding to
    the 16-bit lane format; identity for plain FP32). Bias adds, residual
    adds and the mean pool are FP32, as the vector core would do them.
    Returns the FP32 logits."""
    vals: Dict[int, np.ndarray] = {g.inputs[0]: store(x.astype(np.float32))}
    stats = {"macs": 0, "nonfinite": 0}
    logits = None

    def finish(S, bias, act):
        stats["nonfinite"] += int((~np.isfinite(S)).sum())
        y = S.astype(np.float32) + bias.astype(np.float32)
        if act == ACT_RELU:
            y = np.maximum(y, 0.0)
        elif act == ACT_RELU6:
            y = np.clip(y, 0.0, 6.0)
        return store(y)

    for op in g.ops:
        a = vals[op.inputs[0]]
        if op.name in ("CONV_2D", "FULLY_CONNECTED"):
            wt, bt = g.tensors[op.inputs[1]], g.tensors[op.inputs[2]]
            if op.name == "CONV_2D":
                o = op.options
                _, kh, kw, _ = wt.shape
                N, H, W, C = a.shape
                OH, OW, pads = conv_geometry(H, W, kh, kw, o["stride_h"], o["stride_w"],
                                             o["padding"], o["dil_h"], o["dil_w"])
                A = im2col(a, kh, kw, o["stride_h"], o["stride_w"], pads, 0.0)
                A = A.reshape(N * OH * OW, -1)
            else:
                A = a.reshape(a.shape[0], -1)
            Wm = store(wt.data.reshape(wt.shape[0], -1).T.astype(np.float32))
            stats["macs"] += A.shape[0] * A.shape[1] * Wm.shape[1]
            out = finish(gemm(A, Wm), bt.data, op.options.get("act", ACT_NONE))
            if op.name == "CONV_2D":
                out = out.reshape(N, OH, OW, -1)
            else:
                logits = out
        elif op.name == "ADD":
            out = finish(a.astype(np.float32) + vals[op.inputs[1]].astype(np.float32),
                         np.float32(0.0), op.options.get("act", ACT_NONE))
        elif op.name == "AVERAGE_POOL_2D":
            o = op.options
            N, H, W, C = a.shape
            OH, OW, pads = conv_geometry(H, W, o["filter_h"], o["filter_w"],
                                         o["stride_h"], o["stride_w"], o["padding"])
            assert pads == (0, 0, 0, 0) and OH == OW == 1, "only the global pool is modelled"
            out = store(a.astype(np.float32).mean(axis=(1, 2), keepdims=True))
        elif op.name == "RESHAPE":
            out = a.reshape((a.shape[0],) + tuple(g.tensors[op.outputs[0]].shape[1:]))
        elif op.name == "SOFTMAX":
            out = a
        else:
            raise NotImplementedError(op.name)
        vals[op.outputs[0]] = out
    return logits, stats
