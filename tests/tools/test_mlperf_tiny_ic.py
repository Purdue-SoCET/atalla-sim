"""tools/tflite_int8.py and tools/mlperf_tiny_ic.py: TFLite's integer
arithmetic, the convolution-as-GEMM lowering, and the vectorized array model
against the cycle model. The end-to-end check against TFLite itself needs
tensorflow, the MLPerf Tiny clone and CIFAR-10, and is skipped without them."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import tflite_int8 as tfl          # noqa: E402
import mlperf_tiny_ic as ic        # noqa: E402


def test_quantize_multiplier_is_q31_with_a_shift():
    assert tfl.quantize_multiplier(0.5) == (1 << 30, 0)
    assert tfl.quantize_multiplier(1.0) == (1 << 30, 1)      # 2^31 rolls over to 2^30, shift+1
    q, s = tfl.quantize_multiplier(0.00390625 * 3)          # 3 * 2^-8
    assert q * 2.0 ** (s - 31) == pytest.approx(3 * 2.0 ** -8, rel=1e-9)
    assert tfl.quantize_multiplier(0.0) == (0, 0)


def test_mul_by_qmult_rounds_like_gemmlowp():
    q = 1 << 30                                  # multiplier 0.5 * 2^shift
    # 0.5 * 2^-1 = 0.25: 3 * 0.25 = 0.75 -> 1, -3 * 0.25 = -0.75 -> -1
    assert tfl.mul_by_qmult(np.array([3, -3, 1000, -1000]), q, -1).tolist() == [1, -1, 250, -250]
    # ties: 2 * 0.25 = 0.5 -> 1 (away from zero in the high mul), 6 * 0.25 = 1.5 -> 2
    assert tfl.mul_by_qmult(np.array([2, 6, -2, -6]), q, -1).tolist() == [1, 2, -1, -2]
    # shift 0: just the doubling high mul, i.e. x * 0.5 rounded. gemmlowp's
    # nudge sends a negative tie toward zero: -2.5 -> -2, while 2.5 -> 3.
    assert tfl.mul_by_qmult(np.array([5, -5, 4]), q, 0).tolist() == [3, -2, 2]
    # per-channel multipliers broadcast along the last axis
    x = np.full((3, 2), 1000)
    out = tfl.mul_by_qmult(x, np.array([1 << 30, 1 << 29]), np.array([0, -2]))
    assert out.tolist() == [[500, 63]] * 3           # 1000 * 0.25 * 0.25 = 62.5 -> 63


def test_activation_range_for_int8():
    assert tfl.activation_range(tfl.ACT_NONE, 0.1, 4) == (-128, 127)
    assert tfl.activation_range(tfl.ACT_RELU, 0.1, 4) == (4, 127)
    assert tfl.activation_range(tfl.ACT_RELU, 0.1, -128) == (-128, 127)
    assert tfl.activation_range(tfl.ACT_RELU6, 0.05, -128) == (-128, -8)


def test_conv_geometry_matches_tflite_same_padding():
    assert tfl.conv_geometry(32, 32, 3, 3, 1, 1, tfl.PAD_SAME) == (32, 32, (1, 1, 1, 1))
    assert tfl.conv_geometry(32, 32, 3, 3, 2, 2, tfl.PAD_SAME) == (16, 16, (0, 1, 0, 1))
    assert tfl.conv_geometry(32, 32, 1, 1, 2, 2, tfl.PAD_SAME) == (16, 16, (0, 0, 0, 0))
    assert tfl.conv_geometry(8, 8, 8, 8, 8, 8, tfl.PAD_VALID) == (1, 1, (0, 0, 0, 0))


def direct_conv(x, w, zp, stride, pads):
    """sum((x - zp) * w) by loops, NHWC in, [Cout, kh, kw, Cin] filter."""
    N, H, W, C = x.shape
    Co, kh, kw, _ = w.shape
    pt, pb, pl, pr = pads
    xp = np.full((N, H + pt + pb, W + pl + pr, C), zp, dtype=np.int64)
    xp[:, pt:pt + H, pl:pl + W] = x
    OH = (H + pt + pb - kh) // stride + 1
    OW = (W + pl + pr - kw) // stride + 1
    out = np.zeros((N, OH, OW, Co), dtype=np.int64)
    for oy in range(OH):
        for ox in range(OW):
            patch = xp[:, oy * stride:oy * stride + kh, ox * stride:ox * stride + kw, :] - zp
            out[:, oy, ox] = np.einsum("nyxc,oyxc->no", patch, w.astype(np.int64))
    return out


@pytest.mark.parametrize("stride", [1, 2])
def test_im2col_with_the_zero_point_folded_equals_the_convolution(stride):
    rng = np.random.default_rng(1)
    x = rng.integers(-128, 128, (2, 9, 9, 5), dtype=np.int8)
    w = rng.integers(-128, 128, (7, 3, 3, 5), dtype=np.int8)
    zp = -17
    OH, OW, pads = tfl.conv_geometry(9, 9, 3, 3, stride, stride, tfl.PAD_SAME)
    A = tfl.im2col(x, 3, 3, stride, stride, pads, zp).reshape(2 * OH * OW, -1)
    Wm = w.reshape(7, -1).T.astype(np.int64)
    folded = A.astype(np.int64) @ Wm - zp * Wm.sum(axis=0)
    assert np.array_equal(folded.reshape(2, OH, OW, 7), direct_conv(x, w, zp, stride, pads))


def test_avgpool_rounds_half_away_from_zero():
    x = np.zeros((1, 2, 2, 2), dtype=np.int8)
    x[0, :, :, 0] = [[1, 0], [0, 0]]            # mean 0.25 -> 0
    x[0, :, :, 1] = [[-1, -1], [0, 0]]          # mean -0.5 -> -1
    out = tfl.avgpool_int8(x, 2, 2, 2, 2, tfl.PAD_VALID, tfl.ACT_NONE, 1.0, 0)
    assert out[0, 0, 0].tolist() == [0, -1]
    x[0, :, :, 0] = [[1, 1], [0, 0]]            # mean 0.5 -> 1
    assert tfl.avgpool_int8(x, 2, 2, 2, 2, tfl.PAD_VALID, tfl.ACT_NONE, 1.0, 0)[0, 0, 0, 0] == 1


def test_add_int8_against_the_dequantized_sum():
    rng = np.random.default_rng(2)
    a = rng.integers(-128, 128, 2000, dtype=np.int8)
    b = rng.integers(-128, 128, 2000, dtype=np.int8)
    sa, za, sb, zb, so, zo = 0.0393936, -128, 0.104195, 4, 0.0509457, -128
    got = tfl.add_int8(a, sa, za, b, sb, zb, so, zo, tfl.ACT_RELU).astype(np.int64)
    real = (a.astype(np.float64) - za) * sa + (b.astype(np.float64) - zb) * sb
    exp = np.clip(np.rint(real / so) + zo, zo, 127)
    assert np.abs(got - exp).max() <= 1                # fixed point vs real: one LSB at most
    assert np.mean(got == exp) > 0.95


@pytest.mark.parametrize("name", ["int32", "fp16/fp16", "bf16/fp32"])
def test_int8_passes_match_the_cycle_model(name):
    rng = np.random.default_rng(3)
    A = rng.integers(-128, 128, (40, 70), dtype=np.int8)
    W = rng.integers(-128, 128, (70, 20), dtype=np.int8)
    out, off, acc = ic.INT_PATHS[name]
    expect = ic.passes_int(A, W, out, off)
    ar = ic.ArrayRunner("int8", int_output=out, off=off)
    got = ar.passes(A, W, expect)
    assert ar.mismatches == 0 and got.shape == (3, 40, 32)
    assert ar.tiles == 3
    exact = A.astype(np.int64) @ W.astype(np.int64)
    acc_v = ic.accumulate(got, acc, off, 20)
    if name == "int32":
        assert np.array_equal(acc_v, exact)
    else:
        assert np.abs(acc_v - exact).max() <= np.abs(exact).max() * 2.0 ** -7


def test_float_passes_match_the_cycle_model():
    import int8_accuracy_sweep as sweep
    rng = np.random.default_rng(4)
    A = sweep.rnd(rng.standard_normal((40, 70)), "bf16")
    W = sweep.rnd(rng.standard_normal((70, 20)), "bf16")
    expect = ic.passes_float(A, W, "bf16")
    ar = ic.ArrayRunner("bf16")
    ar.passes(A, W, expect)
    assert ar.mismatches == 0
    assert ar.cycles > 3 * (32 + 40)                   # weights, rows, drain per tile


def _tiny_available():
    try:
        import tensorflow  # noqa: F401
    except ImportError:
        return False
    tiny = Path(ic.REPO_ROOT / "third_party" / "mlperf-tiny")
    return (tiny / ic.MODELS["int8"]).exists() and (
        ic.REPO_ROOT / "data" / "cifar-10-batches-py" / "test_batch").exists()


@pytest.mark.skipif(not _tiny_available(), reason="needs tensorflow, mlperf-tiny and CIFAR-10")
def test_int32_path_reproduces_tflite_bit_for_bit():
    tiny = ic.REPO_ROOT / "third_party" / "mlperf-tiny"
    x, _ = ic.load_cifar10_test(ic.REPO_ROOT / "data" / "cifar-10-batches-py")
    x = (x[:8].astype(np.int64) - 128).astype(np.int8)
    g = tfl.load_tflite(tiny / ic.MODELS["int8"])
    logits, _ = tfl.run_int8(g, x, ic.int_gemm("int32"))
    _, ref = ic.tflite_run(tiny / ic.MODELS["int8"], x, reference_kernels=True,
                           logits_tensor=g.op_output("FULLY_CONNECTED"))
    assert np.array_equal(logits, ref)
