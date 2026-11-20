# MLPerf Tiny image classification on the MEISSA datapath

ResNet-8 on CIFAR-10, the image classification task of MLPerf Tiny (closed
division, quality target 85% top-1), with every matrix multiply done the way
the Atalla systolic array does it. Produced by `tools/mlperf_tiny_ic.py`; the
table is `mlperf-tiny-resnet8.csv` next to this note.

## What was run

- **Models:** the official MLPerf Tiny reference models, unchanged
  (`pretrainedResnet_quant.tflite`, INT8, sha256 `3c002613d1b2…`;
  `pretrainedResnet.tflite`, FP32, `b5c0046d6e03…`; mlcommons/tiny `4addd0f`).
  INT8 weights per output channel, INT8 activations with a zero point, INT32
  bias: the same quantization every MLPerf Tiny submitter deploys.
- **Images:** the 200 official performance samples (`perf_samples_idxs.npy`,
  the set a submission is judged on) and the whole 10 000-image CIFAR-10 test
  set. One image is 0.5 points on the 200, 0.01 on the 10 000; the standard
  error of an 87% result on 10 000 images is about 0.3 points.
- **Metric:** top-1, argmax of the model output, as the reference scripts
  (`tflite_test.py`, `eval_functions_eembc.py`) compute it.
- **References:** the INT8 model run by TensorFlow Lite 2.14 itself, with its
  reference kernels and with its default kernels (XNNPACK), and the FP32 model.
- **Atalla INT8 rows:** the INT8 model's weights and activations, each GEMM
  as the array computes it (exact INT8 products, exact integer sums over 32
  terms), then one of the array's output paths. Everything that is not a GEMM
  (requantize, residual add, average pool) uses TFLite's own fixed-point
  arithmetic (`tools/tflite_int8.py`), or FP32 on the vector core where the
  array hands over a float.
- **Atalla float rows:** the FP32 model with weights and activations rounded
  to BF16, FP16 or E5M2, exact products, the FP32 adder tree and the format's
  reducer.
- **Checks:** the vectorized model was run against the cycle model
  (`SystolicArrayMEISSA`) on five performance samples, every tile, every
  output path measured: 0 mismatches in 3.0 million values.

## Results

| Configuration | Lanes | Top-1, 200 perf samples | Top-1, 10 000 | Target 85% | Same prediction as TFLite INT8 | Logits bit-identical |
|---|---|---|---|---|---|---|
| TFLite FP32 model | – | 87.0 | 87.19 | pass | – | – |
| TFLite INT8 model, reference kernels | – | 87.5 | 87.07 | pass | 100% | 100% |
| TFLite INT8 model, default kernels (XNNPACK) | – | 87.0 | 86.97 | pass | 97.97% | – |
| **Atalla INT8, int32 out** | 32 | **87.5** | **87.07** | pass | **100%** | **100%** |
| Atalla INT8, FP16 reducer, FP16 K-accumulate | 16 | 86.5 | 86.90 | pass | 97.69% | 18.9% |
| Atalla INT8, FP16 reducer, FP32 K-accumulate | 16 | 86.0 | 86.96 | pass | 97.75% | 20.3% |
| Atalla INT8, BF16 reducer, BF16 K-accumulate | 16 | 88.0 | 86.21 | pass | 95.59% | 10.2% |
| Atalla INT8, BF16 reducer, FP32 K-accumulate | 16 | 87.0 | 86.66 | pass | 96.60% | 13.9% |
| Atalla BF16 (FP32 model), FP32 K-accumulate | 16 | 87.0 | 87.08 | pass | – | – |
| Atalla BF16, BF16 K-accumulate | 16 | 87.0 | 87.05 | pass | – | – |
| Atalla FP16, FP32 K-accumulate | 16 | 87.5 | 87.16 | pass | – | – |
| Atalla FP16, FP16 K-accumulate | 16 | 87.5 | 87.15 | pass | – | – |
| Atalla E5M2, FP32 K-accumulate | 16 | 75.5 | 71.37 | **fail** | – | – |

"Same prediction" and "logits bit-identical" are against the TFLite reference
kernels over the 10 000 images (100 000 logits). One logit LSB is 0.172.

Array cost per inference, single stream (every image reloads every weight
tile): 12.50 M MACs over 84 weight tiles, 24 929 array cycles for the int32
and float paths and 25 002 with the converter stage in front of the reducer,
i.e. 49% of the 1024 multipliers busy. This is the array alone -- weight
loads, streaming and drain; no DMA, scratchpad or vector-core time.

## What it says

1. **The INT8 datapath is exact.** With 32-bit output lanes the array
   reproduces TensorFlow Lite's reference INT8 arithmetic bit for bit on all
   10 000 images: same 100 000 logits, same 87.07%. Anything an MLPerf Tiny
   submitter reports for this model with "INT8, TFLite semantics" is directly
   comparable. Note that TFLite's own default kernels (XNNPACK) are *not* bit
   exact with its reference kernels: 2% of predictions differ and the accuracy
   moves by 0.1 point. Our int32 path matches the reference kernels.
2. **The 16-bit lane paths cost accuracy.** Rounding each 32-term pass to FP16
   loses 0.1-0.2 points on 10 000 images (86.90-86.96%) and changes 2.3% of
   predictions; the BF16 reducer loses 0.4-0.9 points (86.21-86.66%) and
   changes 3.4-4.4%. All of them still clear the 85% target. If INT8 must go
   through 16-bit lanes, the FP16 reducer is the one to use, and accumulating
   K tiles in FP32 rather than FP16 buys nothing here (the model has at most
   18 K tiles and the sums are small).
3. **BF16 and FP16 are as good as FP32 on this model** (87.05-87.16% vs 87.19%,
   within noise), so the INT8 model's 87.07% is the quantization's cost, not
   the array's. E5M2 (3 fraction bits) is far below the target.
4. **Utilization is limited by the model, not the array:** the first stack
   has 16 output channels (half the columns idle) and K = 27 or 144 (padded to
   32 or 160).

## Reproducing

```bash
git clone --depth 1 https://github.com/mlcommons/tiny.git third_party/mlperf-tiny
curl -L https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz | tar xz -C data
pip install tensorflow-cpu==2.14.1 "numpy<2"      # python 3.11
tools/mlperf_tiny_ic.py                            # ~20 min with --jobs 8
```

Writes `logs/mlperf_tiny/resnet8_cifar10.{csv,json}` and the per-row
predictions in `resnet8_cifar10_preds.npz`. `pytest tests/tools/test_mlperf_tiny_ic.py`
covers the TFLite arithmetic, the convolution lowering, and the vectorized
model against the cycle model.
