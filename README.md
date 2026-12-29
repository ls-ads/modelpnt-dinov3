# modelpnt-dinov3

Experimental 512- and 1024-pixel TRELLIS.2 conditioning encoder. Obtain authorized
[ViT-L/16 weights](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
at the revision in compiler/model.json. Supply config.json and
model.safetensors. Inputs are normalized RGB tensors. Contract tests alone
do not validate a gated checkpoint.

The compiler contains no weights or generated engines. Review the upstream
terms and adapter before running. Keep inputs and generated artifacts private.

## Rebuild

Use Linux x86-64, Python 3.12.11 and an NVIDIA driver compatible with CUDA
12.4. Install in a fresh virtual environment. Direct dependencies are pinned,
transitive dependencies can vary.

```sh
uv pip install --index-strategy unsafe-best-match --index https://download.pytorch.org/whl/cu124 --index https://pypi.nvidia.com -r compiler/requirements.txt
cd compiler
python -B -m unittest discover
# Supply the authorized snapshot at /tmp/checkpoint first.
python build.py --weights /tmp/checkpoint --out /tmp/private-build --precision fp16 --batch 1 --level 3
```

The default device is A100 SM80. To target another device, rebuild there
with the GPU name token and compute capability (e.g. --gpu L4 --sm 89).
Select --precision fp32, fp16 or bf16 and --batch 1, 2, 4, 8, 16 or 32
subject to available memory. --workspace-mib controls TensorRT workspace.
Unvalidated combinations are experiments. Do not reuse plans on other devices.

Both runtimes must pass two synthetic examples, minimum item cosine 0.999 and
maximum relative L2 0.02. The report contains compiler versions, input profile,
source and artifact hashes, build time, and median CUDA time after three
warmups. These checks do not certify mesh quality or throughput of the pipeline.
A failed report must never be deployed.

## Graph compatibility

From compiler/ run `python -B test_graph.py --depth 24 --batch 1 --precision fp16 --level 3`
to exercise a full-depth randomly initialized encoder. Omit the arguments
for a one-layer smoke test at batches one and two. The temporary directory
and generated engines are discarded. This fixture can pass while a trained
checkpoint fails conversion, so always test the authorized weights with
build.py before using a profile.

## A100 checkpoint test

The [trained encoder run](results/a100.json) used the pinned checkpoint,
a 512 × 512 generated tensor and its horizontal flip. Median warm batch-one
times over 15 samples were 74.03 ms for the FP32 PyTorch math reference,
31.93 ms for ONNX Runtime CUDA and 16.87 ms for TensorRT. The largest
relative L2 differences were 0.056% and 0.124% respectively. These are
component checks on generated inputs. Image-conditioned mesh equivalence
and speed relative to an optimized PyTorch implementation remain unverified.

Full FP16 failed the output check before export. Full BF16 hit an exporter
error involving ComplexDouble. With FP16 projections, enabling global
TensorRT FP16 still failed validation. The current adapter casts the linear
projections only and preserves FP32 normalization, patch convolution and
residual additions. Strong typing keeps TensorRT from overriding the graph
precision. Use the level-three FP16 example above to reproduce this profile.

## Tensor batches

The [six-size sweep](results/batches.json) used the same checkpoint with
the [modelpnt encodergrid action](https://github.com/ls-ads/modelpnt/tree/13f5fce/tools/colab_compile)
and 4096 MiB workspace. Both backends passed sizes 1, 2, 4, 8 and 16.
TensorRT reached 69.44 inputs/s at 16. At 32, ONNX Runtime passed at
44.15 inputs/s and TensorRT 10.9 reported builder error 10, unable to
find an implementation for a graph node. The sweep correctly returned
a failure. Each size uses its own matched PyTorch reference. These tests
do not establish cross-batch equivalence for a given image.

A [second batch-32 build](results/batch32.json) passed both runtimes with
a 12288 MiB workspace. TensorRT reached 69.73 inputs/s, a 0.4% gain over
batch 16 with 4096 MiB. The two runs differ in both batch and workspace.
Use batch 16 when the smaller workspace or shorter latency matters.

```sh
python build.py --weights /tmp/checkpoint --out /tmp/wide --precision fp16 --batch 32 --level 3 --workspace-mib 12288
```

## Foreground photo grid

Set `--image-size 512` (default) or `--image-size 1024` in build.py.
The profile includes resolution in the artifact identity. The encoder
returns 1029 or 4101 tokens respectively, each of width 1024.

For the [two-photo benchmark](results/photo-grid.json), run the modelpnt
nativephoto mask action at 512 and crop1024 mask action at 1024. Both
start with the same full-size originals. Then run photos512 and photos1024
using this repository. Equivalent encoder commands from compiler/ are

```sh
for size in 512 1024; do
  work=/content/modelpnt-compile/reference
  if [ "$size" = 1024 ]; then work=/content/modelpnt-compile/reference1024; fi
  out=$(mktemp -d)
  for batch in 1 2; do
    python photo_grid.py /tmp/checkpoint "$out" "$work/crops.safetensors" "$size" "$batch" 3
  done
done
```

The table shows images per second on an A100-SXM4 40 GB. Timings are
medians of 15 warm measurements after three warmups. PyTorch uses FP32
math attention. The compiled profiles use FP16 linear projections,
FP32 residuals and normalization, and TensorRT builder level 3.

| Pixels | Batch | PyTorch | ONNX Runtime | TensorRT |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 13.455 | 31.089 | 59.434 |
| 512 | 2 | 14.370 | 38.312 | 63.657 |
| 1024 | 1 | 2.280 | 4.096 | 6.237 |
| 1024 | 2 | 2.289 | 4.101 | 6.247 |

Reversing the batch and restoring original order gave identical tensors
in all three backends. The maximum per-photo relative L2 difference from
the matched PyTorch reference was 0.051% for ONNX Runtime and 0.257%
for TensorRT, rounded up. The report also measures changes against the
same backend's single-photo outputs. Comparison reductions use FP64
outside the timed section. These results cover the encoder alone.

### Reduced-precision attention

With the trained checkpoint, add `--attention fp16 --precision fp16`
to build.py or append `fp16` after the builder level in the photo_grid.py
commands. Use a fresh output folder. The modelpnt actions are mha512
and mha1024. The original attention mode stays the default.

After the rotary transform, the attention core takes FP16 queries, keys
and values, then returns FP32 features. TensorRT parses standard ONNX.
ONNX Runtime gets a separate graph with one MultiHeadAttention node per
layer. The builder checks the count and rejects mismatches.

[Measurements](results/attention-photos.json) use the same native
crops and A100 protocol as the projection-only experiment above.
Speedup compares each runtime with its own projection-only result.

| Pixels | Batch | ORT images/s | ORT speedup | TRT images/s | TRT speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 49.40 | 1.59× | 127.42 | 2.14× |
| 512 | 2 | 78.04 | 2.04× | 149.34 | 2.35× |
| 1024 | 1 | 19.47 | 4.75× | 37.69 | 6.04× |
| 1024 | 2 | 19.38 | 4.73× | 40.11 | 6.42× |

All four variants passed both photo orders with 24 fused ONNX Runtime
attention nodes. Maximum per-image relative L2 was 0.055% for ONNX Runtime
and 0.354% for TensorRT, rounded up. Faster attention increased the maximum
feature difference for both runtimes. These timings measure encoder
execution only. Validate downstream geometry before selecting a variant.

### Batch width sweep

Use modelpnt width512 and width1024 to reproduce the [batch measurements](results/attention-widths.json).
Each builds new FP16 projection and attention profiles at level 3 on
one A100-SXM4 40 GB. Run photo_grid.py as above in increasing order
from batch one, with the attention argument fp16. Use a fresh folder
per resolution. The two input crops alternate, then the order reverses.
Every repeated pair within one output must be identical. The program
checks each backend against its own single-photo run and against serial
PyTorch. Batch 32 uses 12288 MiB of builder workspace, all others 4096.

| Pixels | Batch | PyTorch math images/s | ONNX Runtime images/s | TensorRT images/s |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 13.460 | 60.856 | 126.350 |
| 512 | 2 | 14.383 | 78.669 | 150.240 |
| 512 | 4 | 15.261 | 90.565 | 212.933 |
| 512 | 8 | 16.048 | 88.721 | 223.591 |
| 512 | 16 | 16.138 | 93.642 | 227.484 |
| 512 | 32 | 16.503 | 97.017 | 232.125 |
| 1024 | 1 | 2.285 | 19.610 | 38.195 |
| 1024 | 2 | 2.294 | 19.379 | 39.779 |
| 1024 | 4 | 2.301 | 20.388 | 40.707 |
| 1024 | 8 | 2.341 | 21.046 | 41.022 |

Order changes introduced zero additional error. Against PyTorch, the
maximum relative L2 was below 0.055% for ONNX Runtime and 0.354% for
TensorRT. These checks use two distinct photos. Larger batches do not
increase the diversity of this quality sample. At 512, TensorRT batch
eight delivered 96% of the batch-32 throughput in about one quarter of
the batch latency. At 1024, batch two delivered 97% of the batch-eight
throughput. The grid ends at batch eight for 1024 because the reference
attention matrix grows quadratically with token count. No larger-batch
failure or throughput ceiling was established.
