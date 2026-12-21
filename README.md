# modelpnt-dinov3

Experimental 512-pixel TRELLIS.2 conditioning encoder. Obtain authorized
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
