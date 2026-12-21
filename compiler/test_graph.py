"""Exercise the actual encoder API without licensed weights.

Use one or 24 randomly initialized transformer blocks. This is a graph compatibility
test only. Its results cannot be used as throughput or quality evidence.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import adapter
from build import build
from profiles import Profile

MODEL = "synthetic-one-layer-fixture"
REVISION = "fixture-v1"
depth = 1
convert = adapter.convert


def load(root, profile):
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
    config = DINOv3ViTConfig(hidden_size=1024, num_attention_heads=16,
                             num_hidden_layers=depth, intermediate_size=4096,
                             patch_size=16, num_register_tokens=4, image_size=512)
    return adapter.features(DINOv3ViTModel(config), profile)


if __name__ == "__main__":
    import argparse
    import contextlib
    import json
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, choices=(1, 24), default=1)
    parser.add_argument("--batch", type=int, choices=(1, 2, 4, 8, 16, 32))
    parser.add_argument("--level", type=int, choices=range(6), default=2)
    parser.add_argument("--precision", choices=("fp16", "bf16", "fp32"), default="fp16")
    args = parser.parse_args()
    depth = args.depth
    MODEL = f"synthetic-{depth}-layer-fixture"
    for batch in ([args.batch] if args.batch else (1, 2)):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = Profile(batch=batch, level=args.level, precision=args.precision)
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    result = build(sys.modules[__name__], root, root, profile)
            finally:
                for path in root.glob("*/report.json"):
                    report = json.loads(path.read_bytes())
                    row = dict(fixture=MODEL, batch=batch, precision=args.precision,
                               level=args.level, state=report["state"])
                    for name in ("onnx", "trt"):
                        stats = report.get(name, {})
                        row[name] = {k: stats[k] for k in ("state", "failed_at", "error") if k in stats}
                        if stats.get("parity"):
                            row[name]["max_l2"] = max(v["relative_l2_max"] for v in stats["parity"])
                    print(json.dumps(row), flush=True)
            if result["state"] != "pass":
                raise ValueError("encoder graph probe failed")
