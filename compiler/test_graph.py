"""Exercise the actual encoder API without licensed weights.

Use one randomly initialized transformer block. This is a graph compatibility
test only. Its results cannot be used as throughput or quality evidence.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import adapter
from build import build
from profiles import Profile

MODEL = "synthetic-one-layer-fixture"
REVISION = "fixture-v1"
convert = adapter.convert


def load(root, profile):
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
    config = DINOv3ViTConfig(hidden_size=1024, num_attention_heads=16,
                             num_hidden_layers=1, intermediate_size=4096,
                             patch_size=16, num_register_tokens=4, image_size=512)
    return adapter.features(DINOv3ViTModel(config), profile)


if __name__ == "__main__":
    import sys
    with TemporaryDirectory() as tmp:
        for batch in (1, 2):
            result = build(sys.modules[__name__], Path(tmp), Path(tmp), Profile(batch=batch, level=2))
            if result["state"] != "pass":
                raise ValueError("encoder graph probe failed")
