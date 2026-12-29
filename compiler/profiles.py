"""Explicit local builds. Hardware and compiler options are part of artifact identity."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as src:
        for piece in iter(lambda: src.read(4 << 20), b""):
            h.update(piece)
    return h.hexdigest()


@dataclass(frozen=True)
class Profile:
    batch: int = 1
    precision: str = "fp16"
    gpu: str = "A100"
    sm: int = 80
    level: int = 5
    workspace_mib: int = 4096
    repeats: int = 15
    image_size: int = 512
    attention: str = "standard"

    @property
    def tokens(self):
        return 5 + (self.image_size//16)**2

    def __post_init__(self):
        if self.attention not in ("standard", "fp16") or (self.attention == "fp16" and self.precision != "fp16"):
            raise ValueError("FP16 attention requires FP16 projections")
        if type(self.image_size) is not int or self.image_size not in (512, 1024):
            raise ValueError("expected a 512 or 1024 square image")
        if self.precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("unsupported precision")
        if self.batch not in (1, 2, 4, 8, 16, 32):
            raise ValueError("unsupported tensor batch")
        if not 0 <= self.level <= 5 or not 256 <= self.workspace_mib <= 32768:
            raise ValueError("builder limits")
        if not self.gpu.strip() or self.sm < 70 or not 3 <= self.repeats <= 1000:
            raise ValueError("device or repetitions")
        if self.precision == "bf16" and self.sm < 80:
            raise ValueError("BF16 requires Ampere or newer")

    def verify(self, name, major, minor):
        if self.gpu not in name.replace("-", " ").split() or 10*major+minor != self.sm:
            raise ValueError("wrong GPU for this profile")

    def identity(self, facts):
        data = json.dumps([asdict(self), facts], sort_keys=True, allow_nan=False)
        return hashlib.sha256(data.encode()).hexdigest()


def verify_file(path, expected):
    if len(expected) != 64 or digest(path) != expected:
        raise ValueError("unexpected artifact digest")
    return path
