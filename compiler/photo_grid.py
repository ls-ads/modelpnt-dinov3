"""Compare fixed encoder shapes on two trusted foreground crops."""
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import torch
from safetensors.torch import load_file, save_file

import adapter
from build import build
from engines import compare
from profiles import Profile


def samples(crops, profile):
    n = profile.image_size
    if crops.shape != (2, 3, n, n) or crops.dtype != torch.float32 or not torch.isfinite(crops).all():
        raise ValueError("invalid two-photo crop tensor")
    if torch.equal(crops[0], crops[1]):
        raise ValueError("need distinct photos")
    if profile.batch == 1:
        return [(x.contiguous(),) for x in crops.split(1)]
    pair = crops.repeat(profile.batch//2, 1, 1, 1)
    return [(pair.contiguous(),), (pair.flip(0).contiguous(),)]


def ordered(outputs, profile):
    if len(outputs) != 2 or any(x.shape != (profile.batch, profile.tokens, 1024) for x in outputs):
        raise ValueError("unexpected feature shapes")
    if profile.batch == 1:
        return torch.cat(outputs), 0.
    # Repeated crops exercise scheduling and memory. Check every matched
    # slot, retaining one pair only after proving identical copies.
    for result in outputs:
        for pair in result.split(2):
            if not torch.equal(pair, result[:2]):
                raise ValueError("inconsistent repeated features")
    delta = compare(torch, outputs[1].flip(0), outputs[0])["relative_l2_max"]
    return outputs[0][:2], delta


def run(weights, folder, crops, size, batch, level, attention="standard"):
    workspace = 12288 if batch == 32 else 4096
    profile = Profile(image_size=size, batch=batch, level=level, precision="fp16", attention=attention,
                      workspace_mib=workspace)
    photos = load_file(str(crops))["native"]
    cases = samples(photos, profile)
    outputs = {}

    def capture(backend, values):
        outputs[backend] = [x.detach().float().cpu().clone() for x in values]

    with redirect_stdout(sys.stderr):
        report = build(adapter, weights, folder, profile, cases=cases, capture=capture)
    result = dict(batch=batch, size=size, tokens=profile.tokens, state=report["state"])
    result.update(attention=attention, fused_ort_layers=report.get("attention_layers", 0))
    vectors = {}
    for key in ("native", "onnx", "trt"):
        features, order_error = ordered(outputs[key], profile)
        if order_error > .02:
            raise ValueError("order error")
        vectors[key] = features.contiguous()
        scores = [compare(torch, y, x) for y,x in zip(features.split(1), vectors["native"].split(1), strict=True)]
        result[key] = dict(ms=report[key]["cuda_median_ms"], images_s=report[key]["items_per_second"],
                           order_l2=order_error, photo_l2=[v["relative_l2_max"] for v in scores],
                           cosine=[v["cosine_min"] for v in scores])
    result["workspace_mib"] = workspace
    if batch >= 2:
        single = load_file(str(folder/"photos-1.safetensors"))
        for key in vectors:
            result[key]["batch_l2"] = compare(torch, vectors[key], single[key])["relative_l2_max"]
            result[key]["serial_l2"] = compare(torch, vectors[key], single["native"])["relative_l2_max"]
            if max(result[key]["serial_l2"], result[key]["batch_l2"]) > .02:
                raise ValueError("single-item reference drift")
    save_file(vectors, str(folder/f"photos-{batch}.safetensors"))
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]), *map(int, sys.argv[4:7]), *sys.argv[7:])
