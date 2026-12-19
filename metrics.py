#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import argparse
import json
from pathlib import Path


def pairs(root):
    predicted = {p.name for p in (root / "renders").glob("*.png")}
    targets = {p.name for p in (root / "gt").glob("*.png")}
    if not predicted or predicted != targets:
        raise ValueError(f"Empty or mismatched PNG sets in {root}")
    manifest = root / "views.json"
    if manifest.exists() and predicted != set(json.loads(manifest.read_text())):
        raise ValueError(f"PNG files differ from the view manifest in {root}")
    return sorted(predicted)


def average(rows):
    if not rows:
        raise ValueError("No scores")
    return {k: sum(row[k] for row in rows) / len(rows) for k in ("PSNR", "SSIM", "LPIPS")}


def evaluate(root, model, device):
    import torch
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    from utils.loss_utils import ssim
    from inference import perceptual

    def read(path):
        with Image.open(path) as im:
            return to_tensor(im.convert("RGB")).to(device)

    scores = {}
    with torch.no_grad():
        for name in pairs(root):
            x, y = read(root / "renders" / name), read(root / "gt" / name)
            if x.shape != y.shape:
                raise ValueError(f"Dimension mismatch for {name}")
            error = (x - y).square().mean().clamp_min(1e-12)
            scores[name] = dict(PSNR=(-10 * error.log10()).item(),
                                SSIM=ssim(x, y).item(), LPIPS=perceptual(model, x, y).item())
    result = average(list(scores.values()))
    for filename, data in [("per_view.json", scores), ("results.json", result)]:
        (root / filename).write_text(json.dumps(data, indent=2, allow_nan=False))
    print(root, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model_paths", type=Path, nargs="+", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    import lpips
    metric = lpips.LPIPS(net="alex").to(args.device).eval()
    for directory in args.model_paths:
        evaluate(directory, metric, args.device)
