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

import os
from pathlib import Path
from PIL import Image
import torch
import torchvision.transforms as tf
from utils.loss_utils import ssim
from lpips import LPIPS
from tqdm import tqdm
from argparse import ArgumentParser

def readImages(renders_dir, gt_dir):
    renders = []
    gts = []
    image_names = []
    for fname in os.listdir(renders_dir):
        render = Image.open(renders_dir / fname)
        gt = Image.open(gt_dir / fname)
        renders.append(tf.to_tensor(render).unsqueeze(0)[:, :3, :, :].cuda())
        gts.append(tf.to_tensor(gt).unsqueeze(0)[:, :3, :, :].cuda())
        image_names.append(fname)
    return renders, gts, image_names

def evaluate_depth_maps(depth_dir, gt_depth_dir):
    """
    Evaluate depth maps against ground truth depth maps.
    """
    depth_errors = []
    for fname in os.listdir(depth_dir):
        depth_map = torch.load(depth_dir / fname)
        gt_depth_map = torch.load(gt_depth_dir / fname)
        error = torch.abs(depth_map - gt_depth_map).mean().item()
        depth_errors.append(error)
    return torch.tensor(depth_errors).mean().item()

def evaluate(model_paths):
    """
    Evaluate the model using SSIM, LPIPS, and depth map errors.
    """
    lpips_fn = LPIPS(net='vgg').cuda()
    full_dict = {}
    per_view_dict = {}
    full_dict_polytopeonly = {}
    per_view_dict_polytopeonly = {}
    print("")

    for scene_dir in model_paths:
        try:
            renders_dir = Path(scene_dir) / "renders"
            gt_dir = Path(scene_dir) / "gt"
            depth_dir = Path(scene_dir) / "depth_maps"
            gt_depth_dir = Path(scene_dir) / "gt_depth_maps"

            renders, gts, image_names = readImages(renders_dir, gt_dir)

            ssim_vals = []
            lpips_vals = []
            for render, gt in tqdm(zip(renders, gts), desc="Evaluating images", total=len(renders)):
                ssim_vals.append(ssim(render, gt).item())
                lpips_vals.append(lpips_fn(render, gt).item())

            depth_error = evaluate_depth_maps(depth_dir, gt_depth_dir)

            print(f"Scene: {scene_dir}")
            print(f"  SSIM: {torch.tensor(ssim_vals).mean().item():.4f}")
            print(f"  LPIPS: {torch.tensor(lpips_vals).mean().item():.4f}")
            print(f"  Depth Error: {depth_error:.4f}")

            full_dict[scene_dir] = {
                "SSIM": torch.tensor(ssim_vals).mean().item(),
                "LPIPS": torch.tensor(lpips_vals).mean().item(),
                "Depth Error": depth_error
            }
        except Exception as e:
            print(f"Unable to compute metrics for model {scene_dir}: {e}")

if __name__ == "__main__":
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    # Set up command line argument parser
    parser = ArgumentParser(description="Evaluation script parameters")
    parser.add_argument('--model_paths', '-m', required=True, nargs="+", type=str, default=[])
    args = parser.parse_args()
    evaluate(args.model_paths)
