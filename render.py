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

import torch
import json
from pathlib import Path
from scene import Scene
import os
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from inference import restore_state, predict, residual_stats
from enhanced_gaussian_model import EnhancedGaussianModel


def render_set(model_path, name, iteration, views, gaussians, pipeline, background, refinement, save_distances=False):
    """
    Render a set of views and save the results, including per-Gaussian distances.
    """
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")
    depth_path = os.path.join(model_path, name, "ours_{}".format(iteration), "radial_distances")

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)
    if save_distances:
        makedirs(depth_path, exist_ok=True)
    names = {f"{i:05d}.png": v.image_name for i, v in enumerate(views)}
    manifest = Path(render_path).parent / "views.json"
    if manifest.exists() and json.loads(manifest.read_text()) != names:
        raise ValueError("View list changed. Use a fresh output directory.")
    manifest.write_text(json.dumps(names, indent=2))

    paired = {}
    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        rendering_pkg = render(view, gaussians, pipeline, background)

        rendering = predict(refinement, rendering_pkg["render"])
        depth_map = rendering_pkg["depth_map"]
        gt = view.original_image[0:3, :, :]
        if refinement is not None:
            paired[view.image_name] = residual_stats(rendering_pkg["render"], rendering, gt)

        torchvision.utils.save_image(rendering, os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
        torchvision.utils.save_image(gt, os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))
        if save_distances:
            torch.save(depth_map, os.path.join(depth_path, '{0:05d}'.format(idx) + ".pt"))
    if paired:
        (manifest.parent / "float_pairs.json").write_text(
            json.dumps(paired, indent=2, allow_nan=False))


def render_sets(dataset: ModelParams, iteration: int, pipeline: PipelineParams, skip_train: bool, skip_test: bool, save_distances=False):
    """
    Render training and testing sets based on the given dataset and pipeline.
    """
    with torch.no_grad():
        gaussians = EnhancedGaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

        refinement = restore_state(scene, dataset.model_path, scene.loaded_iter)
        bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        if not skip_train:
            render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline,
                       background, refinement, save_distances)

        if not skip_test:
            render_set(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), gaussians, pipeline,
                       background, refinement, save_distances)


if __name__ == "__main__":
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int, help="Iteration to load the model from")
    parser.add_argument("--skip_train", action="store_true", help="Skip rendering the training set")
    parser.add_argument("--skip_test", action="store_true", help="Skip rendering the testing set")
    parser.add_argument("--quiet", action="store_true", help="Suppress output messages")
    parser.add_argument("--save_distances", action="store_true")
    args = get_combined_args(parser)

    print("Rendering " + args.model_path)

    safe_state(args.quiet)

    render_sets(model.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test, args.save_distances)
