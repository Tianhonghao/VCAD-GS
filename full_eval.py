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
import subprocess
import sys
from metrics import average

SCENES = {
    "mipnerf360": {**dict.fromkeys("bicycle flowers garden stump treehill".split(), "images_4"),
                   **dict.fromkeys("room counter kitchen bonsai".split(), "images_2")},
    "deepblending": dict.fromkeys(["drjohnson", "playroom"], "images"),
    "tanksandtemples": dict.fromkeys(["truck", "train"], "images"),
}
NEAR = ["--detect_near_objects"]
REFINE = ["--use_refinement_net"]
APP = ["--use_neural_appearance"]
PRESETS = {
    "baseline": [], "reference": NEAR + REFINE + APP,
    "no_appearance": NEAR + REFINE, "no_refinement": NEAR + APP,
    "no_penalty": NEAR + APP + REFINE + ["--near_depth_smooth_weight", "0"],
    "no_boost": NEAR + APP + REFINE + ["--near_grad_boost", "1"],
    "routed": NEAR + REFINE + APP + ["--aux_mode", "routed"],
    "preclip": NEAR + REFINE + APP + ["--aux_mode", "preclip"],
    "decoder": NEAR + REFINE + APP + ["--decode_rgb"],
}


def commands(source, images, dest, preset, step):
    output = dest / "test" / f"ours_{step}"
    return [
        [sys.executable, "train.py", "-s", str(source), "-i", images, "-m", str(dest),
         "--eval", "--iterations", str(step), "--test_iterations", str(step),
         "--save_iterations", str(step)] + PRESETS[preset],
        [sys.executable, "render.py", "-m", str(dest), "--iteration", str(step), "--skip_train"],
        [sys.executable, "metrics.py", "-m", str(output)],
    ]


def main():
    p = argparse.ArgumentParser()
    for key, alias in zip(SCENES, ["-m360", "-db", "-tat"]):
        p.add_argument("--" + key, alias, type=Path)
    p.add_argument("--preset", choices=PRESETS, default="reference")
    p.add_argument("--output_path", type=Path, default=Path("eval"))
    p.add_argument("--iterations", type=int, default=40000)
    p.add_argument("--scenes", nargs="+")
    p.add_argument("--dry-run", action="store_true")
    for stage in ("training", "rendering", "metrics"):
        p.add_argument("--skip_" + stage, action="store_true")
    a = p.parse_args()
    jobs = [(k, n, im) for k, group in SCENES.items() if getattr(a, k)
            for n, im in group.items() if not a.scenes or n in a.scenes]
    if not jobs or a.iterations < 1 or set(a.scenes or []) - {n for _, n, _ in jobs}:
        p.error("Specify dataset roots, matching scene names and a positive iteration count")
    base = a.output_path.resolve() / a.preset
    results = {}
    for key, name, images in jobs:
        src = getattr(a, key).resolve() / name
        dest = base / key / name
        if not a.dry_run:
            if not a.skip_training and dest.exists():
                raise FileExistsError(f"Choose a fresh --output_path for {dest}")
            if not (a.skip_training and a.skip_rendering):
                for folder in (src / images, src / "sparse" / "0"):
                    if not folder.is_dir():
                        raise FileNotFoundError(folder)
        cmds = commands(src, images, dest, a.preset, a.iterations)
        for skip, cmd in zip([a.skip_training, a.skip_rendering, a.skip_metrics], cmds):
            if not skip:
                print(json.dumps(cmd), flush=True)
                if not a.dry_run:
                    subprocess.run(cmd, check=True, cwd=Path(__file__).resolve().parent)
        if not a.skip_metrics and not a.dry_run:
            folder = Path(cmds[-1][-1])
            results.setdefault(key, {})[name] = json.loads((folder / "results.json").read_text())
    if results:
        summary = {k: {"scenes": group, "mean": average(list(group.values()))}
                   for k, group in results.items()}
        path = base / f"summary_{a.iterations}.json"
        path.write_text(json.dumps(summary, indent=2, allow_nan=False))
        print(path)


if __name__ == "__main__":
    main()
