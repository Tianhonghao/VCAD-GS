"""Check three matching full_eval.py runs using only the Python standard library. Standard library only."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

MODES = ("baseline", "reference", "decoder")
METRICS = ("PSNR", "SSIM", "LPIPS")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(record):
    views = record["views"]
    require(len(views) == record["test_count"] > 0, "Invalid test set size")
    require(len(set(views.values())) == len(views), "Duplicate view names")
    require(views.keys() == record["gt_sha256"].keys(), "Missing reference hashes")
    print(record["scene"], record["iterations"], "steps,", len(views), "test views")
    print("preset          PSNR     SSIM    LPIPS")
    for mode in MODES:
        run = record["runs"][mode]
        rows = run["views"]
        require(rows.keys() == views.keys(), mode + ": view set differs")
        scores = []
        for metric in METRICS:
            values = [row[metric] for row in rows.values()]
            require(all(map(math.isfinite, values)), mode + ": nonfinite " + metric)
            actual = mean(values)
            require(math.isclose(actual, run["metrics"][metric], abs_tol=1e-7),
                    mode + ": inconsistent mean for " + metric)
            scores.append(actual)
        print(f"{mode:<12} {scores[0]:7.3f}  {scores[1]:7.4f}  {scores[2]:7.4f}")


def collect(root, dataset, scene, steps):
    record = dict(scene=scene, iterations=steps, runs={})
    common = None
    for mode in MODES:
        folder = root / mode / dataset / scene
        cfg = read(folder / "run.json")
        opt = cfg["optimization"]
        require(opt["iterations"] == steps, mode + ": unexpected training length")
        for key in ("detect_near_objects", "use_neural_appearance", "use_refinement_net", "decode_rgb"):
            enabled = mode == "decoder" if key == "decode_rgb" else mode != "baseline"
            require(opt[key] == enabled, mode + ": wrong " + key)
        train = {v[0] for v in cfg["train"]}
        test = {v[0] for v in cfg["test"]}
        require(train and test and train.isdisjoint(test), mode + ": empty or overlapping splits")
        require(len(test) == len(cfg["test"]), mode + ": duplicate test views")
        out = folder / "test" / f"ours_{steps}"
        views = read(out / "views.json")
        require(set(views.values()) == test, mode + ": wrong held-out views")
        for sub in ("gt", "renders"):
            files = {p.name for p in (out / sub).glob("*.png") if p.is_file() and p.stat().st_size}
            require(files == views.keys(), mode + ": incomplete " + sub)
        hashes = {n: hashlib.sha256((out / "gt" / n).read_bytes()).hexdigest() for n in views}
        signature = cfg["train"], cfg["test"], cfg["seed"], views, hashes
        if common is None:
            common = signature
            record.update(views=views, gt_sha256=hashes, test_count=len(test))
        require(common == signature, mode + ": different split, seed, dimensions or reference images")
        record["runs"][mode] = dict(views=read(out / "per_view.json"), metrics=read(out / "results.json"))
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Output root containing all three presets")
    parser.add_argument("--dataset", default="tanksandtemples")
    parser.add_argument("--scene", default="truck")
    parser.add_argument("--steps", type=int, default=1200)
    args = parser.parse_args()
    print("Checking local outputs in", args.root)
    verify(collect(args.root, args.dataset, args.scene, args.steps))
