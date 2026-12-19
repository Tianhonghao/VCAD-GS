"""State shared by training, held-out validation and offline rendering."""
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
from networks import AppearanceMLP, RefinementUNet


@contextmanager
def validation_mode(net):
    if net is None:
        yield
        return
    previous = net.training
    try:
        net.eval()
        yield
    finally:
        net.train(previous)


def predict(net, image):
    with validation_mode(net):
        return image if net is None else net(image[None])[0]


def residual_stats(raw, refined, target):
    """Compute pre-quantization bounds for one view of a fixed scene."""
    if raw.shape != refined.shape or target.shape != raw.shape:
        raise ValueError("Unequal shapes")
    if not all(torch.isfinite(t).all() for t in (raw, refined, target)):
        raise ValueError("Nonfinite image")
    if target.min() < 0 or target.max() > 1 or refined.min() < 0 or refined.max() > 1:
        raise ValueError("Expected unit-range targets and outputs")
    c = raw.clamp(0, 1)
    err = (c - target).abs()
    lo, hi = (raw - .1).clamp(0, 1), (raw + .1).clamp(0, 1)
    if ((refined < lo - 1e-6) | (refined > hi + 1e-6)).any():
        raise ValueError("Output outside the feasible interval")
    gap = torch.maximum(lo - target, target - hi).clamp_min(0)
    return dict(raw_mse=err.square().mean().item(),
                refined_mse=(refined-target).square().mean().item(),
                B_tau=(err-.1).clamp_min(0).square().mean().item(),
                B_interval=gap.square().mean().item(),
                max_change=(refined-c).abs().max().item())


def perceptual(model, x, y):
    return model(x[None].clamp(0, 1), y[None].clamp(0, 1), normalize=True).mean()


def write_run(scene, dataset, opt, pipe, seed=0):
    def views(cameras):
        return sorted([[c.image_name, c.image_width, c.image_height] for c in cameras])
    info = dict(command=sys.argv, model=vars(dataset), optimization=vars(opt),
                pipeline=vars(pipe), torch=str(torch.__version__), cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), seed=seed,
                train=views(scene.getTrainCameras()), test=views(scene.getTestCameras()))
    (Path(scene.model_path) / "run.json").write_text(json.dumps(info, indent=2))


def state_path(root, step):
    return Path(root) / "point_cloud" / f"iteration_{step}" / "inference.pt"


def save_state(scene, step, net):
    g = scene.gaussians
    data = dict(step=step, degree=g.active_sh_degree, count=len(g.get_xyz),
                decode_rgb=g.decode_rgb, refinement=None if net is None else net.state_dict())
    if g.use_neural_appearance:
        data.update(embedding=g.get_appearance_embedding().detach(), mlp=g.appearance_mlp.state_dict())
    path = state_path(scene.model_path, step)
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def restore_state(scene, root, step):
    g = scene.gaussians
    path = state_path(root, step)
    if not path.exists():
        if (Path(root) / "run.json").exists():
            raise FileNotFoundError(path)
        print("Legacy PLY only. Rendering with spherical harmonics and no refinement.")
        return None
    device = g.get_xyz.device
    state = torch.load(path, map_location=device)
    if state["step"] != step or state["count"] != len(g.get_xyz):
        raise ValueError("Inference snapshot does not match the PLY")
    g.active_sh_degree = state["degree"]
    g.decode_rgb = state["decode_rgb"]
    if g.decode_rgb:
        emb = state["embedding"]
        if len(emb) != len(g.get_xyz):
            raise ValueError("Embedding count mismatch")
        g.use_neural_appearance = True
        g._appearance_embedding = emb
        g.appearance_mlp = AppearanceMLP(input_dim=emb.shape[1] + 4).to(device)
        g.appearance_mlp.load_state_dict(state["mlp"])
        g.appearance_mlp.eval()
    if state["refinement"] is None:
        return None
    net = RefinementUNet().to(device)
    net.load_state_dict(state["refinement"])
    return net.eval()
