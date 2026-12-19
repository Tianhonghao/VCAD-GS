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


def perceptual(model, x, y):
    return model(x[None].clamp(0, 1), y[None].clamp(0, 1), normalize=True).mean()


def write_run(scene, dataset, opt, pipe):
    def views(cameras):
        return sorted([[c.image_name, c.image_width, c.image_height] for c in cameras])
    info = dict(command=sys.argv, model=vars(dataset), optimization=vars(opt),
                pipeline=vars(pipe), torch=str(torch.__version__), cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), seed=0,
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
