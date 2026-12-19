"""Training-only auxiliary loss. The network supplies the actual pre-clip residual."""
import torch

TAU = 0.1
MODES = ("raw", "preclip", "routed")

def auxiliary(raw, delta, target, mode):
    if raw.shape != delta.shape or target.shape != raw.shape:
        raise ValueError("Expected equal RGB tensor shapes")
    if mode == "raw":
        return (raw-target).abs().mean()
    if mode == "preclip":
        return (raw+delta-target).abs().mean()
    if mode != "routed":
        raise ValueError(mode)
    error = target-raw
    feasible = error.detach().clamp(-TAU, TAU)
    excess = torch.relu(error.abs()-TAU)
    return (excess+(delta-feasible).abs()).mean()

