"""CPU checks for the camera-head hypothesis. One synthetic step, no dataset."""
import gc
import importlib.util
import json
import os
import time

import torch

os.environ.setdefault("OMP_NUM_THREADS", "4")
torch.set_num_threads(4)

from evaluation import objective
from model import FAR_CAMERA, LSSv2, hybrid_depths, projection


def load_baseline():
    path = os.path.join(os.path.dirname(__file__), "..", "lss_v2", "model.py")
    spec = importlib.util.spec_from_file_location("lss_v2_baseline_model", os.path.abspath(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def nparams(module):
    return sum(p.numel() for p in module.parameters())


def grad_norm(module):
    total = 0.0
    for param in module.parameters():
        if param.grad is None:
            continue
        total += float(param.grad.detach().float().pow(2).sum())
    return total ** 0.5


def rig():
    """Four cameras whose optical axes cover the forward grid. Image is 384×768."""
    def car_to_cam(rotation, position):
        pose = torch.eye(4)
        pose[:3, :3] = rotation.T
        pose[:3, 3] = -rotation.T @ position
        return pose

    forward = torch.tensor([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    left = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    right = torch.tensor([[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]])
    poses = [
        car_to_cam(forward, torch.zeros(3)),
        car_to_cam(forward, torch.tensor([0.15, 0.0, 0.0])),
        car_to_cam(left, torch.tensor([0.0, 0.8, 0.0])),
        car_to_cam(right, torch.tensor([0.0, -0.8, 0.0])),
    ]
    k = torch.tensor([[700.0, 0.0, 384.0], [0.0, 700.0, 192.0], [0.0, 0.0, 1.0]])
    k_far = k.clone()
    k_far[0, 0] = k_far[1, 1] = 1600.0
    ks = torch.stack((k, k_far, k, k))
    return dict(
        image=torch.rand(1, 4, 3, 384, 768) * 255,
        k=ks.view(1, 4, 3, 3),
        t=torch.stack(poses).view(1, 4, 4, 4),
        keep=torch.ones(1, 4, dtype=torch.bool),
    )


def main():
    tick = time.monotonic()
    batch = rig()
    view, _, _, _ = projection(
        batch["k"], batch["t"], 48, 96, 384, 768, hybrid_depths(), batch["keep"]
    )
    hits = [(view % 4 == cam).sum().item() for cam in range(4)]
    if hits[FAR_CAMERA] == 0 or sum(hits[i] for i in (0, 2, 3)) == 0:
        raise RuntimeError(f"synthetic rig misses a depth head, hits={hits}")

    baseline_cls = load_baseline().LSSv2
    base = baseline_cls(pretrained=False).eval()
    cam = LSSv2(pretrained=False).eval()
    cam.backbone.load_state_dict(base.backbone.state_dict())
    cam.bev_decoder.load_state_dict(base.bev_decoder.state_dict())
    cam.depth_ctx_main.load_state_dict(base.depth_ctx.state_dict())
    cam.depth_ctx_far.load_state_dict(base.depth_ctx.state_dict())
    params_base, params_cam = nparams(base), nparams(cam)
    delta = params_cam - params_base
    expected = nparams(cam.cam_mlp) + nparams(cam.depth_ctx_far) - nparams(base.cam_emb)
    # depth_ctx_main replaces depth_ctx, so it is not part of the delta.
    if delta != expected:
        raise RuntimeError(f"parameter delta {delta} != cam_mlp + far head - cam_emb ({expected})")
    features = cam.camera_features(batch["k"], torch.arange(4), 384, 768)
    shifted = batch["k"].clone()
    shifted[..., 0, 0] += 80
    if torch.equal(features, cam.camera_features(shifted, torch.arange(4), 384, 768)):
        raise RuntimeError("cam_mlp input ignores intrinsics")
    scale_shift = cam.cam_mlp(features)
    if not torch.equal(scale_shift, torch.zeros_like(scale_shift)):
        raise RuntimeError("FiLM is not zero at init")
    print(json.dumps(dict(params_base=params_base, params_cam=params_cam, delta=delta, hits=hits)), flush=True)

    with torch.no_grad():
        out_base = base(batch["image"], batch["k"], batch["t"], batch["keep"])
    del base
    gc.collect()
    with torch.no_grad():
        out_cam = cam(batch["image"], batch["k"], batch["t"], batch["keep"])
    if out_cam.shape != (1, 1, 188, 126):
        raise RuntimeError(f"unexpected shape {tuple(out_cam.shape)}")
    identity = (out_cam - out_base).abs().max().item()
    del out_base, out_cam
    gc.collect()

    grid = torch.zeros(1, 1, 188, 126)
    grid[:, :, 20:80, 30:90] = 1
    grid[:, :, :8, :] = 255
    cam.train()
    cam.backbone.checkpoint = True
    logits = cam(batch["image"], batch["k"], batch["t"], batch["keep"])
    loss = objective(logits, grid)
    loss.backward()
    norms = dict(
        cam_mlp=grad_norm(cam.cam_mlp),
        cam_mlp_last=grad_norm(cam.cam_mlp[-1]),
        cam_mlp_first=grad_norm(cam.cam_mlp[0]),
        depth_ctx_far=grad_norm(cam.depth_ctx_far),
        depth_ctx_main=grad_norm(cam.depth_ctx_main),
    )
    ok = (
        identity == 0.0
        and norms["cam_mlp"] > 0
        and norms["cam_mlp_last"] > 0
        and norms["depth_ctx_far"] > 0
        and norms["depth_ctx_main"] > 0
    )
    report = dict(
        status="PASS" if ok else "FAIL",
        params_base=params_base,
        params_cam=params_cam,
        delta=delta,
        identity_max_abs=identity,
        hits=hits,
        loss=float(loss.detach()),
        grads=norms,
        seconds=round(time.monotonic() - tick, 1),
    )
    print(json.dumps(report, indent=2), flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
