"""One fp16 train step at global batch 4. Prints per-GPU memory on 2×T4."""
import gc
import json

import torch
from torch import nn
from torch.utils.data import DataLoader

from data import Frames
from evaluation import forward, move, objective
from model import FBBEV


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpus = torch.cuda.device_count()
    if device.type == "cuda":
        for index in range(gpus):
            torch.cuda.reset_peak_memory_stats(index)
    raw = FBBEV(pretrained=False).to(device)
    net = nn.DataParallel(raw) if gpus >= 2 else raw
    root = "/kaggle/temp/lss_data"
    loader = DataLoader(Frames(root, "train"), batch_size=4, num_workers=2, pin_memory=device.type == "cuda")
    batch = move(next(iter(loader)), device)
    net.train()
    optim = torch.optim.AdamW(raw.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    optim.zero_grad(set_to_none=True)
    occupancy, boundary = forward(net, batch, device)
    loss = objective(occupancy, boundary, batch["grid"])
    if not torch.isfinite(loss):
        raise FloatingPointError(loss.item())
    scaler.scale(loss).backward()
    scaler.step(optim)
    scaler.update()
    report = dict(device=str(device), gpus=gpus, loss=float(loss), finite=True, devices=[])
    if device.type == "cuda":
        for index in range(gpus):
            allocated = torch.cuda.max_memory_allocated(index) / 1024**3
            reserved = torch.cuda.max_memory_reserved(index) / 1024**3
            report["devices"].append(
                dict(index=index, allocated_gb=round(allocated, 3), reserved_gb=round(reserved, 3), under_10gb=allocated < 10)
            )
        report["under_10gb"] = all(item["under_10gb"] for item in report["devices"])
    del batch, occupancy, boundary, loss
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
