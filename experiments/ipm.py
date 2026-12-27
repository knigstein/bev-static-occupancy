"""Evaluate direct and mirror-averaged IPM on the original validation split."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import train_bev as bev

from .replay import counts, metrics, diagnostics


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("outputs/ipm.pt"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    rows = bev.read_rows(args.root, "val")
    net = bev.Road().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    net.eval()
    inputs, target = bev.load_split(args.root, "val", rows, workers=4)
    out = {"direct": [], "mirror_avg": []}
    for x in inputs.split(32):
        p = net(x)[:, 0].sigmoid()
        reflected = net(x.flip(2))[:, 0].sigmoid().flip(2)
        for key, prob in (("direct", p), ("mirror_avg", (p + reflected) / 2)):
            out[key].append((prob * 255).round().byte().numpy())
    print("mode         threshold   frame mIoU    IoU+")
    for key, batches in out.items():
        prob = np.concatenate(batches)
        for threshold in (0.4, 0.5, 0.6):
            table = counts(prob >= threshold * 255, target.numpy())
            frame, occupied = metrics(table)
            print(f"{key:12s} {threshold:8.2f}    {frame:9.5f}  {occupied:9.5f}")
    print("Mirror mean, threshold 0.50")
    diagnostics(np.concatenate(out["mirror_avg"]) >= 128, target.numpy())


if __name__ == "__main__":
    main()
