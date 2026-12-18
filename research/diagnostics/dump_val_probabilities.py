"""Export cached validation probabilities from a finished checkpoint.

This script only reads a checkpoint and the val split. It does not train,
does not write into the checkpoint, and does not touch the test split.
Run it in a separate Kaggle session from the one that is still training.

Example:
  python research/diagnostics/dump_val_probabilities.py \
    --checkpoint /kaggle/input/<saved-run>/best.pt \
    --data-root /kaggle/input/<dataset> \
    --output /kaggle/working/val_tta_probs.npy
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kaggle_lss"))

from data import Frames  # noqa: E402
from evaluation import move, probabilities  # noqa: E402
from model import Config, LSS  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = Config(**source["config"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = LSS(cfg, pretrained=False).to(device)
    raw.load_state_dict(source["model"])
    net = nn.DataParallel(raw) if torch.cuda.device_count() >= 2 else raw
    net.eval()
    loader = DataLoader(
        Frames(args.data_root, "val"),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=device.type == "cuda",
    )
    chunks = []
    with torch.inference_mode():
        for batch in loader:
            _plain, averaged = probabilities(net, move(batch, device), device)
            chunks.append(averaged.half().cpu().numpy())
    stacked = np.concatenate(chunks, axis=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, stacked)
    print({"frames": int(stacked.shape[0]), "shape": list(stacked.shape), "dtype": str(stacked.dtype)})


if __name__ == "__main__":
    main()
