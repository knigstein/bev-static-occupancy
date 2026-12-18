"""Frozen ImageNet features for matching repeated viewpoints and scene context."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from .data import ROOT, roles, rows
from .places import MIDDLE
from .search import OUT


def rgb(row):
    im = cv2.imread(str(ROOT / row[MIDDLE]))
    if im is None:
        raise FileNotFoundError(row[MIDDLE])
    # Remove dashboard and most of the bonnet.
    im = im[: round(im.shape[0] * 0.8)]
    return cv2.resize(im, (288, 128), interpolation=cv2.INTER_AREA)[:, :, ::-1]


def extract(info):
    import torch
    import torchvision

    torch.set_num_threads(4)
    net = torchvision.models.resnet50(weights=None)
    net.load_state_dict(
        torch.load(
            ROOT / "runs/lss_aidao/torch_hub/checkpoints/resnet50-0676ba61.pth",
            weights_only=True,
            map_location="cpu",
        )
    )
    net = net.to(memory_format=torch.channels_last).eval()
    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])
    collected = []
    tic = time.monotonic()
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=2) as pool:
        for start in range(0, len(info), 12):
            frames = list(pool.map(rgb, info[start : start + 12]))
            x = ((torch.from_numpy(np.stack(frames)) / 255 - mean) / std).permute(
                0, 3, 1, 2
            )
            x = net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x)))))
            vec = []
            for stage in [net.layer2, net.layer3, net.layer4]:
                x = stage(x)
                vec.append(
                    torch.nn.functional.normalize(
                        x.pow(3).mean((2, 3)).pow(1 / 3), dim=1
                    )
                )
            collected.append(torch.cat(vec, 1).numpy())
            if start % 240 == 0:
                print(
                    "descriptors",
                    start,
                    "seconds",
                    round(time.monotonic() - tic, 1),
                    flush=True,
                )
    return np.concatenate(collected)


def similarity(feats, n):
    s = []
    for a in np.split(feats, [512, 1536], axis=1):
        x = a - a[:n].mean(0)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
        s.append(x[n:] @ x[:n].T)
    return np.stack(s)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split", choices=["select", "remaining", "test"], default="select"
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    tr = rows("train")
    v = rows("test" if args.split == "test" else "val")
    ids = (
        list(range(len(v)))
        if args.split == "test"
        else [
            i
            for i, r in enumerate(roles(tr, v))
            if (r == "select") == (args.split == "select")
        ]
    )
    path = OUT / "features_train.npy"
    if not path.exists():
        np.save(path, extract(tr))
    train_feats = np.load(path)
    q = extract([v[i] for i in ids])
    sims = similarity(np.concatenate([train_feats, q]), len(tr))
    np.savez(OUT / ("visual_" + args.split + ".npz"), ids=ids, q=q, sims=sims)
    print(
        "max similarity",
        np.percentile(sims.mean(0).max(1), [0, 25, 50, 75, 90, 95, 99, 100]),
    )


if __name__ == "__main__":
    main()
