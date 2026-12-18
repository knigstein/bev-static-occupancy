from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset

from bda import apply_bda

CAMERAS = (
    "/camera/inner/frontal/middle",
    "/camera/inner/frontal/far",
    "/side/left/forward",
    "/side/right/forward",
)
H, W = 384, 768


def resize_k(k, width, height):
    """Map original-pixel intrinsics onto the network image. Pixel centers stay fixed."""
    sx, sy = W / width, H / height
    align = k.new_tensor([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    return align @ k[:, :3]


def mirror(batch):
    """Batched inputs. Swap the side cameras and reflect image x and car y."""
    order = [0, 1, 3, 2]
    image, k, t, keep = (batch[key][:, order] for key in ("image", "k", "t", "keep"))
    k = k.clone()
    t = t.clone()
    k[..., 0, :] = (image.shape[-1] - 1) * k[..., 2, :] - k[..., 0, :]
    k[..., :, 0] *= -1
    t[..., 0, :] *= -1
    t[..., :, 1] *= -1
    result = dict(batch, image=image.flip(-1), k=k, t=t, keep=keep)
    if "grid" in batch:
        result["grid"] = batch["grid"].flip(-1)
    return result


class Frames(Dataset):
    def __init__(self, root, split, augment=False, bda=False):
        self.path = Path(root) / split
        if not self.path.is_dir():
            self.path = Path(root) / f"autonomy_yandex_dataset_{split}"
        self.info = pd.read_csv(self.path / "info.csv", index_col=0)
        self.augment = augment
        self.bda = bda
        self.labelled = split != "test"

    def __len__(self):
        return len(self.info)

    def _file(self, row, key):
        rel = Path(row[key])
        return self.path / rel.parent.name / rel.name

    def __getitem__(self, index):
        row = self.info.iloc[index]
        images, ks, ts = [], [], []
        for camera in CAMERAS:
            with Image.open(self._file(row, camera)) as src:
                k = torch.from_numpy(np.load(self._file(row, camera + "/intrinsic_params"))).float()
                ks.append(resize_k(k, src.width, src.height))
                rgb = src.convert("RGB").resize((W, H), Image.Resampling.BILINEAR)
                images.append(torch.from_numpy(np.array(rgb)).permute(2, 0, 1))
            ts.append(torch.from_numpy(np.load(self._file(row, camera + "/car_to_cam"))).float())
        result = dict(
            image=torch.stack(images),
            k=torch.stack(ks),
            t=torch.stack(ts),
            keep=torch.ones(4, dtype=torch.bool),
        )
        if self.labelled:
            grid = torch.from_numpy(np.load(self._file(row, "gt_occupancy_grid")))
            result["grid"] = grid.reshape(1, 188, 126)
        if self.augment and torch.rand(()).item() < 0.5:
            result = {key: value[0] for key, value in mirror({key: value.unsqueeze(0) for key, value in result.items()}).items()}
        if self.bda:
            wrapped = {key: value.unsqueeze(0) for key, value in result.items()}
            result = {key: value[0] for key, value in apply_bda(wrapped).items()}
        return result
