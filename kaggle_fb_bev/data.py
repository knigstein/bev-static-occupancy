from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms.functional import normalize, pil_to_tensor

CAMERAS = (
    "/camera/inner/frontal/middle",
    "/camera/inner/frontal/far",
    "/side/left/forward",
    "/side/right/forward",
)


def mirror(batch):
    """Batched horizontal flip. K' = H K S and T' = S T R, so P' R = H P."""
    images, k, t, hw = (batch[key][:, [0, 1, 3, 2]] for key in ("images", "k", "t", "hw"))
    k = k.clone()
    k[..., 0, :] = (hw[..., 1, None] - 1) * k[..., 2, :] - k[..., 0, :]
    k[..., :, 0] *= -1
    t = t.clone()
    t[..., 0, :] *= -1
    t[..., :, 1] *= -1
    out = dict(batch, images=images.flip(-1), k=k, t=t, hw=hw)
    if "grid" in batch:
        out["grid"] = batch["grid"].flip(-1)
    return out


class Frames(Dataset):
    def __init__(self, root, split, size=(320, 640), augment=False, indices=None):
        self.path = Path(root) / f"autonomy_yandex_dataset_{split}"
        if not self.path.is_dir():
            self.path = Path(root) / split
        self.info = pd.read_csv(self.path / "info.csv", index_col=0)
        self.indices = list(range(len(self.info))) if indices is None else list(indices)
        self.split, self.size, self.augment = split, size, augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = self.info.iloc[self.indices[index]]

        def path(column):
            rel = Path(row[column])
            return self.path / rel.parent.name / rel.name

        images, sizes = [], []
        for camera in CAMERAS:
            with Image.open(path(camera)) as image:
                sizes.append((image.height, image.width))
                rgb = image.convert("RGB").resize(self.size[::-1], Image.Resampling.BILINEAR)
                images.append(pil_to_tensor(rgb))

        def matrices(field):
            return torch.from_numpy(np.stack([np.load(path(f"{c}/{field}")) for c in CAMERAS])).float()

        images = normalize(torch.stack(images).float() / 255, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        batch = dict(
            images=images,
            hw=torch.tensor(sizes),
            k=matrices("intrinsic_params")[..., :3].double(),
            t=matrices("car_to_cam"),
        )
        if self.split != "test":
            batch["grid"] = torch.from_numpy(np.load(path("gt_occupancy_grid"))).to(torch.uint8)
        if self.augment and torch.rand(()).item() < 0.5:
            mirrored = mirror({key: value.unsqueeze(0) for key, value in batch.items()})
            batch = {key: value[0] for key, value in mirrored.items()}
        return batch
