from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

CAMERAS = (
    "/camera/inner/frontal/middle",
    "/camera/inner/frontal/far",
    "/side/left/forward",
    "/side/right/forward",
)
H, W = 512, 1024


def resize_crop_matrix(width, height, scaled_w, scaled_h, left, top):
    sx, sy = scaled_w / width, scaled_h / height
    return torch.tensor(
        [[sx, 0, (sx - 1) / 2 - left], [0, sy, (sy - 1) / 2 - top], [0, 0, 1]],
        dtype=torch.float32,
    )


def mirror(batch):
    order = [0, 1, 3, 2]
    image, k, t, keep = (batch[key][:, order] for key in ("image", "k", "t", "keep"))
    k[..., 0, :] = (image.shape[-1] - 1) * k[..., 2, :] - k[..., 0, :]
    k[..., :, 0] *= -1
    t[..., 0, :] *= -1
    t[..., :, 1] *= -1
    result = dict(batch, image=image.flip(-1), k=k, t=t, keep=keep)
    if "grid" in batch:
        result["grid"] = batch["grid"].flip(-1)
    return result


class Frames(Dataset):
    def __init__(self, root, split, augment=False):
        self.path = Path(root) / split
        if not self.path.is_dir():
            self.path = Path(root) / f"autonomy_yandex_dataset_{split}"
        self.info = pd.read_csv(self.path / "info.csv")
        self.augment, self.labelled = augment, split != "test"

    def __len__(self):
        return len(self.info)

    def __getitem__(self, index):
        row = self.info.iloc[index]

        def path(key):
            rel = Path(row[key])
            return self.path / rel.parent.name / rel.name

        scale = random.uniform(1, 1.12) if self.augment else 1
        sw, sh = round(W * scale), round(H * scale)
        left, top = random.randint(0, sw - W), random.randint(0, sh - H)
        gain, contrast = (random.uniform(0.85, 1.15) for _ in range(2))
        images, ks, ts = [], [], []
        for cam in CAMERAS:
            with Image.open(path(cam)) as src:
                a = resize_crop_matrix(*src.size, sw, sh, left, top)
                im = src.convert("RGB").resize((sw, sh), Image.Resampling.BILINEAR)
                im = im.crop((left, top, left + W, top + H))
                if self.augment:
                    im = ImageEnhance.Contrast(ImageEnhance.Brightness(im).enhance(gain)).enhance(contrast)
                images.append(torch.from_numpy(np.array(im)).permute(2, 0, 1))
            ks.append(a @ torch.from_numpy(np.load(path(cam + "/intrinsic_params"))[:, :3]).float())
            ts.append(torch.from_numpy(np.load(path(cam + "/car_to_cam"))).float())
        keep = torch.ones(4, dtype=torch.bool)
        if self.augment and random.random() < 0.08:
            keep[random.randrange(4)] = False
        result = dict(image=torch.stack(images), k=torch.stack(ks), t=torch.stack(ts), keep=keep)
        if self.labelled:
            result["grid"] = torch.from_numpy(np.load(path("gt_occupancy_grid"))).reshape(1, 188, 126).byte()
        if self.augment and random.random() < 0.5:
            result = {k: v[0] for k, v in mirror({k: v[None] for k, v in result.items()}).items()}
        return result
