import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from common import data, transform

DA = "depth-anything/DA3METRIC-LARGE"
METRIC = "80d2d1410afb4b23cd9d18c6be9144483d4b70b6"
REV = {
    DA: "4010e39f3634a45bc60553321fb49fb760bd594e",
    "metric3d_vit_large": METRIC,
    "metric3d_vit_small": METRIC,
    "mock": "1",
}
SIZE = (96, 192)
BASE = Path(os.getenv("UD_MODELS", "/kaggle/temp/ud_models"))


@dataclass
class DepthPrediction:
    depth_meters: torch.Tensor
    valid_mask: torch.Tensor
    metadata: dict
    confidence: torch.Tensor | None = None
    sky_mask: torch.Tensor | None = None
    surface_normals: torch.Tensor | None = None


def source(name):
    return BASE / ("Depth-Anything-3" if name == DA else "Metric3D")


def spec(name, size=(616, 1064)):
    code = (
        "mock"
        if name == "mock"
        else subprocess.check_output(
            ["git", "-C", str(source(name)), "rev-parse", "HEAD"], text=True
        ).strip()
    )
    return dict(
        name=name,
        revision=REV[name],
        code=code,
        size=list(size),
        output=list(SIZE),
        format=3,
    )


def load(name):
    from huggingface_hub import hf_hub_download

    if name == DA:
        sys.path.insert(0, str(source(name) / "src"))
        from depth_anything_3.cfg import create_object, load_config
        from depth_anything_3.registry import MODEL_REGISTRY
        from safetensors.torch import load_file

        net = create_object(load_config(MODEL_REGISTRY["da3metric-large"]))
        state = load_file(hf_hub_download(DA, "model.safetensors", revision=REV[name]))
        net.load_state_dict({k.removeprefix("model."): v for k, v in state.items()})
    else:
        file = hf_hub_download(
            "JUGGHM/Metric3D",
            name.replace("metric3d", "metric_depth") + "_800k.pth",
            revision=METRIC,
        )
        sys.path.insert(0, str(source(name)))
        net = torch.hub.load(str(source(name)), name, source="local", pretrain=False)
        state = torch.load(file, map_location="cpu", weights_only=True)[
            "model_state_dict"
        ]
        missing, _ = net.load_state_dict(state, strict=False)
        # The ViT reads mask_token only for masked inputs. RGB inference passes no mask.
        if set(missing) - {"depth_model.encoder.mask_token"}:
            raise RuntimeError(missing)
    return net


def native(ds, i):
    row = ds.info.iloc[i]
    images = []
    ks = []
    for c in data.CAMERAS:
        with Image.open(ds._file(row, c)) as src:
            images.append(
                torch.from_numpy(np.array(src.convert("RGB"))).permute(2, 0, 1)
            )
        ks.append(
            torch.from_numpy(np.load(ds._file(row, c + "/intrinsic_params"))).float()[
                :, :3
            ]
        )
    return images, torch.stack(ks)


class Teacher:
    def __init__(self, meta, device="cuda", batch=2, net=None):
        self.meta, self.device, self.batch = meta, device, batch
        self.net = (
            (net if net is not None else load(meta["name"]))
            .to(device)
            .eval()
            .requires_grad_(False)
        )

    @torch.inference_mode()
    def predict(self, images, intrinsics, size=None):
        H, W = size or self.meta["size"]
        da = self.meta["name"] == DA
        inputs = []
        boxes = []
        focals = []
        for im, k in zip(images, intrinsics, strict=True):
            h, w = im.shape[-2:]
            ratio = min(H / h, W / w)
            a, b = round(h * ratio), round(w * ratio)
            y, x = (H - a) // 2, (W - b) // 2
            rgb = F.interpolate(
                im[None].float().to(self.device),
                (a, b),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )[0]
            rgb = (
                rgb - rgb.new_tensor([123.675, 116.28, 103.53])[:, None, None]
            ) / rgb.new_tensor([58.395, 57.12, 57.375])[:, None, None]
            inputs.append(F.pad(rgb, (x, W - b - x, y, H - a - y)))
            K = transform(k, (h, w), (a, b), (x, y))
            focals.append((K[0, 0] + K[1, 1]) / 600 if da else K[0, 0] / 1000)
            boxes.append((y, x, a, b))
        result = []
        sky = []
        for chunk in torch.stack(inputs).split(self.batch):
            if da:
                out = self.net(chunk[:, None])
                raw = out["depth"]
                mask = out.get("sky")
            else:
                raw, _, _ = self.net.inference({"input": chunk})
                mask = None

            def restore(v):
                return F.interpolate(
                    v.float().reshape(len(chunk), 1, *v.shape[-2:]),
                    (H, W),
                    mode="nearest-exact",
                )

            raw = restore(raw)
            masks = (
                restore(mask) > 0.3
                if mask is not None
                else torch.zeros_like(raw, dtype=torch.bool)
            )
            for z, s in zip(raw, masks):
                i = len(result)
                y, x, a, b = boxes[i]

                def crop(v):
                    return F.interpolate(
                        v[None, :, y : y + a, x : x + b].float(),
                        SIZE,
                        mode="nearest-exact",
                    )[0, 0]

                result.append(crop(z) * focals[i].item())
                sky.append(crop(s).bool())
        d = torch.stack(result)
        sky = torch.stack(sky)
        valid = torch.isfinite(d) & (d >= 1) & (d <= 155) & ~sky
        return DepthPrediction(
            d.masked_fill(~valid, 0),
            valid,
            dict(self.meta, boxes=boxes, scale=[float(x) for x in focals]),
            sky_mask=sky if da else None,
        )
