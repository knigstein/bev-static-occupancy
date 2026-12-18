import math

import numpy as np
import pytest
import prepare
import torch
from cache import Cache, Cached, generate, manifest, reflect
from common import HERE, ROOT, cloud, data, evaluation, model, read, roles, transform
from ensemble import combine, diagnostics, optimize
from scoring import ZONES, blend, calibrate, counts, score, submission, summary
from student import Student, losses
from targets import (
    consistency,
    depth_loss,
    distribution,
    edges,
    representatives,
    schedule,
)
from teacher import Teacher, spec
from torch import nn
from torch.utils.data import DataLoader, Subset
from train_ud import init_weights

torch.set_num_threads(2)


class Mock(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(20.0))

    def inference(self, b):
        return b["input"][:, 0:1] * 0 + self.bias, None, {}

    def forward(self, b):
        z = b[:, :, 0] * 0 + self.bias
        sky = torch.zeros_like(z)
        sky[..., 0, :] = 1
        return dict(depth=z, sky=sky)


def test_teacher():
    im = torch.zeros(2, 3, 14, 28)
    k = torch.eye(3).repeat(2, 1, 1)
    k[0, :2, :2] *= 500
    k[1, :2, :2] *= 1000
    a = Teacher(spec("mock", (28, 56)), "cpu", 1, Mock())
    p = a.predict(im, k)
    assert p.confidence is None and not a.net.training and not a.net.bias.requires_grad
    assert not p.depth_meters.requires_grad and p.depth_meters[:, 0, 0].tolist() == [
        20,
        40,
    ]
    a.meta["name"] = "depth-anything/DA3METRIC-LARGE"
    p = a.predict(im, k)
    assert p.sky_mask.any() and not p.valid_mask[:, 0].any()
    assert p.depth_meters[0, -1, 0].item() == pytest.approx(20 * 1000 / 300)


def test_geometry():
    k = torch.tensor([[10.0, 0, 4], [0, 20, 5], [0, 0, 1]])
    assert torch.equal(
        transform(k, (10, 10), (20, 30), (-1, -2)),
        torch.tensor([[30.0, 0, 12], [0, 40, 8.5], [0, 0, 1]]),
    )
    k = transform(torch.eye(3), (2, 2), (384, 768)).repeat(4, 1, 1)
    t = torch.eye(4).repeat(4, 1, 1)
    t[:, 0, 3] = -2
    d = torch.ones(4, 2, 2) * 5
    xyz = cloud(d, k, t)
    assert torch.allclose(xyz[0, :, 3], torch.tensor([7.0, 5.0, 5.0]))
    assert (xyz[0, :, 3] - torch.tensor([2.0, 0, 0])).norm() > 5
    assert torch.allclose(consistency(d, k, t), torch.ones_like(d))
    d[0] = 10
    assert (consistency(d, k, t)[0] < 0).all()
    t[0, 0, 3] = 100
    assert (consistency(d, k, t)[0] < 0).all()


def test_targets():
    e = edges()
    assert torch.equal(model.hybrid_depths(), (e[1:] + e[:-1]) / 2)
    assert not torch.isclose(e[1] - e[0], e[-1] - e[-2])
    d = torch.tensor([1.0, 40.0, 159.0, 160.0, 0.0, float("nan")])
    assert distribution(d, e, True).argmax(-1)[:3].tolist() == [0, 64, 111]
    q = distribution(d, e)
    assert torch.allclose(q.sum(-1), torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]))
    assert q[1, 64] == pytest.approx(0.5 * math.erf(2.5 / 2 / math.sqrt(2)), abs=1e-6)
    a = torch.tensor([[[20.0, 1.0], [5.0, 30.0]]])
    c = torch.tensor([[[1.0, 0.0], [1.0, 1.0]]])
    assert [
        representatives(a, c, 1, 1, m)[0][0].item()
        for m in ["min", "nearest", "median"]
    ] == [5, 30, 20]
    assert [v.item() for v, _ in representatives(a, c, 1, 1, "mixture")] == [5, 30]
    assert schedule({"weight": 0.25, "decay": 0.2}, 1) == 0


def test_mask():
    p = torch.randn(4, 112, 1, 1, requires_grad=True)
    b = dict(
        depth=torch.tensor([1.0, 40.0, 156.0, float("nan")]).view(4, 1, 1),
        conf=torch.tensor([0.25, 0.75, 1, 1], requires_grad=True),
    )
    loss, _, _ = depth_loss(p, b, dict(hard=True, confidence=True))
    assert torch.allclose(
        loss,
        -(p.log_softmax(1)[0, 0] * 0.25 + p.log_softmax(1)[1, 64] * 0.75),
        atol=1e-5,
    )
    loss.backward()
    assert b["conf"].grad is None and p.grad[2:].abs().sum() == 0
    b["depth"].zero_()
    loss, _, _ = depth_loss(p, b, {})
    assert loss.item() == 0
    assert torch.autograd.grad(loss, p)[0].abs().sum() == 0
    out = torch.zeros(1, 2, requires_grad=True)
    evaluation.objective(out, torch.tensor([[1, 255]])).backward()
    assert out.grad[0, 1] == 0


def test_metrics():
    g = np.zeros((2, 1, 188, 126), "u1")
    p = np.zeros_like(g, dtype="f4")
    g[0, 0, 0, :3] = [1, 1, 255]
    p[0, 0, 0, :4] = [0.8, 0.4, 0.7, 0.5]
    assert summary(counts(p, g, 0.5))["global_stats"]["iou"] == 1 / 3
    assert np.bincount(ZONES).tolist() == [38, 37, 38, 37, 38]
    assert np.allclose(blend([p, p], [0.4, 0.6]), p)
    assert calibrate(p, g)["iou"] == pytest.approx(2 / 3)


def tiny(monkeypatch):
    class Tiny(nn.Sequential):
        def __init__(self, pretrained):
            super().__init__(nn.Conv2d(3, 8, 8, 8))

    monkeypatch.setattr(model, "Encoder", Tiny)
    monkeypatch.setattr(model, "CHANNELS", 8)
    monkeypatch.setattr(data, "H", 32)
    monkeypatch.setattr(data, "W", 64)


def test_pipeline(tmp_path, monkeypatch):
    root = ROOT if ROOT.exists() else HERE.parent
    if not any(
        (root / s / "info.csv").exists()
        for s in ("train", "autonomy_yandex_dataset_train")
    ):
        root = synthetic(tmp_path / "data")
    train = data.Frames(root, "train")
    val = data.Frames(root, "val")
    if len(val) > 2:
        assert dict(
            zip(*np.unique(roles(train.info, val.info), return_counts=True))
        ) == dict(audit=212, overlap=265, select=344, calibrate=179)
    assert data.CAMERAS[1].endswith("far")
    a = Teacher(spec("mock", (280, 560)), "cpu", 2, Mock())
    manifest(tmp_path, a.meta)
    cache = Cache(tmp_path)
    generate(train, 0, cache, a, True)
    key = cache.key(train, 0, train[0])
    stamp = key[0].stat().st_mtime_ns
    generate(train, 0, cache, a)
    assert key[0].stat().st_mtime_ns == stamp
    key[0].write_bytes(b"bad")
    assert not cache.ok(key)
    with pytest.raises(ValueError):
        manifest(tmp_path, dict(a.meta, format=99))
    tiny(monkeypatch)
    for i in range(2):
        generate(train, i, cache, a)
    loader = DataLoader(Subset(Cached(train, cache, False), [0, 1]), batch_size=2)
    b = next(iter(loader))
    assert torch.equal(reflect(b)["depth"][:, 2], b["depth"][:, 3].flip(-1))
    assert torch.equal(reflect(reflect(b))["depth"], b["depth"])
    torch.manual_seed(42)
    old = model.LSSv2(False)
    net = Student({})
    net.load_state_dict(old.state_dict())
    args = [b[x] for x in ("image", "k", "t", "keep")]
    pred = net(*args, True)
    assert torch.equal(old(*args), pred[0])
    occ = losses(pred, b, dict(weight=0), 0.5)[0]
    assert torch.equal(occ, evaluation.objective(pred[0], b["grid"]))
    head = net.depth_ctx.depth.weight
    assert torch.autograd.grad(occ, head, retain_graph=True)[0].norm() > 0
    depth, geom, _ = depth_loss(pred[1], b, dict(geometry=0.01))
    assert torch.autograd.grad(depth, head, retain_graph=True)[0].norm() > 0
    assert torch.autograd.grad(geom, head)[0].norm() > 0
    cfg = dict(weight=0.25, confidence=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    history = []
    before = head.detach().clone()
    for _ in range(12):
        opt.zero_grad()
        loss, stats = losses(net(*args, True), b, cfg, 0.5)
        loss.backward()
        assert torch.isfinite(head.grad).all()
        opt.step()
        history.append([float(stats["occupancy"]), float(stats["depth"])])
    print(history)
    assert all(y < x for x, y in zip(history[0], history[-1])) and not torch.equal(
        head, before
    )
    assert a.net.bias.grad is None
    path = tmp_path / "last.pt"
    torch.save(dict(model=net.state_dict(), optimizer=opt.state_dict()), path)
    state = torch.load(path, weights_only=True)
    new = Student({})
    new.load_state_dict(state["model"])
    opt2 = torch.optim.AdamW(new.parameters())
    opt2.load_state_dict(state["optimizer"])
    assert torch.equal(new(*args), net(*args))
    score(new, loader, torch.device("cpu"), tmp_path / "p.npy", True)
    p = np.load(tmp_path / "p.npy")
    test = data.Frames(root, "test")
    test.info = test.info.iloc[:2]
    test.path = tmp_path
    test.info.to_csv(tmp_path / "info.csv")
    assert (
        submission(
            blend([p, p], [0.65, 0.35]),
            calibrate(p, b["grid"].numpy()),
            test,
            tmp_path / "s.zip",
        )["files"]
        == 2
    )
    variants = read(HERE / "experiments.json")
    for name in ("E4", "E5", "E8", "E9", "E10"):
        cfg = variants["defaults"] | variants[name]
        testnet = Student(cfg)
        loss, _ = losses(testnet(*args, True), b, cfg, 0.5)
        loss.backward()
        assert torch.isfinite(loss)


def synthetic(root):
    import pandas as pd
    from PIL import Image

    rng = np.random.default_rng(42)
    for split in ("train", "val", "test"):
        folder = root / split
        for sub in ("images", "matrices", "static_grids"):
            (folder / sub).mkdir(parents=True, exist_ok=True)
        rows = []
        for i in range(2):
            row = dict(
                rover=split,
                ride_date="2025-01-01",
                predicted_occupancy_grid=f"predicted_static_grids/{i}.npy",
                gt_occupancy_grid=f"static_grids/{i}.npy",
            )
            for j, c in enumerate(data.CAMERAS):
                row[c] = f"images/{i}_{j}.png"
                Image.fromarray(rng.integers(0, 256, (64, 128, 3), dtype="u1")).save(
                    folder / row[c]
                )
                for name, mat in [
                    ("intrinsic_params", [[100 + j, 0, 64], [0, 100, 32], [0, 0, 1]]),
                    (
                        "car_to_cam",
                        [[0, -1, 0, 0], [0, 0, -1, 1.5], [1, 0, 0, 0], [0, 0, 0, 1]],
                    ),
                ]:
                    row[c + "/" + name] = f"matrices/{i}_{j}_{name}.npy"
                    np.save(folder / row[c + "/" + name], np.array(mat, "f4"))
            gt = np.zeros((1, 188, 126), "u1")
            gt[:, 8:50, 45:81] = 1
            gt[:, 100:] = 255
            np.save(folder / row["gt_occupancy_grid"], gt)
            rows.append(row)
        pd.DataFrame(rows).to_csv(folder / "info.csv")
    return root


def test_full_baseline_identity():
    torch.manual_seed(7)
    old = model.LSSv2(False).eval()
    new = Student({}).eval()
    init_weights(new, dict(model=old.state_dict()))
    k = torch.tensor([[45.0, 0, 32], [0, 45, 16], [0, 0, 1]]).repeat(1, 4, 1, 1)
    t = torch.tensor(
        [[0.0, -1, 0, 0], [0, 0, -1, 1.5], [1, 0, 0, 0], [0, 0, 0, 1]]
    ).repeat(1, 4, 1, 1)
    args = (
        torch.randint(0, 256, (1, 4, 3, 32, 64)),
        k,
        t,
        torch.ones(1, 4, dtype=torch.bool),
    )
    with torch.inference_mode():
        assert torch.equal(old(*args), new(*args))
    with pytest.raises(ValueError):
        init_weights(new, dict(model=old.state_dict() | dict(depths=old.depths - 1)))


def test_calibration_search():
    g = np.zeros((2, 1, 188, 126), "u1")
    g[:, :, 30:80] = 1
    g[:, :, :10] = 255
    a = {
        "E0": np.full(g.shape, 0.5, "f4"),
        "E3": np.where(g == 1, 0.8, 0.2).astype("f4"),
    }
    plans = optimize(a, g)
    assert plans["candidate"]["iou"] == 1 and plans["reference"]["iou"] < 1
    assert np.stack(list(combine(a, plans["candidate"]))).shape == g.shape
    assert diagnostics(a, g)["E0 vs E3"]["corrected_by_second"] > 0


def test_low_vram_discovery(tmp_path, monkeypatch, capsys):
    import types

    monkeypatch.setattr(prepare, "OUT", tmp_path / "out")
    monkeypatch.setattr(prepare, "ROOT", tmp_path / "data")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    free = [6.49884033203125, 10.77032470703125]
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda i: (free[i] * prepare.G, 15 * prepare.G)
    )
    ram = types.SimpleNamespace(available=13.653972625732422 * prepare.G)
    monkeypatch.setattr(prepare.psutil, "virtual_memory", lambda: ram)
    monkeypatch.setattr(prepare, "space", lambda *_: 8)

    def reached_dataset(split):
        raise FileNotFoundError(split)

    monkeypatch.setattr(prepare, "extract", reached_dataset)
    with pytest.raises(FileNotFoundError, match="train"):
        prepare.discover()
    assert "Low free VRAM" in capsys.readouterr().out
    ram.available = 6 * prepare.G
    with pytest.raises(MemoryError, match="CPU RAM"):
        prepare.discover()


def test_metric3d_missing_token(monkeypatch, tmp_path):
    import sys
    import types
    import teacher

    net = nn.Module()
    net.depth_model = nn.Module()
    net.depth_model.encoder = nn.Linear(2, 2)
    net.depth_model.encoder.mask_token = nn.Parameter(torch.zeros(2))
    state = net.state_dict()
    state.pop("depth_model.encoder.mask_token")
    path = tmp_path / "weights.pt"
    torch.save({"model_state_dict": state}, path)
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        types.SimpleNamespace(hf_hub_download=lambda *a, **k: path),
    )
    monkeypatch.setattr(torch.hub, "load", lambda *a, **k: net)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    assert teacher.load("metric3d_vit_large") is net
    state.pop("depth_model.encoder.weight")
    torch.save({"model_state_dict": state}, path)
    with pytest.raises(RuntimeError, match="encoder.weight"):
        teacher.load("metric3d_vit_large")


def test_legacy_ema_endpoint(monkeypatch, tmp_path):
    tiny(monkeypatch)
    monkeypatch.setattr(prepare, "OUT", tmp_path / "ud")
    path = tmp_path / "lss_v2" / "validate_last.pt"
    path.parent.mkdir()
    state = dict(
        stage="validate", epoch=9, epochs=9, ema=model.LSSv2(False).state_dict(), opt={}
    )
    torch.save(state, path)
    assert prepare.checkpoints()[0] == str(path)
    for change in (
        dict(stage="final"),
        dict(epoch=7),
        dict(ema={"bad": torch.zeros(1)}),
    ):
        torch.save(state | change, path)
        assert prepare.checkpoints()[0] is None
