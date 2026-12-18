"""CPU smoke for FB-BEV Lite. Stops on the first failed check."""
import json
import math
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader, Subset
from torch.utils.data._utils.collate import default_collate

from data import Frames, mirror
from ema import ModelEMA
from evaluation import audit, boundary_mask, forward, objective, submit
from model import COLS, ROWS, Config, FBBEV, backward_support, cells, projection, row_centers, splat


def zone_fraction(hit, grid, rows):
    occupied = grid[:, 0] == 1
    mask = occupied[:, rows]
    covered = hit[:, rows] & occupied[:, rows]
    return float(covered.sum() / mask.sum().clamp_min(1)), int(mask.sum())


def main():
    tick = time.monotonic()
    out = Path(__file__).resolve().parent / "smoke"
    out.mkdir(exist_ok=True)
    root = out.parents[1]
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = torch.device("cpu")
    # These four train frames actually contain occupied cells past 120 m.
    # Indices 0/1000/2000/3000 have none, so they cannot show the far-bin hole.
    indices = [888, 942, 2596, 2750]
    frames = Frames(root, "train", size=(128, 256))
    batch = default_collate([frames[i] for i in indices])

    linear = torch.linspace(1, 160, 128)
    assert abs(float(linear[1] - linear[0]) - 159 / 127) < 1e-6
    log_depths = torch.logspace(0, math.log10(160), 96)
    x = row_centers()
    zones = {"60-150": (x >= 60) & (x < 150), "120-150": (x >= 120) & (x < 150)}
    _, _, _, linear_index = projection(batch["k"], batch["t"], batch["hw"], 40, 80, linear)
    _, _, _, log_index = projection(batch["k"], batch["t"], batch["hw"], 40, 80, log_depths)
    forward_hit = torch.bincount(linear_index, minlength=4 * ROWS * COLS).reshape(4, ROWS, COLS) > 0
    log_hit = torch.bincount(log_index, minlength=4 * ROWS * COLS).reshape(4, ROWS, COLS) > 0
    backward_hit = backward_support(batch["k"], batch["t"], batch["hw"])
    grid = batch["grid"]
    coverage = {}
    for name, rows in zones.items():
        forward_rate, occupied = zone_fraction(forward_hit, grid, rows)
        backward_rate, _ = zone_fraction(backward_hit, grid, rows)
        log_rate, _ = zone_fraction(log_hit, grid, rows)
        coverage[name] = dict(
            occupied=occupied,
            forward_linear128=forward_rate,
            backward=backward_rate,
            log96=log_rate,
            forward_cells=float(forward_hit[:, rows].float().mean()),
            backward_cells=float(backward_hit[:, rows].float().mean()),
        )
        assert occupied > 0, name
        assert forward_rate > 0.55, coverage[name]
        assert backward_rate > 0.80, coverage[name]
        assert forward_rate > log_rate + 0.20, coverage[name]

    # Layout: (camera, H, W, D) gather must match splat, and a raw view() must not.
    prob = torch.arange(4 * 128 * 40 * 80, dtype=torch.float32).reshape(4, 128, 40, 80)
    context = torch.arange(4 * 8 * 40 * 80, dtype=torch.float32).reshape(4, 8, 40, 80) / 10
    view, depth, pixel, index = projection(batch["k"][:1], batch["t"][:1], batch["hw"][:1], 40, 80, linear)
    gathered = prob.permute(0, 2, 3, 1).reshape(4, 40 * 80, 128)[view, pixel, depth]
    scrambled = prob.reshape(4, 40 * 80, 128)[view, pixel, depth]
    assert not torch.allclose(gathered, scrambled)
    features = context.permute(0, 2, 3, 1).reshape(4, 40 * 80, 8)[view, pixel]
    reference = features.new_zeros(ROWS * COLS, 8).index_add_(0, index, features * gathered[:, None])
    mass = features.new_zeros(ROWS * COLS, 1).index_add_(0, index, gathered[:, None])
    expected = torch.cat((reference / mass.clamp_min(1e-6), mass.log1p()), 1)
    produced = splat(prob, context, view, depth, pixel, index, 1)
    torch.testing.assert_close(produced[0].permute(1, 2, 0).reshape(-1, 9), expected, atol=1e-4, rtol=1e-4)
    flat = prob.flatten(2)
    sample = torch.randint(0, view.numel(), (32,))
    for i in sample.tolist():
        assert flat[view[i], depth[i], pixel[i]].item() == gathered[i].item()

    single = mirror(batch)
    point = torch.tensor([50.0, 5.0, 1.0, 1.0])

    def project(item, pt):
        projected = (item["k"].float() @ item["t"][..., :3, :].float()) @ pt
        return projected[..., :2] / projected[..., 2:]

    uv = project(batch, point)[:, [0, 1, 3, 2]]
    uv[..., 0] = single["hw"][..., 1] - 1 - uv[..., 0]
    torch.testing.assert_close(
        project(single, point * torch.tensor([1.0, -1.0, 1.0, 1.0])), uv, atol=0.002, rtol=1e-5
    )
    twice = mirror(single)
    errors = {key: (value.double() - twice[key].double()).abs().max().item() for key, value in batch.items()}
    assert max(errors.values()) <= 1e-5
    row, col = cells(torch.tensor([0.01, 149.99]), torch.tensor([-49.99, 49.99]))
    assert row.tolist() == [0, 187] and col.tolist() == [0, 125]

    label = torch.full((1, 5, 5), 255)
    label[0, 2, 2] = 1
    label[0, 2, 3] = 0
    label[0, 0, 0] = 1
    label[0, 4, 4] = 0
    mask = boundary_mask(label.unsqueeze(0))[0]
    assert mask[2, 2].item() and mask[2, 3].item()
    assert not mask[0, 0].item() and not mask[4, 4].item()
    assert not mask[label[0] == 255].any().item()
    assert not mask[1, 2].item()

    net = FBBEV(Config(), pretrained=False)
    ema = ModelEMA(net, decay=0.998)
    before = ema.shadow.occupancy.weight.detach().clone()
    optim = torch.optim.AdamW(net.parameters(), lr=1e-4)
    steps = []
    modules = (
        ("backbone", net.backbone),
        ("depth", net.depth_head.depth),
        ("calibration", net.depth_head.calibration),
        ("backward_branch", net.backward_reduce),
        ("bev_unet", net.bev_unet),
        ("boundary_head", net.boundary_head),
    )
    for start in (0, 2):
        small = {key: value[start : start + 2] for key, value in batch.items()}
        optim.zero_grad(set_to_none=True)
        occupancy, boundary = forward(net, small, device)
        loss = objective(occupancy, boundary, small["grid"])
        assert torch.isfinite(occupancy).all() and torch.isfinite(boundary).all() and torch.isfinite(loss)
        loss.backward()
        norms = {}
        for name, module in modules:
            values = [p.grad for p in module.parameters() if p.grad is not None]
            assert values, name
            norm = torch.linalg.vector_norm(torch.stack([v.detach().float().norm() for v in values]))
            assert torch.isfinite(norm) and norm.item() > 0, name
            norms[name] = norm.item()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
        optim.step()
        ema.update(net)
        steps.append(dict(loss=loss.item(), gradients=norms))
    assert not torch.equal(before, ema.shadow.occupancy.weight)
    ema.shadow.eval()
    with torch.inference_mode():
        held, held_edge = forward(ema.shadow, {key: value[:1] for key, value in batch.items()}, device)
    assert torch.isfinite(held).all() and torch.isfinite(held_edge).all()
    assert held.shape == (1, 1, ROWS, COLS) and held_edge.shape == held.shape

    test = Frames(root, "test", size=(128, 256))
    csv_bytes = test.info.iloc[:4].to_csv().encode()
    submission = out / "submission.zip"
    audit_report = submit(
        net, DataLoader(Subset(test, range(4)), batch_size=2), device, 0.425, submission, csv_bytes, expected_count=4
    )
    audit_report = audit(submission, csv_bytes, 4)
    report = dict(
        indices=indices,
        depth_step=float(linear[1] - linear[0]),
        backward_grid=[94, 63],
        coverage=coverage,
        double_flip_max_abs=errors,
        steps=steps,
        audit=audit_report,
        seconds=round(time.monotonic() - tick, 2),
    )
    print(json.dumps(report, indent=2))
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
