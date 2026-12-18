"""Two CPU optimizer steps, production-grid coverage and a four-row test submission."""
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader, Subset
from torch.utils.data._utils.collate import default_collate

from data import Frames, mirror
from evaluation import ZONES, forward, objective, submit
from model import COLS, ROWS, Config, LSS, cells, projection, row_centers


def main():
    tick = time.monotonic()
    out = Path(__file__).resolve().parent / "smoke"
    out.mkdir(exist_ok=True)
    root = out.parents[1]
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = torch.device("cpu")
    indices = [0, 1000, 2000, 3000]
    frames = Frames(root, "train", size=(96, 192))
    batch = default_collate([frames[i] for i in indices])
    net = LSS(Config(), pretrained=False)
    # Exercise the same projector with the production stride-8 lattice and z filter.
    _, _, _, index = projection(batch["k"], batch["t"], batch["hw"], 40, 80, net.depths)
    coverage = torch.bincount(index, minlength=4 * ROWS * COLS).reshape(4, ROWS, COLS) > 0
    x = row_centers()
    fractions = {}
    for lo, hi in (*ZONES, (120, 150)):
        values = coverage[:, (x >= lo) & (x < hi)].float().mean((1, 2))
        assert values.min() > 0
        fractions[f"{lo}-{hi}"] = values.tolist()
    row, col = cells(torch.tensor([.01, 149.99]), torch.tensor([-49.99, 49.99]))
    assert row.tolist() == [0, 187] and col.tolist() == [0, 125]

    single = mirror(batch)
    # Independent single-reflection projection check for a 3-D point per view.
    point = torch.tensor([50., 5., 1., 1.])
    def project(b, pt):
        p = (b["k"].float() @ b["t"][..., :3, :]) @ pt
        return p[..., :2] / p[..., 2:]
    uv = project(batch, point)[:, [0, 1, 3, 2]]
    uv[..., 0] = single["hw"][..., 1] - 1 - uv[..., 0]
    torch.testing.assert_close(project(single, point * torch.tensor([1, -1, 1, 1])), uv, atol=.002, rtol=1e-5)
    twice = mirror(single)
    errors = {k: (v.double() - twice[k].double()).abs().max().item() for k, v in batch.items()}
    assert max(errors.values()) <= 1e-5

    optim = torch.optim.AdamW(net.parameters(), lr=1e-4)
    steps = []
    for i in (0, 2):
        small = {k: v[i:i+2] for k, v in batch.items()}
        optim.zero_grad(set_to_none=True)
        logits = forward(net, small, device)
        loss = objective(logits, small["grid"])
        assert torch.isfinite(logits).all() and torch.isfinite(loss)
        loss.backward()
        norms = {}
        for name, module in (("backbone", net.backbone), ("depth", net.depth_head.depth),
                             ("calibration", net.depth_head.calibration), ("decoder", net.bev_decoder)):
            norm = torch.nn.utils.clip_grad_norm_(module.parameters(), float("inf"), error_if_nonfinite=True)
            assert norm.item() > 0
            norms[name] = norm.item()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
        optim.step()
        steps.append(dict(loss=loss.item(), gradients=norms))

    test = Frames(root, "test", size=(96, 192))
    csv_bytes = test.info.iloc[:4].to_csv().encode()
    audit = submit(net, DataLoader(Subset(test, range(4)), batch_size=2), device, .425,
                   out / "submission.zip", csv_bytes, expected_count=4)
    report = dict(indices=indices, coverage=fractions, double_flip_max_abs=errors, steps=steps,
                  audit=audit, seconds=round(time.monotonic() - tick, 2))
    print(json.dumps(report, indent=2))
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
