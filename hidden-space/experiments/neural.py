"""Small two-head BEV CNN trained on all available tiles, no best-checkpoint selection."""

import os
import sys
from time import monotonic
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import W, T, get
from fit import arr, split, FAMILIES

torch.set_num_threads(int(os.environ.get("HIDDEN_THREADS", "1")))
EPOCHS = 10
BATCH = 48
SEEDS = (103, 307, 601)
WIDTH = 24


def normalize(name, train):
    data = []
    for key in FAMILIES[name]:
        block = arr(key)
        # Estimate training moments from a deterministic subset and clip outliers.
        sample = (
            block[np.flatnonzero(train)[::6]].reshape(-1, block.shape[-1]).astype(float)
        )
        mu = sample.mean(0).astype("f")
        sd = np.maximum(sample.std(0), 0.1).astype("f")
        data.append((mu, sd))
    return data


def inputs(name, norm):
    n = len(arr("C"))
    out = np.empty((n, T, sum(len(m) for m, _ in norm)), "f")
    c = 0
    for k, (mu, sd) in zip(FAMILIES[name], norm):
        out[:, :, c : c + len(mu)] = np.clip((arr(k) - mu) / sd, -6, 6)
        c += len(mu)
    return torch.from_numpy(out.reshape(n, 20, 16, c))


def net(dim):
    def layer(inp, dilation):
        return [
            nn.Conv2d(inp, WIDTH, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(WIDTH),
            nn.SiLU(),
        ]

    return nn.Sequential(
        nn.Conv2d(dim, WIDTH, 1, bias=False),
        nn.BatchNorm2d(WIDTH),
        nn.SiLU(),
        *layer(WIDTH, 1),
        *layer(WIDTH, 1),
        *layer(WIDTH, 2),
        nn.Conv2d(WIDTH, 2, 1),
    ).to(memory_format=torch.channels_last)


def predict(x, test, model, neutral=None):
    model.eval()
    out = []
    with torch.inference_mode():
        for batch in torch.split(test, 64):
            z = x[batch]
            if neutral is not None:
                z[:, :, :, -6:] = neutral
            out.append(model(z.permute(0, 3, 1, 2)).reshape(len(batch), 2, T).numpy())
    return np.concatenate(out)


def train_one(name, x, y, mask, norm, train, test, seed, mode):
    clock = monotonic()
    torch.manual_seed(seed)
    model = net(x.size(-1))
    steps = EPOCHS * ((len(train) + BATCH - 1) // BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.0035, total_steps=steps, pct_start=0.12
    )
    pos = torch.tensor([[12.0], [48.0]])
    history = []
    for epoch in range(EPOCHS):
        model.train()
        loss_all = 0.0
        for b in torch.split(train[torch.randperm(len(train))], BATCH):
            opt.zero_grad(set_to_none=True)
            pred = model(x[b].permute(0, 3, 1, 2)).reshape(len(b), 2, T)
            loss = F.binary_cross_entropy_with_logits(
                pred, y[b], pos_weight=pos, reduction="none"
            )
            loss = (loss * mask[b]).sum() / (2 * mask[b].sum())
            loss.backward()
            opt.step()
            sched.step()
            loss_all += loss.item() * len(b)
        history.append(loss_all / len(train))
        print(
            mode,
            name,
            seed,
            epoch + 1,
            round(history[-1], 5),
            round(monotonic() - clock, 2),
            flush=True,
        )
    out = predict(x, test, model)
    z = dict(current=out[:, 0], future=out[:, 1], loss=history)
    if name == "M":
        mu, sd = norm[-1]
        neutral = torch.from_numpy(np.clip(-mu / sd, -6, 6))
        alt = predict(x, test, model, neutral)
        z["cv_current"] = alt[:, 0]
        z["cv_future"] = alt[:, 1]
    np.savez(W / f"cnn_{mode}_{name}_{seed}.npz", **z)
    torch.save(model.state_dict(), W / f"cnn_{mode}_{name}_{seed}.pt")


def run(mode, names, seeds):
    tr, te = split(mode)
    train = torch.from_numpy(np.flatnonzero(tr))
    test = torch.from_numpy(np.flatnonzero(te))
    y = torch.from_numpy(
        np.stack([get(tag, "y")["y"] for tag in ("labels", "future")], axis=1).astype(
            "f"
        )
    )
    mask = torch.from_numpy(arr("available")[:, None, :].astype("f"))
    for name in names:
        pending = [s for s in seeds if not (W / f"cnn_{mode}_{name}_{s}.npz").exists()]
        if not pending:
            continue
        norm = normalize(name, tr)
        x = inputs(name, norm)
        for seed in pending:
            train_one(name, x, y, mask, norm, train, test, seed, mode)
        del x


if __name__ == "__main__":
    for seed in map(int, sys.argv[1:] or SEEDS):
        run("held", ["G", "H", "V", "M"], [seed])
