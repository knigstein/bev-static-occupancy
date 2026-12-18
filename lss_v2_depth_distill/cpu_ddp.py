"""Small two-process test of the production loop. No pretrained downloads."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from cache import Cache, generate, manifest
from common import HERE, OUT, ROOT, data, model, read, write
from teacher import Teacher, spec
from test_distill import Mock
from train_ud import restore, run


def shrink():
    model.CHANNELS = 8
    model.Encoder = lambda pretrained: torch.nn.Sequential(torch.nn.Conv2d(3, 8, 8, 8))
    data.H, data.W = 32, 64


def main():
    shrink()
    if "LOCAL_RANK" in os.environ:
        run(OUT / "smoke", int(sys.argv[1]), 300, cpu=True)
        return
    root = ROOT if ROOT.exists() else HERE.parent
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        cache = out / "cache"
        ds = data.Frames(root, "train")
        teacher = Teacher(spec("mock", (140, 280)), "cpu", 2, Mock())
        manifest(cache, teacher.meta)
        c = Cache(cache)
        for i in range(12):
            generate(ds, i, c, teacher)
        cfg = read(HERE / "experiments.json")["defaults"] | dict(
            smoke=True,
            cache=str(cache),
            workers=0,
            epochs=2,
            source=None,
            confidence=True,
            accum=2,
        )
        folder = out / "smoke"
        write(folder / "config.yaml", cfg)
        for limit in [1, 2]:
            jobs = [
                subprocess.Popen(
                    [sys.executable, __file__, str(limit)],
                    env=dict(
                        os.environ,
                        UD_DATA=str(root),
                        UD_OUT=tmp,
                        LOCAL_RANK=str(rank),
                        GLOO_SOCKET_IFNAME="lo0" if sys.platform == "darwin" else "lo",
                    ),
                )
                for rank in range(2)
            ]
            assert [j.wait(timeout=100) for j in jobs] == [0, 0]
            state = restore(folder / "last.pt")
            assert (
                state["epoch"] == limit
                and state["step"] == limit * 3
                and len(state["rng"]) == 2
            )
            assert (folder / "smoke.zip").exists()
        print(read(folder / "metrics.json"))


if __name__ == "__main__":
    main()
