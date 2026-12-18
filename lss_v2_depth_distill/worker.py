import os
import sys
import time
from pathlib import Path

import torch

from cache import Cache, generate
from common import ROOT, data, write
from teacher import Teacher


def main(folder, count, batch, pilot):
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    ds = data.Frames(ROOT, "train")
    cache = Cache(folder)
    teacher = Teacher(cache.m["teacher"], batch=batch)
    start = time.monotonic()
    records = []
    for j in range(rank, count, 2):
        i = j * len(ds) // count if pilot else j
        record = generate(ds, i, cache, teacher, pilot)
        if record:
            records.append(record)
        if (j - rank) % 100 == 0:
            print(rank, j, count, flush=True)
    write(
        folder / f"worker{rank}.json",
        dict(
            seconds=time.monotonic() - start,
            peak=torch.cuda.max_memory_allocated(),
            records=records,
        ),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "pilot")
