"""Download only public AV2 annotation and pose tables, without sending local data."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET

BASE = "https://argoverse.s3.amazonaws.com/"
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "val"
if SPLIT not in ("train", "val"):
    raise ValueError("expected train or val")
PREFIX = "datasets/av2/sensor/" + SPLIT + "/"
ROOT = "av2" if SPLIT == "val" else "av2_train"
W = Path(os.environ["HIDDEN_WORK"])
FILES = ("annotations.feather", "city_SE3_egovehicle.feather")


def request(name):
    with urllib.request.urlopen(BASE + name, timeout=60) as response:
        data = response.read(16 * 1024 * 1024 + 1)
        if len(data) > 16 * 1024 * 1024:
            raise ValueError("Unexpectedly large table")
        return data


def download(job):
    seq, name = job
    if not re.fullmatch("[a-f0-9-]{36}", seq) or name not in FILES:
        raise ValueError("Unexpected filename")
    p = W / ROOT / seq / name
    if p.is_file():
        return True
    for attempt in range(3):
        try:
            data = request(PREFIX + seq + "/" + name)
            assert data[:6] == b"ARROW1" and data[-6:] == b"ARROW1"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            return True
        except Exception as err:
            if attempt == 2:
                print("failed", seq, name, str(err)[:100], flush=True)
                return False
            time.sleep(attempt + 1)


def run():
    path = W / f"av2_{SPLIT}.xml"
    if not path.exists():
        path.write_bytes(request("?list-type=2&prefix=" + PREFIX + "&delimiter=/"))
    root = ET.fromstring(path.read_bytes())
    names = [
        p.text.removesuffix("/").split("/")[-1]
        for p in root.findall("{*}CommonPrefixes/{*}Prefix")
    ]
    assert len(set(names)) == {"val": 150, "train": 700}[SPLIT]
    jobs = [(seq, key) for seq in names for key in FILES]
    if not all(download(j) for j in jobs[:2]):
        raise RuntimeError("Could not get first public tables")
    with ThreadPoolExecutor(max_workers=4) as pool:
        good = 0
        for i, ok in enumerate(pool.map(download, jobs), 1):
            good += ok
            if i % 25 == 0:
                print(i, good, flush=True)
        assert good == len(jobs)


if __name__ == "__main__":
    run()
