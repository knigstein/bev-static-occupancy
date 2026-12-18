"""Isolate the standalone Kaggle scripts' identically named modules during collection."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent
SOURCES = {
    "lss_v2_bda": "lss_v2_bda",
    "lss_v2_camhead": "lss_v2_camhead",
    "lss_v2_depth_distill": "lss_v2_bda",
    "research": "kaggle_lss",
}


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector):
    if not isinstance(collector, pytest.Module):
        return (yield)
    group = collector.path.relative_to(ROOT).parts[0]
    if group not in SOURCES:
        return (yield)
    names = ("model", "data", "evaluation", "bda")
    saved = {k: sys.modules.pop(k) for k in names if k in sys.modules}
    paths = sys.path.copy()
    sys.path.insert(0, str(ROOT / SOURCES[group]))
    try:
        return (yield)
    finally:
        sys.path[:] = paths
        for key in names:
            sys.modules.pop(key, None)
        sys.modules.update(saved)
