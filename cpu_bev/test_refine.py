import io
import zipfile
import numpy as np
import pytest

from .align import photo_scores, pick
from .compare import mask_project
from .correct import from_prior
from .refine import folds, temporal, evaluate
from .submit import verify_report, write_checked


def test_disjoint_group_folds():
    info = [{"rover": str(i // 2), "ride_date": "2025-01-01"} for i in range(20)]
    visited = []
    for learn, held in folds(list(range(len(info))), info):
        assert not {i // 2 for i in learn} & {i // 2 for i in held}
        visited += held
    assert sorted(visited) == list(range(len(info)))


def test_mask_projection_always_preserves_baseline():
    p = np.linspace(0, 1, 100)
    b = np.arange(100) % 2 == 1
    result = mask_project(p, b)
    assert np.array_equal(result >= 0.365, b)
    assert result.min() >= 0 and result.max() <= 1


def test_prior_unknown():
    p = np.zeros((188, 126), "f4")
    a = np.zeros((2, 12, 18), "f4")
    outputs = from_prior(p, a)
    assert all(np.isfinite(v).all() for v in outputs)


def test_rays_and_best_pose():
    bundle = np.array([[0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0]], dtype="f4").T
    a = np.array([0.0, 3.0])
    v = photo_scores(bundle, a, a, a)
    assert v[0] > v[1]
    r = dict(i=2, j=3, photo=0.5, corr=0.6, support=50, n=32, yaw=0)
    assert pick([r, dict(r, j=7, photo=0.15)])[2]["j"] == 3


def test_weak_pose_suppressed():
    p = {0: np.full((188, 126), 0.3, "f4"), 1: np.full((188, 126), 0.6, "f4")}
    h = dict(x=0, y=0, yaw=0, score=0.71, margin=0.001)
    logs = [dict(i=0, j=1, pose=h)]
    assert np.array_equal(temporal(p, logs, "strict")[0], p[0])
    assert temporal(p, logs, "broad")[0][50, 62] > 0.3
    h["score"] = 0.45
    assert np.array_equal(temporal(p, logs, "broad")[0], p[0])


def test_threshold_only_from_calibrate():
    p = {i: np.array([0.350, 0.360]) for i in range(4)}
    g = {i: np.array([0, 1]) for i in range(4)}
    info = [dict(rover=str(i), ride_date="d") for i in range(4)]
    parts = dict(calibrate=[0, 1], audit=[2, 3], all_val=list(range(4)))
    a = evaluate(p, p, g, parts, info)
    g[2] = g[3] = np.array([0, 0])
    b = evaluate(p, p, g, parts, info)
    assert a["threshold"] == b["threshold"] == 0.36
    assert b["all_val"]["beyond_calibration"] == 0


def test_no_proxy_submission():
    with pytest.raises(ValueError):
        verify_report(dict(control="65/35 proxy"))
    with pytest.raises(ValueError):
        verify_report(
            dict(control="45/25/30", overlap_oof=True, all_val=dict(delta=0.00299))
        )


def test_submission_roundtrip(tmp_path):
    dest = tmp_path / "tiny.zip"
    csv = b"predicted_occupancy_grid\npath/x.npy\n"
    info = [dict(predicted_occupancy_grid="path/x.npy")]
    q = {0: np.full((188, 126), 0.365, "f4")}
    write_checked(dest, csv, info, q, 0.365)
    with zipfile.ZipFile(dest) as z:
        assert z.read("info.csv") == csv
        a = np.load(io.BytesIO(z.read("predicted_static_grids/x.npy")))
        assert a.dtype == np.int32 and a.shape == (1, 188, 126) and a.min() == 1
    with pytest.raises(FileExistsError):
        write_checked(dest, csv, info, q, 0.365)


def test_test_export_order_and_reference(tmp_path):
    from .pack_val import pack, MODELS

    info = [dict(predicted_occupancy_grid=f"path/{i}.npy", header_ts=i) for i in [4, 9]]
    csv = b"predicted_occupancy_grid,header_ts\npath/4.npy,4\npath/9.npy,9\n"
    q = np.stack([np.zeros((188, 126), "f4"), np.ones((188, 126), "f4")])
    write_checked(
        tmp_path / "submission_v2_fb_e2_45_25_30_0365.zip", csv, info, q, 0.365
    )
    for name in MODELS:
        path = tmp_path / name
        path.mkdir(parents=True)
        np.savez(path / "test_probabilities_tta.npz", prob=q)
    pack(tmp_path, tmp_path / "result.npz", 2, True)
    with np.load(tmp_path / "result.npz") as z:
        assert z["frame"].tolist() == [4, 9]
        np.testing.assert_allclose(z["prob"], q)
    np.savez(tmp_path / MODELS[0] / "test_probabilities_tta.npz", prob=q[::-1])
    with pytest.raises(ValueError, match="Reference disagreement"):
        pack(tmp_path, tmp_path / "bad.npz", 2, True)
