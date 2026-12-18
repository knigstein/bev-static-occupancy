import numpy as np
import pytest
import cv2

from .data import adjacent, ensemble, preview_v2, MODELS
from .geometry import H, W, DX, DY, Pose, warp, register, fuse
from .run import counts, compare
from .places import shortlist
from .pack_val import pack


def test_ignore_and_threshold():
    g = np.array([1, 1, 0, 0, 255, 255])
    p = np.array([0.365, 0.1, 0.1, 0.9, 0.99, 0.0])
    assert counts(p, g, 0.365).tolist() == [1, 1, 1]
    stats = compare({1: p}, {1: p}, {1: g}, [1], 0.365)
    assert stats["delta"] == stats["ceiling_at_fixed_threshold"] == 0


def test_group_and_time_boundaries():
    def row(t, ride="a"):
        return dict(rover="x", ride_date="d", ride_time=ride, message_ts=10**18 + t)

    info = [row(2000000000), row(0), row(4000000001), row(5, "b")]
    assert adjacent(info, range(4), 2) == [(2.0, 1, 0)]
    assert adjacent(info, [1, 2], 2) == []


def test_warp_convention_and_inverse():
    a = np.zeros((H, W), "f4")
    a[4, 62] = 1
    t = Pose(3 * DX, -2 * DY, 0)
    b = warp(a, t)
    assert b[7, 60] == 1
    assert np.array_equal(warp(b, t.inverse()), a)
    t = Pose(10, -0.7, -3)
    np.testing.assert_allclose(t.inverse().matrix() @ t.matrix(), np.eye(3), atol=1e-9)


def test_identify_shift_and_yaw():
    rnd = np.random.default_rng(42)
    src = cv2.resize(rnd.random((24, 16), dtype="f4"), (W, H))
    # Later vehicle moved along a shallow arc.
    target = warp(src, Pose(12, 0.4, 4))
    h = register(target, src, dt=1.0)
    assert abs(h.x - 12) < 1 and abs(h.y - 0.4) < 1 and abs(h.yaw - 4) <= 1
    assert h.margin > 0.035


def test_bad_pose_ignored_and_unknown_preserved():
    p = np.full((H, W), 0.37, "f4")
    src = np.full((H, W), 255, "u1")
    assert register(p, src) is None
    src[:60, :50] = 1
    assert np.array_equal(fuse(p, [(src, Pose(0, 0, 0, 0.98, 0.001), False)]), p)
    q = fuse(p, [(src, Pose(0, 0, 0, 0.9, 0.2), False)])
    assert (q[src == 1] > p[src == 1]).all()
    assert np.array_equal(q[src == 255], p[src == 255])
    assert np.array_equal(p, fuse(p, []))


def test_place_vote_dedup(monkeypatch):
    from . import places

    h = np.arange(80).reshape(10, 8)
    monkeypatch.setattr(places, "hashes", lambda row: h)
    keys = np.sort(np.r_[h.ravel() * 4 + 3, h[:4].ravel() * 4 + 1])
    assert shortlist(keys, 4, {}) == [3]


def test_pack_and_order_checks(tmp_path):
    ids = np.array([21, 22])
    info = [dict(header_ts=i) for i in ids]
    p = np.zeros((2, H, W), "f4")
    for j, model in enumerate(MODELS):
        d = tmp_path / model
        d.mkdir(parents=True)
        np.savez(d / "val_probabilities.npz", probs=p + j / 2, frame=ids)
    out = tmp_path / "combined.npz"
    pack(tmp_path, out, 2)
    for path in [out, tmp_path]:
        q = ensemble(path, info, "val", [1])
        np.testing.assert_allclose(q[1], 0.425)
        with pytest.raises(ValueError, match="order"):
            ensemble(path, info[::-1], "val", [1])
    np.savez(tmp_path / MODELS[1] / "val_probabilities.npz", probs=p, frame=ids[::-1])
    with pytest.raises(ValueError, match="order"):
        pack(tmp_path, tmp_path / "bad.npz", 2)


def test_incomplete_zip_preview(tmp_path):
    import zipfile

    p = np.full((1, 1, H, W), 0.47, "f4")
    file = tmp_path / "one.npz"
    np.savez(file, prob=p, frame=np.array([77]))
    export = tmp_path / "partial.zip"
    with zipfile.ZipFile(export, "w") as z:
        z.write(file, MODELS[0] + "/val_probabilities.npz")
        z.writestr("unfinished", bytes(2048))
    export.write_bytes(export.read_bytes()[:-1024])
    info = [dict(header_ts=77)]
    assert np.array_equal(preview_v2(export, info, [0])[0], p[0, 0])
    with pytest.raises(ValueError, match="Incomplete"):
        ensemble(export, info, "val", [0])


def test_validation_flow(monkeypatch):
    from . import run

    parts = ["select", "select", "calibrate", "audit", "overlap"]
    info = [
        dict(rover=str(i), ride_date="x", ride_time="t", message_ts=i, index=i)
        for i in range(5)
    ]
    monkeypatch.setattr(run, "roles", lambda *_: parts)
    monkeypatch.setattr(run, "rows", lambda *_: info)
    p = np.array([[0.33, 0.32, 0.5, 0.1, 0.95]], "f4")
    seen = []

    def label(row):
        seen.append(row["index"])
        return np.array([[1, 0, 1, 0, 255]])

    monkeypatch.setattr(run, "gt", label)
    monkeypatch.setattr(
        run, "ensemble", lambda path, info, split, ids: {i: p for i in ids}
    )
    first = run.evaluate(None, "temporal", 10, False)
    assert seen == [0, 1] and "final" not in first
    assert first["select_uncertainty"]["paired_95"] == [0, 0]
    res = run.evaluate(None, "temporal", 10, True)
    assert res["threshold"] == 0.33
    assert res["final"]["audit"]["vs_calibrated"] == 0
    with pytest.raises(ValueError, match="Proxy"):
        run.evaluate(None, "temporal", 10, True, "dummy")


def test_registration_flat_and_no_overlap():
    assert register(np.zeros((H, W), "f4"), np.full((H, W), 0.5, "f4"), dt=1) is None
    a = np.full((H, W), 0.6, "f4")
    b = np.full((H, W), 0.2, "f4")
    result = fuse(a, [(b, Pose(10 * DX, 0, 0, 0.99, 0.2), True)])
    assert np.array_equal(result[:10], a[:10])
    assert result[20, 62] < a[20, 62]
