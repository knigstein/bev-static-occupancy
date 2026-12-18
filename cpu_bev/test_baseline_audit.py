import io
import zipfile

import numpy as np
import pytest

from . import baseline_audit


def test_export_rejects_reordered_rows():
    buf = io.BytesIO()
    np.savez(buf, prob=np.zeros((2, 188, 126), dtype="f2"), frame=[20, 10])
    rows = [{"header_ts": "10"}, {"header_ts": "20"}]
    with pytest.raises(ValueError, match="Frame order"):
        baseline_audit.verify_npz(buf, "prob", rows, "val")


def test_matches_binary_archive(tmp_path, monkeypatch):
    info_csv = tmp_path / "autonomy_yandex_dataset_test" / "info.csv"
    info_csv.parent.mkdir()
    info_csv.write_text("test\n")
    monkeypatch.setattr(baseline_audit, "ROOT", tmp_path)
    monkeypatch.setattr(
        baseline_audit,
        "rows",
        lambda split: [{"predicted_occupancy_grid": "0.npy"}],
    )
    truth = np.zeros((1, 188, 126), dtype="i4")
    truth[0, 5, 6] = 1
    buf = io.BytesIO()
    np.save(buf, truth)
    path = tmp_path / "sample.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("info.csv", info_csv.read_bytes())
        z.writestr("predicted_static_grids/0.npy", buf.getvalue())
    pred = np.zeros((188, 126), dtype=bool)
    pred[7, 8] = True
    report = baseline_audit.compare_zip(lambda i, name: pred, path)
    assert report["added"] == report["removed"] == report["changed_frames"] == 1
    assert report["changed_cells"] == 2
