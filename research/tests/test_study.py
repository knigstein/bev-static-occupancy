import json
import pytest
from tools.verify_study import verify, REPORT


def test_recorded_comparison():
    assert verify(json.loads(REPORT.read_text())) == pytest.approx(0.60519145)


@pytest.mark.parametrize("error", ["unknown", "leak", "support", "order"])
def test_broken_evidence_is_rejected(error):
    data = json.loads(REPORT.read_text())
    if error == "unknown":
        data["ordered_steps"][0]["counts"]["tn"] += 1
    elif error == "leak":
        data["releases"][-1]["public"] = data["releases"][-1]["val_iou_pct"]
    elif error == "support":
        data["heads"]["overlap"]["cells"] -= 1
    else:
        data["ordered_steps"].reverse()
    with pytest.raises(ValueError):
        verify(data)


def test_bilingual_results_match_report():
    """Catch score drift between the report and the two reader-facing tables."""
    releases = {r["id"]: r for r in json.loads(REPORT.read_text())["releases"]}
    for name in ("README.md", "README.ru.md"):
        lines = (REPORT.parents[1] / name).read_text().splitlines()
        for key in ("C21.5", "C59", "C67", "C68"):
            row = releases[key]
            cells = [
                f"{row[k]:.4f}" if row[k] is not None else "—"
                for k in ("val_iou_pct", "public", "private")
            ]
            (line,) = [line for line in lines if line.startswith(f"| {key} ")]
            values = line.replace("**", "").replace(",", ".").split("|")[2:-1]
            assert [v.strip() for v in values] == cells
