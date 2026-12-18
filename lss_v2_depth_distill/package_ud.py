"""Build the small Kaggle input from an explicit allowlist."""

from pathlib import Path
import zipfile

src = Path(__file__).resolve().parent
repo = src.parent
paths = [
    src / n
    for n in (
        "README.md",
        "da3.txt",
        "requirements.txt",
        "experiments.json",
        "common.py",
        "cache.py",
        "teacher.py",
        "targets.py",
        "student.py",
        "scoring.py",
        "train_ud.py",
        "worker.py",
        "run.py",
        "ensemble.py",
        "prepare.py",
        "test_distill.py",
        "cpu_ddp.py",
    )
]
paths += [
    repo / "lss_v2_bda" / n for n in ("model.py", "data.py", "evaluation.py", "bda.py")
]
paths.append(repo / "reports/depth_distill/KAGGLE_COMMANDS.md")
if __name__ == "__main__":
    dest = repo / "ud_md_bev.zip.bin"
    tmp = dest.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w") as archive:
        for path in paths:
            archive.writestr(
                zipfile.ZipInfo(path.relative_to(repo).as_posix()),
                path.read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
            )
    with zipfile.ZipFile(tmp) as archive:
        if archive.testzip() is not None:
            raise ValueError("bad archive")
    tmp.replace(dest)
    print(dest, dest.stat().st_size)
