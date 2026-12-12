"""Pack the code that Kaggle needs into build/kaggle/dlmask-code.zip.

The repository is private, so a Kaggle notebook cannot clone it. The zip is
uploaded as a private Kaggle dataset; scripts/kaggle_run.py, run from a
notebook, installs it, downloads ASCAD on Kaggle and trains.

    python scripts/make_kaggle_bundle.py
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "kaggle" / "dlmask-code.zip"
FILES = ["pyproject.toml", "LICENSE", "scripts/j3_train.py", "scripts/fetch_ascad.py", "scripts/kaggle_run.py",
         "scripts/j3_classical.py", "scripts/j1_ascad_classical.py",
         "scripts/j3_select.py"]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sources = [ROOT / f for f in FILES] + sorted((ROOT / "src" / "dlmask").glob("*.py"))
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sources:
            z.write(path, path.relative_to(ROOT).as_posix())
    print(f"{OUT} ({OUT.stat().st_size / 1024:.0f} KiB, {len(sources)} files)")


if __name__ == "__main__":
    main()
