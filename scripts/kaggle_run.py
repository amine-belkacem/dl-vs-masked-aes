"""Everything a Kaggle notebook has to do, in one command.

The code arrives as a private Kaggle dataset (build/kaggle/dlmask-code.zip,
made by scripts/make_kaggle_bundle.py); the ASCAD files are downloaded on
Kaggle from the official source and checked against the official SHA-256
values by fetch_ascad.py, so nothing heavy is uploaded from my laptop.

In a notebook with a GPU and internet enabled, one cell:

    !python /kaggle/input/dlmask-code/scripts/kaggle_run.py --data desync50 --model cnn_d50 --seeds 0 1 2 3 4 5 6 7 8 9

Every argument after the script name goes to j3_train.py unchanged. The
results end up in /kaggle/working/j3_results_<data>_<model>.zip (Output tab),
to unzip at the root of the repository.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working/code")


def find_bundle() -> Path:
    """The code dataset, wherever Kaggle mounted it (its folder name depends on the dataset slug)."""
    here = Path(__file__).resolve().parents[1]
    if (here / "src" / "dlmask").is_dir():
        return here
    for pyproject in Path("/kaggle/input").rglob("pyproject.toml"):
        if (pyproject.parent / "src" / "dlmask").is_dir():
            return pyproject.parent
    raise SystemExit("dlmask code not found under /kaggle/input")


def run(cmd: list[str]) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=WORK)


def arg_value(args: list[str], name: str) -> str:
    return args[args.index(name) + 1] if name in args else "unknown"


def main() -> None:
    train_args = sys.argv[1:]
    shutil.copytree(find_bundle(), WORK, dirs_exist_ok=True)
    run([sys.executable, "-m", "pip", "install", "-q", "-e", ".", "--no-deps"])
    run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    run([sys.executable, "-u", "scripts/fetch_ascad.py"])  # 4.4 GB download, hashes checked, zip deleted
    run([sys.executable, "-u", "scripts/j3_train.py", *train_args])

    out = Path("/kaggle/working") / f"j3_results_{arg_value(train_args, '--data')}_{arg_value(train_args, '--model')}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in ("results/j3_runs", "build/j3"):
            for f in sorted((WORK / folder).rglob("*")):
                if f.is_file():
                    z.write(f, f.relative_to(WORK).as_posix())
        print(f"{len(z.namelist())} files in {out}")


if __name__ == "__main__":
    main()
