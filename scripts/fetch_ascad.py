"""Download ASCADv1 (fixed key), check it against the official SHA-256 values, extract it.

Source: ANSSI-FR/ASCAD, ATMEGA_AES_v1/ATM_AES_v1_fixed_key/Readme.md (BSD licence).
The archive is about 4.2 GB. By default only the three 700-sample databases
are extracted (ASCAD.h5, ASCAD_desync50.h5, ASCAD_desync100.h5, 47 MB each). The 5.6 GB raw traces are extracted only with --raw, for the
simulated shuffling of milestone 4.

    python scripts/fetch_ascad.py             # -> data/ascad_v1_fixed/
    python scripts/fetch_ascad.py --raw       # also ATMega8515_raw_traces.h5
    python scripts/fetch_ascad.py --variable  # -> data/ascad_v1_variable/, 3 x 418 MB, no archive

Nothing here is committed: data/ is in .gitignore.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "ascad_v1_fixed"

URL = "https://www.data.gouv.fr/api/1/datasets/r/e7ab6f9e-79bf-431f-a5ed-faf0ebe9b08e"
ZIP_NAME = "ASCAD_data.zip"
ZIP_SHA256 = "a6884faf97133f9397aeb1af247dc71ab7616f3c181190f127ea4c474a0ad72c"

# Official hashes of the extracted files (same Readme).
MEMBERS = {
    "ASCAD_databases/ASCAD.h5": "f56625977fb6db8075ab620b1f3ef49a2a349ae75511097505855376e9684f91",
    "ASCAD_databases/ASCAD_desync50.h5": "8716a01d4aea2df0650636504803af57dd597623854facfa75beae5a563c0937",
    "ASCAD_databases/ASCAD_desync100.h5": "f6b9e967af287e82f0a152320e58f8f0ded35cd74d499b5f7b1505a5ce338b8e",
}
# Variable-key campaign: the extracted databases are published as plain .h5 files
# (ATM_AES_v1_variable_key/Readme.md), so no 71 GB raw download is needed.
VARIABLE_DEST = ROOT / "data" / "ascad_v1_variable"
VARIABLE = {
    "ascad-variable.h5": (
        "https://www.data.gouv.fr/api/1/datasets/r/b4ace767-c2a4-4db4-8e01-4527b5b91f00",
        "d834da6ca5a288c4ba5add8e336845270a055d6eaf854dcf2f325a2eb6d7de06",
    ),
    "ascad-variable-desync50.h5": (
        "https://www.data.gouv.fr/api/1/datasets/r/4ad6d44a-f6de-483f-807f-d0ccab76d2a9",
        "0fa048bf42b9d8bbf9514770072c070175637e1b6fb6da370e2b020b1ecca673",
    ),
    "ascad-variable-desync100.h5": (
        "https://www.data.gouv.fr/api/1/datasets/r/f1936388-71be-408f-b8ec-472bb3398e39",
        "cb82c553b84c29454ea23ec043730ed845e17c2a0e261853afc11e028fdf2710",
    ),
}
RAW_MEMBER = (
    "ASCAD_databases/ATMega8515_raw_traces.h5",
    "51e722f6c63a590ce2c4633c9a9534e8e1b22a9cde8e4532e32c11ac089d4625",
)
CHUNK = 1 << 22  # 4 MiB


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def download(url: str, target: Path) -> None:
    """Stream to a .part file and rename at the end, so a cut download never looks complete."""
    part = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "dl-vs-masked-aes data fetch"})
    with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as out:
        total = int(response.headers.get("Content-Length", 0))
        done, next_report = 0, 0.0
        while block := response.read(CHUNK):
            out.write(block)
            done += len(block)
            if total and done / total >= next_report:
                print(f"  {done / 1e9:.2f} / {total / 1e9:.2f} GB", flush=True)
                next_report += 0.1
    part.replace(target)


def find_member(archive: zipfile.ZipFile, suffix: str) -> zipfile.ZipInfo:
    """The archive has a top-level folder; match on the path suffix and refuse anything unsafe."""
    for info in archive.infolist():
        path = PurePosixPath(info.filename)
        if path.is_absolute() or ".." in path.parts:
            raise RuntimeError(f"unsafe path in archive: {info.filename}")
        if info.filename.endswith(suffix):
            return info
    raise RuntimeError(f"{suffix} not found in the archive")


def extract(archive_path: Path, members: dict[str, str]) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        for suffix, expected in members.items():
            target = DEST / PurePosixPath(suffix).name
            if target.exists() and sha256_of(target) == expected:
                print(f"{target.name}: already there, hash OK")
                continue
            info = find_member(archive, suffix)
            print(f"extracting {target.name} ({info.file_size / 1e9:.2f} GB)")
            with archive.open(info) as src, open(target, "wb") as dst:
                while block := src.read(CHUNK):
                    dst.write(block)
            got = sha256_of(target)
            if got != expected:
                target.unlink()
                raise RuntimeError(f"{target.name}: SHA-256 {got} != official {expected}")
            print(f"{target.name}: hash OK")


def fetch_variable() -> int:
    VARIABLE_DEST.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in VARIABLE.items():
        target = VARIABLE_DEST / name
        if not target.exists():
            print(f"downloading {name}")
            download(url, target)
        got = sha256_of(target)
        if got != expected:
            print(f"ERROR: {name} SHA-256 {got} != official {expected}", file=sys.stderr)
            return 1
        print(f"{name}: hash OK")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", action="store_true", help="also extract the 5.6 GB raw traces")
    parser.add_argument("--keep-zip", action="store_true", help="keep the 4.2 GB archive after extraction")
    parser.add_argument("--variable", action="store_true", help="fetch the variable-key databases instead")
    args = parser.parse_args()
    if args.variable:
        return fetch_variable()

    DEST.mkdir(parents=True, exist_ok=True)
    archive_path = DEST / ZIP_NAME
    members = dict(MEMBERS)
    if args.raw:
        members[RAW_MEMBER[0]] = RAW_MEMBER[1]

    already = all((DEST / PurePosixPath(m).name).exists() for m in members)
    if not already or archive_path.exists():
        if not archive_path.exists():
            print(f"downloading {URL}")
            download(URL, archive_path)
        got = sha256_of(archive_path)
        if got != ZIP_SHA256:
            print(f"ERROR: {ZIP_NAME} SHA-256 {got} != official {ZIP_SHA256}", file=sys.stderr)
            return 1
        print(f"{ZIP_NAME}: hash OK")
        extract(archive_path, members)
        if not args.keep_zip:
            archive_path.unlink()
    else:
        for m, expected in members.items():
            path = DEST / PurePosixPath(m).name
            if sha256_of(path) != expected:
                print(f"ERROR: {path.name} does not match its official hash", file=sys.stderr)
                return 1
        print("all files present, hashes OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
