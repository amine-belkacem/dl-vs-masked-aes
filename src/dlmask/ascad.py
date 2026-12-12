"""Loader for ASCADv1 (ANSSI/CEA, BSD licence) and the facts about it I checked myself.

File layout (ASCAD.h5, ASCAD_desync50.h5, ASCAD_desync100.h5):
    Profiling_traces/{traces (50000, 700) int8, labels (50000,), metadata}
    Attack_traces/{traces (10000, 700) int8, labels (10000,), metadata}
    metadata fields: plaintext, ciphertext, key, masks (16 bytes each), desync

Target: z = Sbox(p[2] XOR k[2]). The labels of the file are exactly that
(checked on all 60,000 traces by scripts/j1_ascad_classical.py).

Which of the 16 mask bytes protects z is not written in the file. I found it
by SNR (scripts/j1_ascad_classical.py, figure j1_snr.png): z XOR masks[0]
and masks[0] leak strongly, so masks[0] is r[2], the mask of byte 2, i.e. the
stored masks start at byte 2. masks[15] (r_out in the ASCAD paper) forms a
second, weaker pair.

The variable-key files are laid out differently, which I checked on the files
before writing any attack for them: 200,000 profiling traces with a fresh
random key each, 100,000 attack traces under one key, 1,400 samples, and 18
mask bytes stored from byte 0 (masks[0] and masks[1] are always 0, bytes 0 and
1 being unprotected), so r[2] is masks[2] and r_out masks[17]. The shares leak
less there: SNR 1.5 and 1.1, against 6.3 and 1.3 in the fixed-key files.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .aes import sbox_out

TARGET_BYTE = 2
MASK_R2 = 0  # index in metadata["masks"] of r[2]
MASK_ROUT = 15  # index of r_out

# DLMASK_DATA_DIR points elsewhere when the files are not in the repository (Kaggle input folder)
DATA_DIR = Path(os.environ.get("DLMASK_DATA_DIR", Path(__file__).resolve().parents[2] / "data" / "ascad_v1_fixed"))
VARIABLE_DIR = Path(__file__).resolve().parents[2] / "data" / "ascad_v1_variable"

DATASETS = {
    "desync0": DATA_DIR / "ASCAD.h5",
    "desync50": DATA_DIR / "ASCAD_desync50.h5",
    "desync100": DATA_DIR / "ASCAD_desync100.h5",
    "var_desync0": VARIABLE_DIR / "ascad-variable.h5",
    "var_desync50": VARIABLE_DIR / "ascad-variable-desync50.h5",
    "var_desync100": VARIABLE_DIR / "ascad-variable-desync100.h5",
}


@dataclass(frozen=True)
class AscadSet:
    traces: np.ndarray  # (N, n_samples) float32
    plaintexts: np.ndarray  # (N,) uint8, byte TARGET_BYTE (XORed with the key when it varies, see load)
    labels: np.ndarray  # (N,) uint8, z
    masks: np.ndarray  # (N, 16) or (N, 18) uint8
    key: int  # key byte TARGET_BYTE, or 0 when the keys vary

    @property
    def z(self) -> np.ndarray:
        return sbox_out(self.plaintexts, self.key)

    @property
    def r2(self) -> np.ndarray:
        """The mask that protects z, whichever way the file stores its masks."""
        return self.masks[:, MASK_R2 + self.masks.shape[1] - 16]


def load(path: Path | str, group: str) -> AscadSet:
    """Read one group ('Profiling_traces' or 'Attack_traces') and check its consistency.

    When the key byte changes from trace to trace, the plaintext byte returned is
    p XOR k and the key is 0. Sbox((p XOR k) XOR 0) is the same z, so the key
    ranking, the validation split and every attack work unchanged: "recovering
    key 0" on these traces is exactly as hard as recovering the real keys.
    """
    import h5py  # imported here so the rest of the package works without it

    if group not in ("Profiling_traces", "Attack_traces"):
        raise ValueError(f"unknown group {group!r}")
    with h5py.File(path, "r") as f:
        g = f[group]
        traces = g["traces"][:].astype(np.float32)
        labels = g["labels"][:]
        meta = g["metadata"][:]

    if meta["masks"].shape[1] not in (16, 18):
        raise ValueError(f"{path}: unexpected number of mask bytes {meta['masks'].shape[1]}")
    keys = meta["key"][:, TARGET_BYTE].astype(np.uint8)
    plaintexts = meta["plaintext"][:, TARGET_BYTE].astype(np.uint8)
    if np.all(keys == keys[0]):
        key = int(keys[0])
    else:
        key, plaintexts = 0, plaintexts ^ keys
    expected = sbox_out(plaintexts, key)
    n_bad = int(np.sum(labels != expected))
    if n_bad:
        raise ValueError(f"{path}: {n_bad} labels differ from Sbox(p[2] ^ k[2]) in {group}")
    return AscadSet(
        traces=traces,
        plaintexts=plaintexts,
        labels=labels.astype(np.uint8),
        masks=meta["masks"].astype(np.uint8),
        key=key,
    )
