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


@dataclass(frozen=True)
class AscadSet:
    traces: np.ndarray  # (N, 700) float32
    plaintexts: np.ndarray  # (N,) uint8, byte TARGET_BYTE
    labels: np.ndarray  # (N,) uint8, z
    masks: np.ndarray  # (N, 16) uint8
    key: int  # key byte TARGET_BYTE (fixed key)

    @property
    def z(self) -> np.ndarray:
        return sbox_out(self.plaintexts, self.key)


def load(path: Path | str, group: str) -> AscadSet:
    """Read one group ('Profiling_traces' or 'Attack_traces') and check its consistency."""
    import h5py  # imported here so the rest of the package works without it

    if group not in ("Profiling_traces", "Attack_traces"):
        raise ValueError(f"unknown group {group!r}")
    with h5py.File(path, "r") as f:
        g = f[group]
        traces = g["traces"][:].astype(np.float32)
        labels = g["labels"][:]
        meta = g["metadata"][:]

    keys = meta["key"][:, TARGET_BYTE]
    if not np.all(keys == keys[0]):
        raise ValueError(f"{path}: key byte {TARGET_BYTE} is not fixed in {group}")
    key = int(keys[0])
    plaintexts = meta["plaintext"][:, TARGET_BYTE].astype(np.uint8)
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
