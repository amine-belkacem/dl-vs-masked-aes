"""The loader is tested on a tiny fake file with the ASCAD layout; the real
files are never in CI. A separate test runs on the real file when present."""

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from dlmask.aes import sbox_out  # noqa: E402
from dlmask.ascad import DATA_DIR, load  # noqa: E402

META = np.dtype(
    [("plaintext", "u1", (16,)), ("ciphertext", "u1", (16,)), ("key", "u1", (16,)), ("masks", "u1", (16,)), ("desync", "<u4", (1,))]
)


def _fake_file(path, n=20, key_byte=0x4B, corrupt=False):
    rng = np.random.default_rng(30)
    meta = np.zeros(n, dtype=META)
    meta["plaintext"] = rng.integers(0, 256, (n, 16), dtype=np.uint8)
    meta["key"] = key_byte
    meta["masks"] = rng.integers(0, 256, (n, 16), dtype=np.uint8)
    labels = sbox_out(meta["plaintext"][:, 2], key_byte).astype(np.int64)
    if corrupt:
        labels[3] ^= 1
    with h5py.File(path, "w") as f:
        for group in ("Profiling_traces", "Attack_traces"):
            g = f.create_group(group)
            g["traces"] = rng.integers(-128, 128, (n, 700), dtype=np.int8)
            g["labels"] = labels
            g["metadata"] = meta
    return meta


def test_load_reads_the_target_byte(tmp_path):
    path = tmp_path / "fake.h5"
    meta = _fake_file(path)
    data = load(path, "Attack_traces")
    assert data.key == 0x4B, f"ECHEC octet de cle : obtenu 0x{data.key:02x}, attendu 0x4b"
    assert np.array_equal(data.plaintexts, meta["plaintext"][:, 2]), "ECHEC le chargeur ne lit pas l'octet 2"
    assert data.traces.shape == (20, 700) and data.traces.dtype == np.float32
    assert np.array_equal(data.z, data.labels)


def test_load_rejects_wrong_labels(tmp_path):
    path = tmp_path / "bad.h5"
    _fake_file(path, corrupt=True)
    with pytest.raises(ValueError, match="1 labels differ"):
        load(path, "Profiling_traces")


def test_load_rejects_unknown_group(tmp_path):
    path = tmp_path / "fake.h5"
    _fake_file(path)
    with pytest.raises(ValueError):
        load(path, "Validation")


REAL = DATA_DIR / "ASCAD.h5"


@pytest.mark.skipif(not REAL.exists(), reason="ASCAD.h5 not downloaded (scripts/fetch_ascad.py)")
def test_real_ascad_file():
    # Published facts: 50,000 profiling and 10,000 attack traces of 700 samples,
    # fixed key whose byte 2 is 0xE0 (224).
    prof = load(REAL, "Profiling_traces")
    att = load(REAL, "Attack_traces")
    assert prof.traces.shape == (50_000, 700) and att.traces.shape == (10_000, 700)
    assert prof.key == att.key == 0xE0, f"ECHEC octet de cle : obtenu 0x{prof.key:02x}, attendu 0xe0"
