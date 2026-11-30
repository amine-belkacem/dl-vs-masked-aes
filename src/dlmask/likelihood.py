"""From per-trace probabilities of z to per-key scores.

Any profiled attack (templates now, neural networks next) produces, for each
attack trace t, a distribution over the 256 values of z = Sbox(p XOR k). The
score of a key guess k after n traces is the log-likelihood

    score_n(k) = sum_{t <= n} log P(z = Sbox(p_t XOR k) | trace t)

which is the maximum-likelihood key under independent traces and a uniform
prior on z. Keeping this in one place means the templates and the networks
are ranked by exactly the same code.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .aes import N_KEYS, sbox_out

LOG_FLOOR = -700.0  # exp(-700) ~ 1e-304: keeps log(0) out of the sums


def scores_from_log_probs(log_probs: np.ndarray, plaintexts: np.ndarray, checkpoints: Sequence[int]) -> np.ndarray:
    """log_probs (N, 256) over z -> key scores (len(checkpoints), 256)."""
    log_probs = np.maximum(np.asarray(log_probs, dtype=np.float64), LOG_FLOOR)
    checkpoints = list(checkpoints)
    if log_probs.ndim != 2 or log_probs.shape[1] != N_KEYS:
        raise ValueError(f"log_probs must be (N, 256), got {log_probs.shape}")
    if checkpoints[-1] > log_probs.shape[0]:
        raise ValueError(f"checkpoint {checkpoints[-1]} exceeds {log_probs.shape[0]} traces")

    n = checkpoints[-1]
    keys = np.arange(N_KEYS, dtype=np.uint8)
    z_per_key = sbox_out(np.asarray(plaintexts[:n], dtype=np.uint8)[:, None], keys[None, :])  # (n, 256)
    per_trace = np.take_along_axis(log_probs[:n], z_per_key.astype(np.intp), axis=1)
    cumulative = np.cumsum(per_trace, axis=0)
    return cumulative[np.asarray(checkpoints) - 1]
