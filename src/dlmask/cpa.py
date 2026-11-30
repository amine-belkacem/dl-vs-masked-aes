"""Correlation power analysis, first order and higher order (centered product).

First order: for each key guess k, Pearson correlation between HW(Sbox(p XOR k))
and every sample; the score of k is the largest |rho| over the samples.

Higher order: masking hides z, but the product of the centered leakages of
all d + 1 shares still depends on z (see synth.theoretical_rho for the
derivation: its mean is (-1/2)^d * (HW(z) - 4)). So the classical attack
combines the chosen samples into one centered product per tuple, then runs a
first-order CPA on those combined samples. The sign of the dependency flips
with d, which is why the score uses |rho|.

Scores are computed at several trace counts in a single pass: the sums that
Pearson's formula needs are accumulated chunk by chunk, and the correlation
is evaluated at each checkpoint. Memory stays at 256 x n_samples whatever
the number of traces.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .aes import N_KEYS, hypothesis_matrix


def correlation_scores(
    traces: np.ndarray, plaintexts: np.ndarray, checkpoints: Sequence[int]
) -> np.ndarray:
    """First-order CPA scores, shape (len(checkpoints), 256): max over samples of |rho|."""
    return correlation_matrix_at(traces, plaintexts, checkpoints, reduce=True)


def correlation_matrix_at(
    traces: np.ndarray,
    plaintexts: np.ndarray,
    checkpoints: Sequence[int],
    reduce: bool = False,
) -> np.ndarray:
    """Pearson rho between each key hypothesis and each sample, at each checkpoint.

    Returns (C, 256, n_samples), or (C, 256) when reduce=True (max |rho| over samples).
    A hypothesis or a sample with zero variance so far gets rho = 0.
    """
    traces = np.asarray(traces, dtype=np.float64)
    if traces.ndim != 2:
        raise ValueError(f"traces must be (N, n_samples), got shape {traces.shape}")
    checkpoints = list(checkpoints)
    if not checkpoints or checkpoints[-1] > traces.shape[0]:
        raise ValueError(f"checkpoints {checkpoints[:1]}..{checkpoints[-1:]} exceed {traces.shape[0]} traces")
    if any(b <= a for a, b in zip(checkpoints, checkpoints[1:])) or checkpoints[0] < 1:
        raise ValueError("checkpoints must be positive and strictly increasing")

    n_samples = traces.shape[1]
    s_h = np.zeros(N_KEYS)
    s_h2 = np.zeros(N_KEYS)
    s_t = np.zeros(n_samples)
    s_t2 = np.zeros(n_samples)
    s_ht = np.zeros((N_KEYS, n_samples))

    out_shape = (len(checkpoints), N_KEYS) if reduce else (len(checkpoints), N_KEYS, n_samples)
    out = np.empty(out_shape)
    start = 0
    for c, stop in enumerate(checkpoints):
        t = traces[start:stop]
        h = hypothesis_matrix(plaintexts[start:stop]).astype(np.float64)
        s_h += h.sum(axis=0)
        s_h2 += (h * h).sum(axis=0)
        s_t += t.sum(axis=0)
        s_t2 += (t * t).sum(axis=0)
        s_ht += h.T @ t
        start = stop

        n = float(stop)
        cov = s_ht / n - np.outer(s_h / n, s_t / n)
        var_h = s_h2 / n - (s_h / n) ** 2
        var_t = s_t2 / n - (s_t / n) ** 2
        denom = np.sqrt(np.outer(np.clip(var_h, 0, None), np.clip(var_t, 0, None)))
        with np.errstate(divide="ignore", invalid="ignore"):
            rho = np.where(denom > 1e-12, cov / denom, 0.0)
        out[c] = np.abs(rho).max(axis=1) if reduce else rho
    return out


def centered_product(traces: np.ndarray, sample_tuples: Sequence[Sequence[int]]) -> np.ndarray:
    """Combine samples: one column per tuple, prod over the tuple of (t_i - mean(t_i)).

    The means are taken over the traces passed in. In an attack that is the
    whole attack subset; they do not depend on the key, so using them before
    all traces are 'seen' at a checkpoint leaks nothing about the key, it only
    removes a small bias of the running-mean version.
    """
    traces = np.asarray(traces, dtype=np.float64)
    if not sample_tuples:
        raise ValueError("need at least one tuple of samples to combine")
    centered = traces - traces.mean(axis=0)
    columns = []
    for tup in sample_tuples:
        if len(tup) < 2:
            raise ValueError(f"a combination needs at least 2 samples, got {tup}")
        if len(set(tup)) != len(tup):
            raise ValueError(f"repeated sample in tuple {tup}")
        columns.append(np.prod(centered[:, list(tup)], axis=1))
    return np.stack(columns, axis=1)


def higher_order_scores(
    traces: np.ndarray,
    plaintexts: np.ndarray,
    checkpoints: Sequence[int],
    sample_tuples: Sequence[Sequence[int]],
) -> np.ndarray:
    """Higher-order CPA: centered product of each tuple, then first-order CPA. Shape (C, 256)."""
    n_used = list(checkpoints)[-1]
    combined = centered_product(traces[:n_used], sample_tuples)
    return correlation_scores(combined, plaintexts[:n_used], checkpoints)
