"""Signal-to-noise ratio per sample, for a known intermediate value.

SNR = Var_v(E[L | v]) / E_v(Var[L | v]), v being the value that leaks (a
share, a mask, the masked S-box output...). On ASCAD the masks of the
profiling traces are published, so this is how the samples where each share
leaks get located.
"""

from __future__ import annotations

import numpy as np


def snr(traces: np.ndarray, labels: np.ndarray, n_classes: int = 256) -> np.ndarray:
    """SNR of every sample for the given labels. Classes that never appear are skipped."""
    traces = np.asarray(traces, dtype=np.float64)
    labels = np.asarray(labels)
    if traces.ndim != 2 or labels.shape != (traces.shape[0],):
        raise ValueError(f"need traces (N, S) and labels (N,), got {traces.shape} and {labels.shape}")

    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    present = counts > 0
    sums = np.zeros((n_classes, traces.shape[1]))
    sq_sums = np.zeros((n_classes, traces.shape[1]))
    np.add.at(sums, labels, traces)
    np.add.at(sq_sums, labels, traces * traces)

    means = sums[present] / counts[present, None]
    variances = sq_sums[present] / counts[present, None] - means**2
    weights = counts[present] / counts.sum()

    signal = np.average((means - np.average(means, axis=0, weights=weights)) ** 2, axis=0, weights=weights)
    noise = np.average(variances, axis=0, weights=weights)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(noise > 0, signal / noise, np.inf)


def top_samples(snr_values: np.ndarray, k: int, min_distance: int = 1) -> list[int]:
    """Indices of the k highest-SNR samples, at least min_distance apart, best first.

    min_distance > 1 stops all k points from coming out of the same peak, where
    neighbouring samples carry nearly the same information.
    """
    values = np.asarray(snr_values, dtype=np.float64)
    if k < 1 or min_distance < 1:
        raise ValueError(f"need k >= 1 and min_distance >= 1, got {k}, {min_distance}")
    chosen: list[int] = []
    for idx in np.argsort(values)[::-1]:
        if not np.isfinite(values[idx]):
            continue
        if all(abs(int(idx) - c) >= min_distance for c in chosen):
            chosen.append(int(idx))
            if len(chosen) == k:
                break
    if len(chosen) < k:
        raise ValueError(f"only {len(chosen)} samples satisfy min_distance={min_distance}, asked for {k}")
    return chosen
