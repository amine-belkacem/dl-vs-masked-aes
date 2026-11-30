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
