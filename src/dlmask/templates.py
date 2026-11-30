"""Gaussian templates on each share, with the mask summed out by a Walsh-Hadamard transform.

Profiling (masks known, the evaluator's setting): the masked value v = z XOR m
and the mask m each get their own points of interest and their own Gaussian
templates, one mean per value and one covariance pooled over all classes
(pooling is more stable than 256 separate covariances with ~200 traces each).

Attack (masks unknown): assuming the two leakages are independent given
(v, m),

    P(trace | z) = sum_m P(m) * N(x_v; mu_v[z XOR m]) * N(x_m; mu_m[m])

That sum over m is an XOR convolution: (a * b)(z) = sum_m a(z XOR m) b(m).
The Walsh-Hadamard transform turns XOR convolutions into products, exactly
as the Fourier transform does for ordinary convolutions, so the 256 x 256
sum per trace costs two forward transforms, a product and an inverse.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .aes import N_KEYS


def fwht(values: np.ndarray) -> np.ndarray:
    """Unnormalised Walsh-Hadamard transform along the last axis (length 256).

    Applying it twice multiplies by 256, so the inverse is fwht(x) / 256.
    """
    a = np.array(values, dtype=np.float64, copy=True)
    n = a.shape[-1]
    if n != N_KEYS:
        raise ValueError(f"last axis must have length {N_KEYS}, got {n}")
    lead = a.shape[:-1]
    h = 1
    while h < n:
        a = a.reshape(*lead, n // (2 * h), 2, h)
        x, y = a[..., 0, :], a[..., 1, :]
        a = np.stack((x + y, x - y), axis=-2)
        h *= 2
    return a.reshape(*lead, n)


def xor_convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(a * b)(z) = sum_m a(z XOR m) b(m), row by row, via the Walsh-Hadamard transform."""
    return fwht(fwht(a) * fwht(b)) / N_KEYS


@dataclass
class GaussianTemplate:
    """One mean per class (256) and a pooled covariance, on a fixed set of samples."""

    pois: list[int]
    means: np.ndarray  # (256, K)
    precision: np.ndarray  # (K, K), inverse of the pooled covariance

    @classmethod
    def fit(cls, traces: np.ndarray, labels: np.ndarray, pois: Sequence[int]) -> "GaussianTemplate":
        x = np.asarray(traces, dtype=np.float64)[:, list(pois)]
        labels = np.asarray(labels).astype(np.intp)
        counts = np.bincount(labels, minlength=N_KEYS)
        if np.any(counts < 2):
            raise ValueError(f"every class needs >= 2 profiling traces, smallest has {counts.min()}")
        sums = np.zeros((N_KEYS, x.shape[1]))
        np.add.at(sums, labels, x)
        means = sums / counts[:, None]
        residual = x - means[labels]
        pooled = residual.T @ residual / (x.shape[0] - N_KEYS)
        return cls(pois=list(pois), means=means, precision=np.linalg.inv(pooled))

    def log_likelihood(self, traces: np.ndarray) -> np.ndarray:
        """log N(x; mu_c, Sigma) for every trace and class, up to a constant shared by all classes. (N, 256)."""
        x = np.asarray(traces, dtype=np.float64)[:, self.pois]
        # -(x - mu)^T P (x - mu) / 2 = x^T P mu - mu^T P mu / 2 - x^T P x / 2; the last term
        # does not depend on the class and is dropped.
        p_mu = self.means @ self.precision  # (256, K)
        return x @ p_mu.T - 0.5 * np.sum(p_mu * self.means, axis=1)[None, :]


@dataclass
class MaskedTemplateAttack:
    masked_value: GaussianTemplate  # on v = z XOR m
    mask: GaussianTemplate  # on m

    @classmethod
    def fit(
        cls,
        traces: np.ndarray,
        z: np.ndarray,
        masks: np.ndarray,
        pois_masked_value: Sequence[int],
        pois_mask: Sequence[int],
    ) -> "MaskedTemplateAttack":
        v = np.bitwise_xor(np.asarray(z, dtype=np.uint8), np.asarray(masks, dtype=np.uint8))
        return cls(
            masked_value=GaussianTemplate.fit(traces, v, pois_masked_value),
            mask=GaussianTemplate.fit(traces, masks, pois_mask),
        )

    def log_probs_z(self, traces: np.ndarray) -> np.ndarray:
        """log P(z | trace) for every attack trace, normalised over z. (N, 256)."""
        la = self.masked_value.log_likelihood(traces)
        lb = self.mask.log_likelihood(traces)
        # shift each row so the largest term is exp(0): no overflow, and the
        # shift cancels in the normalisation below
        a = np.exp(la - la.max(axis=1, keepdims=True))
        b = np.exp(lb - lb.max(axis=1, keepdims=True))
        p = np.clip(xor_convolve(a, b), 0.0, None)  # tiny negatives from rounding
        p /= p.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore"):
            return np.log(p)
