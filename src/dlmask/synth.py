"""Synthetic traces of a Boolean-masked S-box output, with a leakage model I fully control.

With masking order d, the sensitive value z = Sbox(p XOR k) is split into
d + 1 shares:

    s_1, ..., s_d  uniform random masks
    s_0 = z XOR s_1 XOR ... XOR s_d

Each share leaks once, at its own sample, as HW(share) + Gaussian noise of
standard deviation sigma. Every other sample is pure noise. Real traces are
messier (several leaking samples per share, transitions, couplings), which is
exactly why ASCAD is used next. Here the point is the opposite: a case where
the theory is exact, so the attack code can be checked against it.

Order 0 means no masking: a single share equal to z.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .aes import HW, sbox_out


@dataclass(frozen=True)
class SyntheticTraces:
    traces: np.ndarray  # (N, n_samples) float32
    plaintexts: np.ndarray  # (N,) uint8
    shares: np.ndarray  # (N, order + 1) uint8, column 0 is the masked value s_0
    key: int
    leak_samples: tuple[int, ...]  # sample index where share i leaks
    sigma: float

    @property
    def order(self) -> int:
        return self.shares.shape[1] - 1


def leak_positions(order: int, spacing: int) -> tuple[int, ...]:
    """Share i leaks at sample i * spacing + spacing // 2, so shares never touch."""
    return tuple(i * spacing + spacing // 2 for i in range(order + 1))


def generate(
    n_traces: int,
    key: int,
    order: int,
    sigma: float,
    rng: np.random.Generator,
    spacing: int = 1,
) -> SyntheticTraces:
    """Draw n_traces traces of a d-th order masked S-box output.

    spacing > 1 adds pure-noise samples around each leaking one, which makes
    the trace look more like a real window where the leak has to be found.
    """
    if n_traces <= 0:
        raise ValueError(f"n_traces must be positive, got {n_traces}")
    if not 0 <= key <= 255:
        raise ValueError(f"key must be a byte, got {key}")
    if order < 0:
        raise ValueError(f"order must be >= 0, got {order}")
    if sigma < 0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    if spacing < 1:
        raise ValueError(f"spacing must be >= 1, got {spacing}")

    plaintexts = rng.integers(0, 256, size=n_traces, dtype=np.uint8)
    z = sbox_out(plaintexts, key)

    masks = rng.integers(0, 256, size=(n_traces, order), dtype=np.uint8)
    masked = z.copy()
    for j in range(order):
        masked ^= masks[:, j]
    shares = np.concatenate([masked[:, None], masks], axis=1)

    positions = leak_positions(order, spacing)
    n_samples = (order + 1) * spacing
    traces = rng.normal(0.0, sigma, size=(n_traces, n_samples)) if sigma > 0 else np.zeros(
        (n_traces, n_samples)
    )
    for i, pos in enumerate(positions):
        traces[:, pos] += HW[shares[:, i]]

    return SyntheticTraces(
        traces=traces.astype(np.float32),
        plaintexts=plaintexts,
        shares=shares,
        key=key,
        leak_samples=positions,
        sigma=float(sigma),
    )


def theoretical_rho(order: int, sigma: float) -> float:
    """Correlation between HW(z) and the centered product of the d + 1 leaking samples.

    Derivation (8-bit HW leakage, uniform independent masks), with
    c(x) = HW(x) - 4 = -1/2 * sum_b (-1)^x_b:

      E[prod_i c(s_i) | z] = (-1/2)^(d+1) * sum over bit tuples of E[prod (-1)^(s_i,b_i)].
      Only tuples with the same bit b in every share survive the expectation
      over the masks, and then the product equals (-1)^z_b. So
      E[...| z] = (-1/2)^(d+1) * sum_b (-1)^z_b = (-1/2)^d * c(z).

      Var(E[.|z]) = 4^-d * Var(HW) = 2 * 4^-d.
      Var(prod (c(s_i) + noise_i)) = prod (Var(HW) + sigma^2) = (2 + sigma^2)^(d+1),
      because with random plaintexts z is itself uniform, so the d + 1 shares
      are jointly uniform and independent (over traces, not for a fixed z).

      rho = sqrt(2 * 4^-d) / (2 + sigma^2)^((d+1)/2)

    For d = 0 this is the usual sqrt(2 / (2 + sigma^2)).
    """
    return float(np.sqrt(2.0 * 4.0 ** (-order)) / (2.0 + sigma**2) ** ((order + 1) / 2))
