"""Key rank, guessing entropy (GE), success rate and N_GE.

Every attack in the repository, classical or neural, ends with one score per
key hypothesis (higher = more likely). The metrics below only see those
scores, which is what makes the attacks comparable.

Rank convention: the rank of the true key is the number of hypotheses scored
strictly above it, plus half of those tied with it. The half counts matter at
the very start of an attack: with zero information all 256 scores are equal,
and a "strictly above" rank would say 0, i.e. key found, which is wrong. With
the tie rule the rank is 127.5, the expected position under a random
tie-break.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from .aes import N_KEYS

GE_THRESHOLD = 1.0  # N_GE: GE stays at or below this from that point on

# attack(traces, plaintexts, checkpoints) -> scores of shape (len(checkpoints), 256)
AttackFn = Callable[[np.ndarray, np.ndarray, Sequence[int]], np.ndarray]


def key_rank(scores: np.ndarray, true_key: int) -> np.ndarray:
    """Tie-aware rank of the true key, for one score vector (256,) or a batch (..., 256)."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape[-1] != N_KEYS:
        raise ValueError(f"last axis must have {N_KEYS} scores, got shape {scores.shape}")
    true_score = scores[..., true_key : true_key + 1]
    above = np.sum(scores > true_score, axis=-1)
    ties = np.sum(scores == true_score, axis=-1) - 1  # minus the true key itself
    return above + 0.5 * ties


def n_ge(checkpoints: Sequence[int], ge: np.ndarray, threshold: float = GE_THRESHOLD) -> int | None:
    """Smallest checkpoint from which GE stays <= threshold until the last checkpoint.

    "Stays" matters: GE can dip below 1 by luck and come back up. Returns None
    when the attack never settles within the checkpoints given.
    """
    checkpoints = list(checkpoints)
    ge = np.asarray(ge, dtype=np.float64)
    if len(checkpoints) != ge.shape[0]:
        raise ValueError(f"{len(checkpoints)} checkpoints but {ge.shape[0]} GE values")
    if any(b <= a for a, b in zip(checkpoints, checkpoints[1:])):
        raise ValueError("checkpoints must be strictly increasing")
    above = np.nonzero(ge > threshold)[0]
    if above.size == 0:
        return checkpoints[0]
    last_above = int(above[-1])
    if last_above == len(checkpoints) - 1:
        return None
    return checkpoints[last_above + 1]


def evaluate(
    attack: AttackFn,
    traces: np.ndarray,
    plaintexts: np.ndarray,
    true_key: int,
    checkpoints: Sequence[int],
    n_experiments: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Run the attack on n_experiments random orderings of the attack set.

    Each experiment draws max(checkpoints) traces without replacement, so the
    attack set must hold at least that many. Returns per-experiment ranks
    (n_experiments, C), GE (C,) and success rate (C,), where success means
    rank exactly 0 (alone at the top, no tie).
    """
    checkpoints = list(checkpoints)
    n_max = checkpoints[-1]
    if traces.shape[0] < n_max:
        raise ValueError(f"need {n_max} attack traces, only {traces.shape[0]} available")
    if traces.shape[0] != plaintexts.shape[0]:
        raise ValueError("traces and plaintexts disagree on the number of traces")

    ranks = np.empty((n_experiments, len(checkpoints)))
    for e in range(n_experiments):
        idx = rng.permutation(traces.shape[0])[:n_max]
        scores = attack(traces[idx], plaintexts[idx], checkpoints)
        ranks[e] = key_rank(scores, true_key)
    return {
        "ranks": ranks,
        "ge": ranks.mean(axis=0),
        "success_rate": (ranks == 0).mean(axis=0),
    }


def log_checkpoints(n_min: int, n_max: int, per_decade: int = 10) -> list[int]:
    """Roughly log-spaced, strictly increasing integer trace counts from n_min to n_max."""
    if not 1 <= n_min <= n_max:
        raise ValueError(f"need 1 <= n_min <= n_max, got {n_min}, {n_max}")
    n_points = max(2, int(round(per_decade * np.log10(n_max / n_min))) + 1)
    values = np.unique(np.round(np.geomspace(n_min, n_max, n_points)).astype(int))
    return values.tolist()


def median_with_failures(values: Sequence[float | None]) -> float:
    """Median over seeds where None (key never found) counts as infinity.

    Dropping the failed seeds instead would make an attack that fails half the
    time look as good as its lucky half. With an even count, the median is
    infinite as soon as one of the two middle values is.
    """
    if not values:
        raise ValueError("no values")
    return float(np.median([np.inf if v is None else float(v) for v in values]))
