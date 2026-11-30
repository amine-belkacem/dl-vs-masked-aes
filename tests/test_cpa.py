import numpy as np
import pytest

from dlmask.aes import hypothesis_matrix
from dlmask.cpa import centered_product, correlation_matrix_at, correlation_scores, higher_order_scores
from dlmask.metrics import evaluate, key_rank
from dlmask.synth import generate, theoretical_rho

KEY = 0xA7


def test_incremental_correlation_equals_numpy_corrcoef():
    rng = np.random.default_rng(10)
    traces = rng.normal(size=(300, 4))
    pts = rng.integers(0, 256, 300, dtype=np.uint8)
    rho = correlation_matrix_at(traces, pts, [100, 300])
    h = hypothesis_matrix(pts).astype(float)
    for c, n in enumerate([100, 300]):
        for k in (0, 77, 255):
            for s in range(4):
                expected = np.corrcoef(h[:n, k], traces[:n, s])[0, 1]
                got = rho[c, k, s]
                assert abs(got - expected) < 1e-10, f"ECHEC rho[n={n}, k={k}, s={s}] : obtenu {got}, attendu {expected}"


def test_centered_product_by_hand():
    # column means: sample 0 -> 2, sample 1 -> 20
    # trace 0: (1 - 2) * (10 - 20) = 10 ; trace 1: (3 - 2) * (30 - 20) = 10
    traces = np.array([[1.0, 10.0], [3.0, 30.0]])
    got = centered_product(traces, [(0, 1)])[:, 0]
    assert np.array_equal(got, [10.0, 10.0]), f"ECHEC produit centre : obtenu {got}, attendu [10, 10]"


def test_centered_product_rejects_single_sample():
    with pytest.raises(ValueError):
        centered_product(np.zeros((3, 2)), [(0,)])


def test_first_order_cpa_finds_unmasked_key():
    # d = 0, sigma = 1: rho = 0.82, a few dozen traces are plenty; 500 leaves no doubt
    data = generate(500, KEY, order=0, sigma=1.0, rng=np.random.default_rng(11))
    scores = correlation_scores(data.traces, data.plaintexts, [500])
    rank = key_rank(scores[-1], KEY)
    assert rank == 0, f"ECHEC rang CPA ordre 1 sans masque : obtenu {rank}, attendu 0"


def test_first_order_cpa_fails_against_masking():
    # Negative control. With d = 1 the first-order correlation is 0 in theory, so
    # the true key is a random guess: GE should stay near 127.5. Over 20 runs the
    # standard error is ~74 / sqrt(20) = 17, so GE > 64 is a wide, stable margin.
    data = generate(20_000, KEY, order=1, sigma=0.5, rng=np.random.default_rng(12))
    out = evaluate(correlation_scores, data.traces, data.plaintexts, KEY, [5000], 20, np.random.default_rng(13))
    got = out["ge"][-1]
    assert got > 64, f"ECHEC CPA ordre 1 contre masquage : GE obtenu {got:.1f}, attendu > 64 (hasard ~127.5)"


def test_second_order_cpa_breaks_first_order_masking():
    # d = 1, sigma = 0.5: rho = 1 / (sqrt(2) * 2.25) = 0.314 ; ~250 traces expected,
    # so 3000 traces must give rank 0 on every one of 10 runs.
    data = generate(20_000, KEY, order=1, sigma=0.5, rng=np.random.default_rng(14))

    def attack(t, p, cps):
        return higher_order_scores(t, p, cps, [data.leak_samples])

    out = evaluate(attack, data.traces, data.plaintexts, KEY, [3000], 10, np.random.default_rng(15))
    got = out["success_rate"][-1]
    assert got == 1.0, f"ECHEC CPA ordre 2 : taux de succes obtenu {got}, attendu 1.0"


@pytest.mark.parametrize("order,sigma", [(0, 1.0), (1, 1.0), (2, 0.5)])
def test_measured_correlation_matches_theory(order, sigma):
    # With N = 200 000 traces, the standard error of rho is about 1 / sqrt(N) = 0.0022;
    # the tolerance is 4 standard errors.
    n = 200_000
    data = generate(n, KEY, order=order, sigma=sigma, rng=np.random.default_rng(16 + order))
    if order == 0:
        rho = correlation_matrix_at(data.traces, data.plaintexts, [n])[0, KEY, 0]
    else:
        combined = centered_product(data.traces, [data.leak_samples])
        rho = correlation_matrix_at(combined, data.plaintexts, [n])[0, KEY, 0]
    got = abs(rho)
    expected = theoretical_rho(order, sigma)
    tol = 4 / np.sqrt(n)
    assert abs(got - expected) < tol, f"ECHEC |rho| d={order} sigma={sigma} : obtenu {got:.4f}, attendu {expected:.4f} +/- {tol:.4f}"
