import numpy as np
import pytest

from dlmask.aes import HW, sbox_out
from dlmask.snr import snr
from dlmask.synth import generate, leak_positions, theoretical_rho


@pytest.mark.parametrize("order", [0, 1, 2, 3])
def test_shares_recombine_to_the_sbox_output(order):
    data = generate(1000, key=0x3C, order=order, sigma=1.0, rng=np.random.default_rng(1))
    recombined = np.bitwise_xor.reduce(data.shares, axis=1)
    expected = sbox_out(data.plaintexts, 0x3C)
    n_bad = int(np.sum(recombined != expected))
    assert n_bad == 0, f"ECHEC parts XOR != Sbox(p^k) : obtenu {n_bad} traces fausses, attendu 0"


def test_noiseless_trace_is_the_hamming_weight_of_each_share():
    data = generate(200, key=0x10, order=2, sigma=0.0, rng=np.random.default_rng(2), spacing=3)
    # spacing 3 -> shares leak at samples 1, 4, 7 out of 9
    assert data.leak_samples == (1, 4, 7), f"ECHEC positions : obtenu {data.leak_samples}, attendu (1, 4, 7)"
    for i, pos in enumerate(data.leak_samples):
        assert np.array_equal(data.traces[:, pos], HW[data.shares[:, i]]), f"ECHEC part {i} != HW"
    others = np.delete(data.traces, data.leak_samples, axis=1)
    assert np.all(others == 0), "ECHEC un echantillon sans fuite n'est pas nul alors que sigma = 0"


def test_leak_positions_without_filler():
    assert leak_positions(1, 1) == (0, 1)


def test_measured_snr_matches_theory():
    # SNR of the sample where share 0 leaks, labelled by share 0:
    # Var(HW) / sigma^2 = 2 / 1.5^2 = 0.889
    sigma = 1.5
    data = generate(200_000, key=0, order=1, sigma=sigma, rng=np.random.default_rng(3))
    got = snr(data.traces, data.shares[:, 0])[data.leak_samples[0]]
    expected = 2.0 / sigma**2
    assert abs(got - expected) / expected < 0.05, f"ECHEC SNR : obtenu {got:.4f}, attendu {expected:.4f} (+/- 5 %)"


def test_masking_hides_z_at_first_order():
    # The same sample labelled by z instead of the share: masked, so SNR ~ 0.
    data = generate(200_000, key=0, order=1, sigma=1.0, rng=np.random.default_rng(4))
    z = sbox_out(data.plaintexts, 0)
    got = snr(data.traces, z).max()
    # With 256 classes of ~780 traces the estimator's floor is about 255/200000 = 0.0013
    assert got < 0.005, f"ECHEC SNR sur z d'un echantillon masque : obtenu {got:.4f}, attendu < 0.005"


def test_theoretical_rho_hand_values():
    # d = 0, sigma = 1: sqrt(2 / 3) = 0.8165
    # d = 1, sigma = 1: sqrt(2 / 4) / 3 = 0.7071 / 3 = 0.2357
    # d = 2, sigma = 0.5: sqrt(2 / 16) / 2.25^1.5 = 0.35355 / 3.375 = 0.10476
    for order, sigma, expected in [(0, 1.0, 0.8165), (1, 1.0, 0.2357), (2, 0.5, 0.10476)]:
        got = theoretical_rho(order, sigma)
        assert abs(got - expected) < 1e-4, f"ECHEC rho(d={order}, sigma={sigma}) : obtenu {got:.5f}, attendu {expected}"


def test_same_seed_same_traces():
    a = generate(50, 1, 1, 1.0, np.random.default_rng(9))
    b = generate(50, 1, 1, 1.0, np.random.default_rng(9))
    assert np.array_equal(a.traces, b.traces) and np.array_equal(a.shares, b.shares), "ECHEC graine non deterministe"


@pytest.mark.parametrize("kwargs", [dict(n_traces=0), dict(key=256), dict(order=-1), dict(sigma=-1.0), dict(spacing=0)])
def test_rejects_bad_arguments(kwargs):
    args = dict(n_traces=10, key=0, order=1, sigma=1.0, rng=np.random.default_rng(0)) | kwargs
    with pytest.raises(ValueError):
        generate(**args)
