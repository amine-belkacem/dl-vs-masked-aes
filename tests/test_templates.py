import numpy as np
import pytest

from dlmask.aes import sbox_out
from dlmask.likelihood import scores_from_log_probs
from dlmask.metrics import evaluate, key_rank
from dlmask.snr import top_samples
from dlmask.synth import generate
from dlmask.templates import MaskedTemplateAttack, fwht, xor_convolve

KEY = 0x5E


def test_fwht_of_a_delta_is_flat():
    # delta at 0 -> every coefficient is (+1); applying twice gives 256 * delta
    delta = np.zeros(256)
    delta[0] = 1.0
    got = fwht(delta)
    assert np.all(got == 1.0), f"ECHEC WHT(delta) : obtenu {np.unique(got)}, attendu tout a 1"
    back = fwht(got)
    assert back[0] == 256 and np.all(back[1:] == 0), "ECHEC WHT(WHT(x)) != 256 x"


def test_xor_convolution_matches_brute_force():
    rng = np.random.default_rng(20)
    a, b = rng.random((3, 256)), rng.random((3, 256))
    m = np.arange(256)
    expected = np.array([[np.sum(a[r, z ^ m] * b[r, m]) for z in range(256)] for r in range(3)])
    got = xor_convolve(a, b)
    err = np.abs(got - expected).max()
    assert err < 1e-9, f"ECHEC convolution XOR : ecart max obtenu {err:.2e}, attendu < 1e-9"


def test_xor_convolution_by_hand():
    # a = delta at 3, b = delta at 5 -> sum_m a(z^m) b(m) is 1 only at z = 3 ^ 5 = 6
    a, b = np.zeros(256), np.zeros(256)
    a[3], b[5] = 1.0, 1.0
    got = int(np.argmax(xor_convolve(a, b)))
    expected = 3 ^ 5
    assert got == expected, f"ECHEC pic de la convolution : obtenu {got}, attendu {expected}"


def test_scores_from_log_probs_by_hand():
    # Two traces, p = 0x00 and 0x01. Probability mass only on z = Sbox(0x00 ^ 0x2B)
    # for trace 0 and z = Sbox(0x01 ^ 0x2B) for trace 1, so key 0x2B collects
    # log(0.9) twice and every other key at most one log(0.9).
    true_key = 0x2B
    pts = np.array([0x00, 0x01], dtype=np.uint8)
    probs = np.full((2, 256), 0.1 / 255)
    for t in range(2):
        probs[t, sbox_out(pts[t], true_key)] = 0.9
    scores = scores_from_log_probs(np.log(probs), pts, [1, 2])
    expected = 2 * np.log(0.9)
    got = scores[1, true_key]
    assert abs(got - expected) < 1e-12, f"ECHEC score cumule : obtenu {got}, attendu {expected}"
    assert key_rank(scores[1], true_key) == 0, "ECHEC la bonne cle n'est pas en tete apres 2 traces"


def test_top_samples_respects_distance():
    # peaks at 10 (5.0), 11 (4.9) and 30 (3.0): with min_distance 3, 11 is too close to 10
    snr = np.zeros(50)
    snr[[10, 11, 30]] = [5.0, 4.9, 3.0]
    expected = [10, 30]
    got = top_samples(snr, 2, min_distance=3)
    assert got == expected, f"ECHEC points d'interet : obtenu {got}, attendu {expected}"


def test_top_samples_refuses_impossible_request():
    with pytest.raises(ValueError):
        top_samples(np.ones(5), 3, min_distance=3)


def test_masked_templates_break_first_order_masking():
    # d = 1, sigma = 1, share 0 leaks at sample 1 and the mask at sample 4 (spacing 3).
    # Profiling knows the masks; the attack set is a separate draw.
    rng = np.random.default_rng(21)
    prof = generate(50_000, KEY, order=1, sigma=1.0, rng=rng, spacing=3)
    attack = generate(5_000, KEY, order=1, sigma=1.0, rng=rng, spacing=3)
    z = sbox_out(prof.plaintexts, KEY)
    model = MaskedTemplateAttack.fit(prof.traces, z, prof.shares[:, 1], [prof.leak_samples[0]], [prof.leak_samples[1]])

    def run(t, p, cps):
        return scores_from_log_probs(model.log_probs_z(t), p, cps)

    out = evaluate(run, attack.traces, attack.plaintexts, KEY, [1000], 10, np.random.default_rng(22))
    got = out["success_rate"][-1]
    assert got == 1.0, f"ECHEC templates masques : taux de succes obtenu {got}, attendu 1.0"


def test_templates_beat_second_order_cpa_on_the_same_traces():
    # Templates use the exact leakage model and both shares jointly, so at equal
    # trace count their GE must be at most the GE of second-order CPA.
    from dlmask.cpa import higher_order_scores

    rng = np.random.default_rng(23)
    prof = generate(50_000, KEY, order=1, sigma=1.0, rng=rng)
    attack = generate(5_000, KEY, order=1, sigma=1.0, rng=rng)
    z = sbox_out(prof.plaintexts, KEY)
    model = MaskedTemplateAttack.fit(prof.traces, z, prof.shares[:, 1], [0], [1])
    cps = [50]

    def tpl(t, p, c):
        return scores_from_log_probs(model.log_probs_z(t), p, c)

    def cpa2(t, p, c):
        return higher_order_scores(t, p, c, [(0, 1)])

    ge_tpl = evaluate(tpl, attack.traces, attack.plaintexts, KEY, cps, 40, np.random.default_rng(24))["ge"][-1]
    ge_cpa = evaluate(cpa2, attack.traces, attack.plaintexts, KEY, cps, 40, np.random.default_rng(24))["ge"][-1]
    assert ge_tpl <= ge_cpa, f"ECHEC GE templates {ge_tpl:.1f} > GE CPA ordre 2 {ge_cpa:.1f} a 50 traces"
