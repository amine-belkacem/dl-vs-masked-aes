import numpy as np
import pytest

from dlmask.metrics import evaluate, key_rank, log_checkpoints, median_with_failures, n_ge


def test_rank_true_key_on_top():
    scores = np.zeros(256)
    scores[7] = 1.0
    expected = 0
    got = key_rank(scores, 7)
    assert got == expected, f"ECHEC rang : obtenu {got}, attendu {expected}"


def test_rank_counts_keys_above():
    # true key 7 scored 0.5 ; keys 3 and 9 scored 0.9 and 0.8 ; all others 0
    # -> 2 keys strictly above, no tie -> rank 2
    scores = np.zeros(256)
    scores[[3, 9, 7]] = [0.9, 0.8, 0.5]
    expected = 2
    got = key_rank(scores, 7)
    assert got == expected, f"ECHEC rang : obtenu {got}, attendu {expected}"


def test_rank_with_all_scores_equal_is_the_random_guess():
    # 255 other keys tied with the true one -> 0 above + 255 / 2 = 127.5
    expected = 127.5
    got = key_rank(np.ones(256), 42)
    assert got == expected, f"ECHEC rang a egalite totale : obtenu {got}, attendu {expected}"


def test_rank_with_partial_tie():
    # true key 0 scored 1 ; key 1 scored 2 (above) ; keys 2 and 3 scored 1 (tied)
    # -> 1 + 2 / 2 = 2
    scores = np.zeros(256)
    scores[:4] = [1.0, 2.0, 1.0, 1.0]
    expected = 2.0
    got = key_rank(scores, 0)
    assert got == expected, f"ECHEC rang avec egalites : obtenu {got}, attendu {expected}"


def test_n_ge_needs_ge_to_stay_low():
    # GE dips to 0.5 at 20 traces then comes back to 2.0 at 30: it only settles at 40.
    got = n_ge([10, 20, 30, 40, 50], np.array([5.0, 0.5, 2.0, 0.8, 0.3]))
    expected = 40
    assert got == expected, f"ECHEC N_GE : obtenu {got}, attendu {expected}"


def test_n_ge_never_settles():
    got = n_ge([10, 20, 30], np.array([5.0, 0.5, 3.0]))
    assert got is None, f"ECHEC N_GE : obtenu {got}, attendu None"


def test_n_ge_already_settled_at_first_checkpoint():
    got = n_ge([10, 20], np.array([0.0, 1.0]))
    expected = 10  # GE = 1 counts as reached
    assert got == expected, f"ECHEC N_GE : obtenu {got}, attendu {expected}"


def test_n_ge_rejects_unsorted_checkpoints():
    with pytest.raises(ValueError):
        n_ge([20, 10], np.array([1.0, 0.0]))


def test_evaluate_averages_ranks_over_experiments():
    # A fake attack whose scores do not depend on the traces: the true key 5 is
    # always 3rd (two keys above) at the first checkpoint and 1st at the second.
    # Every experiment then gives ranks (2, 0): GE = (2, 0), success = (0, 1).
    def fake_attack(traces, plaintexts, checkpoints):
        scores = np.zeros((len(checkpoints), 256))
        scores[0, [1, 2, 5]] = [3.0, 2.0, 1.0]
        scores[1, 5] = 1.0
        return scores

    rng = np.random.default_rng(0)
    out = evaluate(fake_attack, np.zeros((10, 1)), np.zeros(10, np.uint8), 5, [4, 8], 3, rng)
    assert out["ranks"].shape == (3, 2)
    assert np.array_equal(out["ge"], [2.0, 0.0]), f"ECHEC GE : obtenu {out['ge']}, attendu [2, 0]"
    assert np.array_equal(out["success_rate"], [0.0, 1.0]), (
        f"ECHEC taux de succes : obtenu {out['success_rate']}, attendu [0, 1]"
    )


def test_evaluate_refuses_too_few_traces():
    with pytest.raises(ValueError):
        evaluate(lambda *a: None, np.zeros((5, 1)), np.zeros(5, np.uint8), 0, [10], 1, np.random.default_rng(0))


def test_log_checkpoints():
    # 2 points per decade over 2 decades -> 5 points: 10, 31.6, 100, 316, 1000
    expected = [10, 32, 100, 316, 1000]
    got = log_checkpoints(10, 1000, per_decade=2)
    assert got == expected, f"ECHEC points : obtenu {got}, attendu {expected}"


@pytest.mark.parametrize(
    "values,expected",
    [
        ([100, 300, None], 300.0),  # sorted 100, 300, inf -> middle 300
        ([100, None, None], np.inf),  # sorted 100, inf, inf -> middle inf
        ([100, 200, 400, None], 300.0),  # middle pair 200, 400 -> 300
        ([100, 200, None, None], np.inf),  # middle pair 200, inf -> inf
    ],
)
def test_median_counts_failed_seeds_as_infinite(values, expected):
    got = median_with_failures(values)
    assert got == expected, f"ECHEC mediane avec echecs : obtenu {got}, attendu {expected}"
