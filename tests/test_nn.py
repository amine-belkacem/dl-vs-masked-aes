import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dlmask.aes import sbox_out  # noqa: E402
from dlmask.likelihood import scores_from_log_probs  # noqa: E402
from dlmask.metrics import key_rank  # noqa: E402
from dlmask.nn import (  # noqa: E402
    AscadMLP,
    TrainConfig,
    ZaidCNN,
    fit_scaler,
    log_softmax_predict,
    n_trainable,
    one_cycle_lr,
    train,
)
from dlmask.synth import generate  # noqa: E402


def test_zaid_cnn_parameter_count():
    # conv 1x4 weights + 4 biases = 8 ; batch norm gamma + beta = 8
    # dense 1400 -> 10: 14,000 + 10 = 14,010 ; 10 -> 10: 110 ; 10 -> 256: 2,560 + 256 = 2,816
    # total 8 + 8 + 14,010 + 110 + 2,816 = 16,952
    expected = 16_952
    got = n_trainable(ZaidCNN(700))
    assert got == expected, f"ECHEC parametres ZaidCNN : obtenu {got}, attendu {expected}"


def test_ascad_mlp_parameter_count():
    # 700 -> 200: 140,200 ; 4 x (200 -> 200): 4 x 40,200 = 160,800 ; 200 -> 256: 51,456
    expected = 140_200 + 160_800 + 51_456
    got = n_trainable(AscadMLP(700))
    assert got == expected, f"ECHEC parametres AscadMLP : obtenu {got}, attendu {expected}"


def test_output_shape():
    out = ZaidCNN(700)(torch.zeros(3, 700))
    assert tuple(out.shape) == (3, 256), f"ECHEC forme de sortie : obtenu {tuple(out.shape)}, attendu (3, 256)"


@pytest.mark.parametrize(
    "step,expected",
    [
        (0, 5e-4),  # max_lr * scale
        (200, 2.75e-3),  # halfway up: 5e-3 * (1 + 0.5 * 9) * 0.1
        (400, 5e-3),  # mid = int(1000 * 0.8 / 2) = 400: peak
        (800, 5e-4),  # back down at 2 * mid
        (1000, 5e-6),  # end: 5e-3 * (1 - 0.99) * 0.1
    ],
)
def test_one_cycle_schedule(step, expected):
    got = one_cycle_lr(step, 1000, 5e-3)
    assert abs(got - expected) < 1e-12, f"ECHEC lr au pas {step} : obtenu {got:.3e}, attendu {expected:.3e}"


def test_scaler_maps_each_sample_to_unit_interval():
    # column 0 = (0, 2, 4) -> (0, 0.5, 1) ; column 1 constant -> left at 0 (no division by zero)
    x = np.array([[0.0, 7.0], [2.0, 7.0], [4.0, 7.0]])
    offset, factor = fit_scaler(x)
    got = (x - offset) * factor
    expected = np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]])
    assert np.allclose(got, expected, atol=1e-6), f"ECHEC mise a l'echelle : obtenu {got.tolist()}, attendu {expected.tolist()}"


def _small_problem(seed):
    rng = np.random.default_rng(seed)
    prof = generate(5000, 0x91, order=0, sigma=0.5, rng=rng, spacing=2)
    att = generate(300, 0x91, order=0, sigma=0.5, rng=rng, spacing=2)
    z = sbox_out(prof.plaintexts, 0x91)
    return prof, att, z


def test_same_seed_same_weights():
    prof, _, z = _small_problem(40)
    cfg = TrainConfig(epochs=1, batch_size=100, lr=1e-3, optimizer="rmsprop")
    weights = []
    for _ in range(2):
        torch.manual_seed(7)
        model = AscadMLP(n_samples=2, width=16, n_dense=2)
        train(model, prof.traces, z, cfg, seed=7)
        weights.append(torch.cat([p.detach().flatten() for p in model.parameters()]))
    assert torch.equal(weights[0], weights[1]), "ECHEC deux entrainements a graine egale donnent des poids differents"


def test_network_recovers_an_unmasked_key():
    # No masking, low noise: the network only has to learn HW(z) from one sample.
    # 300 attack traces are far more than needed; rank 0 is expected.
    prof, att, z = _small_problem(41)
    torch.manual_seed(0)
    model = AscadMLP(n_samples=2, width=32, n_dense=3)
    cfg = TrainConfig(epochs=5, batch_size=100, lr=3e-3, optimizer="rmsprop")
    train(model, prof.traces, z, cfg, seed=0)
    scores = scores_from_log_probs(log_softmax_predict(model, att.traces), att.plaintexts, [300])
    got = key_rank(scores[-1], 0x91)
    assert got == 0, f"ECHEC rang apres 300 traces : obtenu {got}, attendu 0"


def test_zaid_desync_parameter_counts():
    from dlmask.nn import zaid_desync50, zaid_desync100

    # desync50: 700 -> pool 2 -> 350 -> pool 25 -> 14 -> pool 4 -> 3 samples x 128 channels = 384
    #   conv 1->32 k1: 64 ; BN 64 ; conv 32->64 k25: 51,200 + 64 = 51,264 ; BN 128
    #   conv 64->128 k3: 24,576 + 128 = 24,704 ; BN 256
    #   dense 384->15: 5,775 ; 15->15: 240 ; 15->15: 240 ; 15->256: 4,096
    expected50 = 64 + 64 + 51_264 + 128 + 24_704 + 256 + 5_775 + 240 + 240 + 4_096
    # desync100: 350 -> pool 50 -> 7 -> pool 2 -> 3 -> 384 again
    #   conv 32->64 k50: 102,400 + 64 = 102,464 ; dense 384->20: 7,700 ; 20->20: 420 x 2 ; 20->256: 5,376
    expected100 = 64 + 64 + 102_464 + 128 + 24_704 + 256 + 7_700 + 420 + 420 + 5_376
    for build, expected in [(zaid_desync50, expected50), (zaid_desync100, expected100)]:
        got = n_trainable(build(700))
        assert got == expected, f"ECHEC parametres {build.__name__} : obtenu {got}, attendu {expected}"
        out = build(700)(torch.zeros(2, 700))
        assert tuple(out.shape) == (2, 256)


def test_standard_scaler_by_hand():
    from dlmask.nn import fit_standard_scaler

    # column (1, 3): mean 2, population std 1 -> (-1, 1)
    offset, factor = fit_standard_scaler(np.array([[1.0], [3.0]]))
    got = ((np.array([[1.0], [3.0]]) - offset) * factor).ravel().tolist()
    expected = [-1.0, 1.0]
    assert np.allclose(got, expected), f"ECHEC standardisation : obtenu {got}, attendu {expected}"
