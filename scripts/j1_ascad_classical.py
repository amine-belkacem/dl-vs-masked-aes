"""Milestone 1: classical attacks on the real ASCADv1 traces (fixed key, no desync).

Steps, all on data/ascad_v1_fixed/ASCAD.h5:

1. Load both sets; the loader checks that every label is Sbox(p[2] ^ k[2]).
2. SNR of every sample for z, z ^ r[2], r[2], z ^ r_out, r_out, on the
   profiling traces (masks known there).
3. Hyperparameters chosen on a validation split of the profiling set, never
   on the attack set: profiling traces 0..44,999 build the POIs and the
   templates, 45,000..49,999 serve as a mock attack set. Choices:
     - second-order CPA: top-k POIs of z ^ r[2] x top-k POIs of r[2], k in {1, 3, 5}
     - templates: K POIs per share, K in {1, 2, 5, 10, 20}
   The configuration with the lowest validation N_GE wins (ties: the simpler one).
4. The winners are rebuilt on all 50,000 profiling traces and run on the
   10,000 attack traces, 100 random orderings.

What the attacker knows: second-order CPA here is "POI-profiled": it uses the
masks of the profiling set to locate the two leaking samples, then attacks
without any mask. A blind second-order CPA over all 700 x 699 / 2 pairs is
another experiment (later milestone).

Outputs: results/j1_*.csv, figures/j1_snr.png, figures/j1_ge_curves.png.
"""

from __future__ import annotations

import csv
import itertools
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dlmask.ascad import DATA_DIR, MASK_R2, MASK_ROUT, load  # noqa: E402
from dlmask.cpa import higher_order_scores  # noqa: E402
from dlmask.likelihood import scores_from_log_probs  # noqa: E402
from dlmask.metrics import evaluate, log_checkpoints, n_ge  # noqa: E402
from dlmask.snr import snr, top_samples  # noqa: E402
from dlmask.templates import MaskedTemplateAttack  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
SEED = 2026
N_EXPERIMENTS = 100
N_VALIDATION = 5000
CPA_K = [1, 3, 5]
TEMPLATE_K = [1, 2, 5, 10, 20]

TEAL, VIOLET, MAGENTA, YELLOW, GREY = "#1baf7a", "#6250d6", "#e87ba4", "#eda100", "#8a8986"


def snr_maps(prof) -> dict[str, np.ndarray]:
    z = prof.z
    r2, rout = prof.masks[:, MASK_R2], prof.masks[:, MASK_ROUT]
    return {
        "z (unmasked)": snr(prof.traces, z),
        "z ^ r[2]": snr(prof.traces, z ^ r2),
        "r[2]": snr(prof.traces, r2),
        "z ^ r_out": snr(prof.traces, z ^ rout),
        "r_out": snr(prof.traces, rout),
    }


def make_cpa2(pois_v: list[int], pois_m: list[int]):
    pairs = [(a, b) for a, b in itertools.product(pois_v, pois_m) if a != b]

    def attack(t, p, cps):
        return higher_order_scores(t, p, cps, pairs)

    return attack


def fit_templates(traces, z, masks, k: int, snr_v, snr_m) -> MaskedTemplateAttack:
    return MaskedTemplateAttack.fit(traces, z, masks, top_samples(snr_v, k), top_samples(snr_m, k))


def run_template_attack(model: MaskedTemplateAttack, traces, plaintexts, key, checkpoints, rng):
    # log P(z | trace) is computed once for every attack trace; each experiment
    # then only reorders those rows. evaluate() permutes its "traces" argument,
    # so the log-probabilities are passed in their place.
    log_probs = model.log_probs_z(traces)

    def attack(lp, p, cps):
        return scores_from_log_probs(lp, p, cps)

    return evaluate(attack, log_probs, plaintexts, key, checkpoints, N_EXPERIMENTS, rng)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    path = DATA_DIR / "ASCAD.h5"
    t0 = time.perf_counter()

    prof = load(path, "Profiling_traces")
    att = load(path, "Attack_traces")
    print(f"loaded {prof.traces.shape[0]} profiling + {att.traces.shape[0]} attack traces, "
          f"key byte 2 = 0x{att.key:02x}, labels checked")

    # --- SNR -----------------------------------------------------------------
    maps = snr_maps(prof)
    with open(RESULTS / "j1_snr.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample", *maps])
        for s in range(prof.traces.shape[1]):
            w.writerow([s, *(f"{m[s]:.5f}" for m in maps.values())])
    for name, m in maps.items():
        print(f"SNR {name:13s} max {m.max():.4f} at sample {int(m.argmax())}")

    fig, ax = plt.subplots(figsize=(8, 4))
    for (name, m), color in zip(maps.items(), [GREY, TEAL, VIOLET, MAGENTA, YELLOW]):
        ax.plot(m, color=color, linewidth=1.0, label=f"{name} (max {m.max():.2f} @ {int(m.argmax())})")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 20)
    floor = 255 / prof.traces.shape[0]
    ax.axhline(floor, color=GREY, linestyle=":", linewidth=1)
    ax.text(380, floor * 0.55, "estimation floor ~ 255 / N", color=GREY, fontsize=8)
    ax.set_xlabel("sample (ASCAD window, 700 samples)")
    ax.set_ylabel("SNR")
    ax.set_title("ASCADv1 fixed key, 50,000 profiling traces: where each share leaks", fontsize=10)
    ax.legend(fontsize=8, ncol=2, loc="upper left", framealpha=0.95)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "j1_snr.png", dpi=150)
    plt.close(fig)

    # --- hyperparameters on a validation split of the profiling set ----------
    n_fit = prof.traces.shape[0] - N_VALIDATION
    fit_t, val_t = prof.traces[:n_fit], prof.traces[n_fit:]
    fit_z, fit_m = prof.z[:n_fit], prof.masks[:n_fit, MASK_R2]
    val_p = prof.plaintexts[n_fit:]
    snr_v = snr(fit_t, fit_z ^ fit_m)
    snr_m = snr(fit_t, fit_m)
    val_cps = log_checkpoints(1, N_VALIDATION, per_decade=12)

    selection = []
    for k in CPA_K:
        attack = make_cpa2(top_samples(snr_v, k), top_samples(snr_m, k))
        out = evaluate(attack, val_t, val_p, prof.key, val_cps, N_EXPERIMENTS, rng)
        selection.append(("cpa2", k, n_ge(val_cps, out["ge"]), out["ge"][-1]))
    for k in TEMPLATE_K:
        model = fit_templates(fit_t, fit_z, fit_m, k, snr_v, snr_m)
        out = run_template_attack(model, val_t, val_p, prof.key, val_cps, rng)
        selection.append(("templates", k, n_ge(val_cps, out["ge"]), out["ge"][-1]))
    with open(RESULTS / "j1_selection.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["attack", "k_pois_per_share", "validation_n_ge", "validation_ge_at_5000"])
        for a, k, found, ge_end in selection:
            w.writerow([a, k, "" if found is None else found, f"{ge_end:.2f}"])
            print(f"validation {a:9s} k={k:2d}  N_GE={found}  GE@{N_VALIDATION}={ge_end:.2f}")

    def best(name: str) -> int:
        rows = [r for r in selection if r[0] == name]
        # lowest N_GE (None = not reached, worst), then lowest final GE, then smallest k
        return min(rows, key=lambda r: (r[2] is None, r[2] or 0, r[3], r[1]))[1]

    k_cpa, k_tpl = best("cpa2"), best("templates")

    # --- final attack on the 10,000 attack traces ------------------------------
    snr_v_all = snr(prof.traces, prof.z ^ prof.masks[:, MASK_R2])
    snr_m_all = snr(prof.traces, prof.masks[:, MASK_R2])
    cps = log_checkpoints(1, att.traces.shape[0], per_decade=12)
    pois = {"cpa2": (top_samples(snr_v_all, k_cpa), top_samples(snr_m_all, k_cpa)),
            "templates": (top_samples(snr_v_all, k_tpl), top_samples(snr_m_all, k_tpl))}
    final = {
        f"second-order CPA (k={k_cpa})": (
            evaluate(make_cpa2(*pois["cpa2"]), att.traces, att.plaintexts, att.key, cps, N_EXPERIMENTS, rng),
            VIOLET,
        ),
        f"templates, mask summed out (K={k_tpl})": (
            run_template_attack(
                MaskedTemplateAttack.fit(prof.traces, prof.z, prof.masks[:, MASK_R2], *pois["templates"]),
                att.traces, att.plaintexts, att.key, cps, rng,
            ),
            TEAL,
        ),
    }

    with open(RESULTS / "j1_ge_curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["attack", "n_traces", "ge", "success_rate"])
        for name, (out, _) in final.items():
            for i, n in enumerate(cps):
                w.writerow([name, n, f"{out['ge'][i]:.4f}", f"{out['success_rate'][i]:.4f}"])
    with open(RESULTS / "j1_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["attack", "pois_masked_value", "pois_mask", "n_experiments", "n_ge", "ge_at_10000"])
        for (name, (out, _)), key in zip(final.items(), ["cpa2", "templates"]):
            found = n_ge(cps, out["ge"])
            w.writerow([name, " ".join(map(str, pois[key][0])), " ".join(map(str, pois[key][1])),
                        N_EXPERIMENTS, "" if found is None else found, f"{out['ge'][-1]:.2f}"])
            print(f"ATTACK {name:40s} N_GE = {found}  GE@10000 = {out['ge'][-1]:.2f}")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, (out, color) in final.items():
        q1, q3 = np.percentile(out["ranks"], [25, 75], axis=0)
        ax.fill_between(cps, q1, q3, color=color, alpha=0.15, linewidth=0)
        found = n_ge(cps, out["ge"])
        label = f"{name}: N_GE = {found if found is not None else 'not reached'}"
        ax.plot(cps, out["ge"], color=color, linewidth=1.8, label=label)
    ax.axhline(1.0, color=GREY, linestyle=":", linewidth=1)
    ax.set_xscale("log")
    ax.set_ylim(-4, 256)
    ax.set_xlabel("number of attack traces")
    ax.set_ylabel("guessing entropy (rank of k[2])")
    ax.set_title(f"ASCADv1 fixed key, no desync, {N_EXPERIMENTS} random orderings of the attack set\n"
                 "line: GE, band: 25-75 % of the runs", fontsize=10)
    ax.legend(fontsize=9, loc="upper right", framealpha=0.95)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(FIGURES / "j1_ge_curves.png", dpi=150)
    plt.close(fig)
    print(f"done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
