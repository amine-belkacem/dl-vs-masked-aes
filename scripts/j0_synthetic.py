"""Milestone 0 figures, on synthetic traces only (no ASCAD yet).

1. GE against the number of traces for three cases at sigma = 1:
   no masking + first-order CPA, first-order masking + first-order CPA
   (must fail), first-order masking + second-order CPA.
2. Measured |rho| of the (combined) leaking sample against the closed form
   of synth.theoretical_rho, for masking orders 0, 1, 2 and several noise levels.

Outputs: results/j0_ge_curves.csv, results/j0_summary.csv, results/j0_rho_vs_sigma.csv,
figures/j0_ge_curves.png, figures/j0_rho_vs_sigma.png.

    python scripts/j0_synthetic.py           # full run, a few minutes on a laptop
    python scripts/j0_synthetic.py --quick   # CI smoke run, writes to build/j0_quick
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dlmask.cpa import centered_product, correlation_matrix_at, correlation_scores, higher_order_scores  # noqa: E402
from dlmask.metrics import evaluate, log_checkpoints, n_ge  # noqa: E402
from dlmask.synth import generate, theoretical_rho  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KEY = 0xA7
SEED = 2026

# Palette of the repository: teal, violet, magenta, yellow, green; grey for references.
TEAL, VIOLET, MAGENTA, GREY = "#1baf7a", "#6250d6", "#e87ba4", "#8a8986"


def ge_cases(sigma: float, n_pool: int, n_max: int, n_experiments: int, rng: np.random.Generator):
    checkpoints = log_checkpoints(1, n_max, per_decade=12)
    plain = generate(n_pool, KEY, order=0, sigma=sigma, rng=rng)
    masked = generate(n_pool, KEY, order=1, sigma=sigma, rng=rng)

    def cpa2(t, p, cps):
        return higher_order_scores(t, p, cps, [masked.leak_samples])

    cases = [
        ("no masking, CPA order 1", plain, correlation_scores, TEAL),
        ("masking d=1, CPA order 1", masked, correlation_scores, GREY),
        ("masking d=1, CPA order 2", masked, cpa2, VIOLET),
    ]
    results = []
    for name, data, attack, color in cases:
        out = evaluate(attack, data.traces, data.plaintexts, KEY, checkpoints, n_experiments, rng)
        results.append((name, color, out))
    return checkpoints, results


def rho_sweep(sigmas, orders, n_traces: int, rng: np.random.Generator):
    rows = []
    for order in orders:
        for sigma in sigmas:
            data = generate(n_traces, KEY, order=order, sigma=sigma, rng=rng)
            leak = data.traces if order == 0 else centered_product(data.traces, [data.leak_samples])
            rho = correlation_matrix_at(leak, data.plaintexts, [n_traces])[0, KEY, 0]
            rows.append((order, sigma, abs(rho), theoretical_rho(order, sigma)))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="small run for CI, written to build/j0_quick")
    args = parser.parse_args()

    if args.quick:
        results_dir = figures_dir = ROOT / "build" / "j0_quick"
        n_pool, n_max, n_exp, n_rho = 3000, 1000, 5, 20_000
    else:
        results_dir, figures_dir = ROOT / "results", ROOT / "figures"
        n_pool, n_max, n_exp, n_rho = 50_000, 5000, 100, 200_000
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    sigma = 1.0

    # --- 1. GE curves -----------------------------------------------------------
    checkpoints, results = ge_cases(sigma, n_pool, n_max, n_exp, rng)
    with open(results_dir / "j0_ge_curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "n_traces", "ge", "ge_std", "success_rate"])
        for name, _, out in results:
            std = out["ranks"].std(axis=0)
            for i, n in enumerate(checkpoints):
                w.writerow([name, n, f"{out['ge'][i]:.4f}", f"{std[i]:.4f}", f"{out['success_rate'][i]:.4f}"])
    with open(results_dir / "j0_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "sigma", "n_experiments", "n_ge", "ge_at_max", "max_traces"])
        for name, _, out in results:
            found = n_ge(checkpoints, out["ge"])
            w.writerow([name, sigma, n_exp, "" if found is None else found, f"{out['ge'][-1]:.2f}", checkpoints[-1]])
            print(f"{name:28s} N_GE = {found if found is not None else f'not reached in {checkpoints[-1]}'}")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, color, out in results:
        q1, q3 = np.percentile(out["ranks"], [25, 75], axis=0)
        ax.fill_between(checkpoints, q1, q3, color=color, alpha=0.15, linewidth=0, step=None)
        ax.plot(checkpoints, out["ge"], color=color, linewidth=1.8, label=name)
    ax.axhline(1.0, color=GREY, linestyle=":", linewidth=1)
    ax.text(checkpoints[0], 1.15, "GE = 1", color=GREY, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("number of attack traces")
    ax.set_ylabel("guessing entropy (rank of the true key)")
    ax.set_ylim(-4, 256)  # a rank lies in [0, 255]; a random guess averages 127.5
    ax.set_title(f"Synthetic HW leakage, sigma = {sigma}, {n_exp} random attack sets\n"
                 "line: mean rank (GE), band: 25-75 % of the runs", fontsize=10)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.95)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(figures_dir / "j0_ge_curves.png", dpi=150)
    plt.close(fig)

    # --- 2. rho against theory ----------------------------------------------------
    sigmas = [0.25, 0.5, 1.0, 2.0, 4.0]
    rows = rho_sweep(sigmas, [0, 1, 2], n_rho, rng)
    with open(results_dir / "j0_rho_vs_sigma.csv", "w", newline="") as f:
        w = csv.writer(f)
        # gap_in_std_err: (measured - theory) * sqrt(N). The standard error of a
        # correlation estimate is about 1/sqrt(N) whatever rho, so a relative error
        # blows up for tiny rho while this stays comparable across rows.
        w.writerow(["order", "sigma", "n_traces", "rho_measured", "rho_theory", "gap_in_std_err"])
        for order, s, measured, theory in rows:
            gap = (measured - theory) * np.sqrt(n_rho)
            w.writerow([order, s, n_rho, f"{measured:.5f}", f"{theory:.5f}", f"{gap:+.2f}"])

    fig, ax = plt.subplots(figsize=(7, 4.2))
    fine = np.geomspace(sigmas[0], sigmas[-1], 100)
    for order, color in zip([0, 1, 2], [TEAL, VIOLET, MAGENTA]):
        ax.plot(fine, [theoretical_rho(order, s) for s in fine], color=color, linewidth=1.2, linestyle="--")
        pts = [(s, m) for o, s, m, _ in rows if o == order]
        ax.plot(*zip(*pts), "o", color=color, label=f"d = {order} (measured)")
    ax.axhline(1 / np.sqrt(n_rho), color=GREY, linestyle=":", linewidth=1)
    ax.text(sigmas[0], 1.25 / np.sqrt(n_rho), f"1/sqrt(N), N = {n_rho:,}", color=GREY, fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(sigmas, [f"{v:g}" for v in sigmas])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("noise sigma (HW units)")
    ax.set_ylabel("|rho| with HW(Sbox(p ^ k))")
    ax.set_title("Dots: measured. Dashed: closed form sqrt(2*4^-d) / (2 + sigma^2)^((d+1)/2)", fontsize=10)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(figures_dir / "j0_rho_vs_sigma.png", dpi=150)
    plt.close(fig)

    worst = max(rows, key=lambda r: abs(r[2] - r[3]))
    print(f"largest gap to theory: d={worst[0]} sigma={worst[1]} measured {worst[2]:.5f} "
          f"vs {worst[3]:.5f}, i.e. {(worst[2] - worst[3]) * np.sqrt(n_rho):+.2f} standard errors")


if __name__ == "__main__":
    main()
