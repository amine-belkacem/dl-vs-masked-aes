"""Milestone 2 report: networks (every seed) against the classical attacks of milestone 1.

Reads results/j2_runs_<model>.csv, the per-seed GE curves kept in build/j2/ by
j2_train.py, and results/j1_ge_curves.csv. Writes results/j2_summary.csv and
figures/j2_ge_curves.png.

    python scripts/j2_report.py
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "j2"
CHECKPOINTS = list(range(1, 1001)) + list(range(1100, 10_001, 100))  # same grid as j2_train.py
REFERENCE_ZAID_N0 = 191  # Zaid et al., TCHES 2020, as quoted by Berreby & Sauvage, arXiv 2309.13170, sec. 1.3.2

TEAL, VIOLET, MAGENTA, YELLOW, GREY = "#1baf7a", "#6250d6", "#e87ba4", "#eda100", "#8a8986"
STYLE = {"cnn": (MAGENTA, "CNN (Zaid et al. shape)"), "mlp": (YELLOW, "MLP (ASCAD paper shape)")}


def _int_or_none(text: str) -> int | None:
    return int(text) if text else None


def main() -> None:
    runs = []
    for path in sorted((ROOT / "results").glob("j2_runs_*.csv")):
        with open(path, newline="") as f:
            runs += list(csv.DictReader(f))
    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        by_model[r["model"]].append(r)

    summary = []
    for model, rows in sorted(by_model.items()):
        ge_ok = [_int_or_none(r["n_ge"]) for r in rows]
        ge0_ok = [_int_or_none(r["n_ge0"]) for r in rows]
        reached = [v for v in ge_ok if v is not None]
        reached0 = [v for v in ge0_ok if v is not None]

        def stats(values):
            if not values:
                return "", "", ""
            q1, med, q3 = np.percentile(values, [25, 50, 75])
            return f"{med:.0f}", f"{q1:.0f}", f"{q3:.0f}"

        med, q1, q3 = stats(reached)
        med0, q10, q30 = stats(reached0)
        summary.append({
            "model": model, "seeds": len(rows), "params": rows[0]["params"],
            "seeds_failed_n_ge": len(ge_ok) - len(reached), "n_ge_median": med, "n_ge_q1": q1, "n_ge_q3": q3,
            "seeds_failed_n_ge0": len(ge0_ok) - len(reached0), "n_ge0_median": med0, "n_ge0_q1": q10, "n_ge0_q3": q30,
            "train_seconds_median": f"{np.median([float(r['train_seconds']) for r in rows]):.0f}",
        })
    with open(ROOT / "results" / "j2_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(s)

    # --- figure ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    with open(ROOT / "results" / "j1_ge_curves.csv", newline="") as f:
        j1 = defaultdict(lambda: ([], []))
        for r in csv.DictReader(f):
            j1[r["attack"]][0].append(int(r["n_traces"]))
            j1[r["attack"]][1].append(float(r["ge"]))
    for (name, (n, ge)), color in zip(j1.items(), [VIOLET, TEAL]):
        ax.plot(n, ge, color=color, linewidth=1.6, label=f"{name} (masks known at profiling)")

    for model, rows in sorted(by_model.items()):
        color, label = STYLE.get(model, (GREY, model))
        curves = []
        for r in rows:
            path = BUILD / f"{model}_seed{r['seed']}_ge.npy"
            if path.exists():
                curves.append(np.load(path))
                ax.plot(CHECKPOINTS, curves[-1], color=color, linewidth=0.7, alpha=0.45)
        if curves:
            ax.plot(CHECKPOINTS, np.median(curves, axis=0), color=color, linewidth=2.0,
                    label=f"{label}: median of {len(curves)} seeds (thin: each seed)")
    ax.axvline(REFERENCE_ZAID_N0, color=GREY, linestyle="--", linewidth=1)
    ax.text(REFERENCE_ZAID_N0 * 1.05, 230, "191: Zaid et al.\n(GE = 0)", color=GREY, fontsize=8, va="top")
    ax.axhline(1.0, color=GREY, linestyle=":", linewidth=1)
    ax.set_xscale("log")
    ax.set_ylim(-4, 256)
    ax.set_xlabel("number of attack traces")
    ax.set_ylabel("guessing entropy (rank of k[2])")
    ax.set_title("ASCADv1 fixed key, no desync: networks (no mask ever seen) vs classical attacks", fontsize=10)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, frameon=False)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "j2_ge_curves.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
