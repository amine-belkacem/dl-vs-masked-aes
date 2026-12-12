"""Milestone 3 report: traces-to-key for every attack, desynchronisation and key setting.

Inputs, all produced by other scripts:
- results/j3_classical{,_var}.csv + build/j3/<data>_{cpa2,templates}_ge.npy (j3_classical.py)
- results/j3_runs/*.csv + build/j3/<tag>_seed<k>_ge.npy                (j3_train.py)
- results/j2_runs_cnn.csv + build/j2/cnn_seed<k>_ge.npy                (j2_train.py, CNN on desync 0)

The median over seeds counts a seed that never breaks the key as infinite
(shown ">10,000"), so failures cannot be hidden by averaging the survivors.

Writes results/j3_table.csv, figures/j3_desync.png (fixed key) and, once the
variable-key results exist, figures/j3_variable.png.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dlmask.metrics import median_with_failures  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = list(range(1, 1001)) + list(range(1100, 10_001, 100))
LEVELS = ["desync0", "desync50", "desync100"]
TEAL, VIOLET, MAGENTA, YELLOW, GREY = "#1baf7a", "#6250d6", "#e87ba4", "#eda100", "#8a8986"
MLP_TAG = "mlp_standard_lr0.001_ep10"
CNN_TAG = {
    "desync0": "cnn_minmax01_lr0.005_ep50",
    "desync50": "cnn_d50_minmax01_lr0.005_ep50",
    "desync100": "cnn_d100_minmax01_lr0.01_ep50",
}
# Variable key: settings re-chosen on variable-key validation traces (scripts/j3_select.py).
# On desync 50/100 no setting tried made the CNN learn, so the reference runs stay.
VAR_TAG = {
    ("mlp", "desync0"): "mlp_standard_lr0.0001_ep30",
    ("mlp", "desync50"): "mlp_standard_lr0.0001_ep30",
    ("mlp", "desync100"): "mlp_standard_lr0.0001_ep30",
    ("cnn", "desync0"): "cnn_standard_lr0.001_ep50",
}


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def network_runs(data: str, attack: str) -> tuple[list[dict], list[np.ndarray]]:
    """Per-seed rows and GE curves of one network on one file."""
    if attack == "cnn" and data == "desync0":
        rows = read_rows(ROOT / "results" / "j2_runs_cnn.csv")
        curves = [ROOT / "build" / "j2" / f"cnn_seed{r['seed']}_ge.npy" for r in rows]
    else:
        level = data.removeprefix("var_")
        default = CNN_TAG[level] if attack == "cnn" else MLP_TAG
        tag = f"{data}_{VAR_TAG.get((attack, level), default) if data.startswith('var_') else default}"
        rows = read_rows(ROOT / "results" / "j3_runs" / f"{tag}.csv")
        curves = [ROOT / "build" / "j3" / f"{tag}_seed{r['seed']}_ge.npy" for r in rows]
    return rows, [np.load(p) for p in curves if p.exists()]


def show_median(values: list[str]) -> str:
    med = median_with_failures([float(v) if v else None for v in values])
    return ">10000" if np.isinf(med) else f"{med:.0f}"


def panel_row(prefix: str, classical: dict, title: str, out: Path) -> list[dict]:
    """One figure with three desync panels; returns the table rows it was drawn from."""
    table = []
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.9), sharey=True)
    for ax, level in zip(axes, LEVELS):
        data = prefix + level
        seeds_note = []
        for attack, color, label in (("cpa2", VIOLET, "second-order CPA"), ("templates", TEAL, "templates")):
            row = classical.get((data, attack))
            if row is None:
                continue
            table.append({"data": data, "attack": attack, "seeds_ok": "deterministic", "n_ge": row["n_ge"] or ">10000",
                          "n_ge0": row["n_ge0"] or ">10000", "device": "cpu", "settings": ""})
            curve = ROOT / "build" / "j3" / f"{data}_{attack}_ge.npy"
            if curve.exists():
                ax.plot(CHECKPOINTS, np.load(curve), color=color, linewidth=1.8, label=label)
        for attack, color, label in (("cnn", MAGENTA, "CNN (Zaid et al.)"), ("mlp", YELLOW, "MLP (standardised inputs)")):
            rows, curves = network_runs(data, attack)
            if not rows:
                continue
            ok = sum(1 for r in rows if r["n_ge"])
            table.append({"data": data, "attack": attack, "seeds_ok": f"{ok}/{len(rows)}",
                          "n_ge": show_median([r["n_ge"] for r in rows]),
                          "n_ge0": show_median([r["n_ge0"] for r in rows]),
                          "device": rows[0].get("device", "cpu"),
                          "settings": f"{rows[0].get('scaling', 'minmax01')}, lr {float(rows[0].get('lr', 5e-3)):g}, {rows[0]['epochs']} ep"})
            for c in curves:
                ax.plot(CHECKPOINTS, c, color=color, linewidth=0.6, alpha=0.4)
            if curves:
                ax.plot(CHECKPOINTS, np.median(curves, axis=0), color=color, linewidth=2.0, label=label)
            seeds_note.append(f"{attack.upper()} {ok}/{len(rows)}")
        ax.axhline(1.0, color=GREY, linestyle=":", linewidth=1)
        ax.set_xscale("log")
        ax.set_ylim(-4, 256)
        ax.set_title(f"{level.replace('desync', 'desync ')}  (seeds that succeed: {', '.join(seeds_note)})", fontsize=10)
        ax.set_xlabel("number of attack traces")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("guessing entropy (rank of k[2])")
    fig.suptitle(title, fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return table


def main() -> None:
    classical = {(r["data"], r["attack"]): r
                 for name in ("j3_classical.csv", "j3_classical_var.csv") for r in read_rows(ROOT / "results" / name)}
    figures = ROOT / "figures"
    table = panel_row("", classical, "ASCADv1 fixed key: what a random time shift costs each attack (thin lines: each seed)",
                      figures / "j3_desync.png")
    if any(data.startswith("var_") for data, _ in classical):
        table += panel_row("var_", classical, "ASCADv1 variable key: profiling on random keys, attack on a key never seen",
                           figures / "j3_variable.png")

    with open(ROOT / "results" / "j3_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["data", "attack", "seeds_ok", "n_ge", "n_ge0", "device", "settings"])
        w.writeheader()
        w.writerows(table)
    for r in table:
        print(f"{r['data']:10s} {r['attack']:10s} seeds {r['seeds_ok']:13s} N_GE {r['n_ge']:>7s}  N_GE0 {r['n_ge0']:>7s}  {r['device']:5s} {r['settings']}")


if __name__ == "__main__":
    main()
