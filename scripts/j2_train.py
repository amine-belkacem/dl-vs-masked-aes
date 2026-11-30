"""Milestone 2: train the reference networks on ASCADv1 (fixed key, no desync), several seeds.

Protocol (same as Zaid et al. for the CNN, applied to both networks):
- the 50,000 profiling traces are shuffled with the seed; 45,000 train,
  5,000 are only watched (validation loss), no early stopping, the model of
  the last epoch is kept;
- each sample is standardised then scaled to [0, 1], with statistics of the
  profiling set only;
- the network outputs log P(z | trace) for the 10,000 attack traces, and the
  key ranking is the same code as the templates (likelihood.py).

Per seed, two numbers are reported:
- N_GE   : GE stays <= 1 from there on (this repository's metric);
- N_GE0  : mean rank stays exactly 0 (the metric of Zaid et al.), to compare
           with their 191 traces.

    python scripts/j2_train.py --model cnn --seeds 0 1 2 3 4
    python scripts/j2_train.py --model mlp --seeds 0 1 2 3 4

Each run writes one row to results/j2_runs_<model>.csv (replacing an older row
for the same seed; one file per model so both can train at the same time) and keeps the attack log-probabilities in build/j2/.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from dlmask.ascad import DATA_DIR, load
from dlmask.likelihood import scores_from_log_probs
from dlmask.metrics import evaluate, n_ge
from dlmask.nn import (
    ASCAD_MLP_CONFIG,
    ZAID_CONFIG,
    AscadMLP,
    ZaidCNN,
    fit_scaler,
    log_softmax_predict,
    n_trainable,
    train,
)

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "j2"
RESULTS = ROOT / "results"
N_TRAIN = 45_000
N_EXPERIMENTS = 100
EVAL_SEED = 2026  # same attack orderings for every network and seed
# every trace count up to 1,000 (to read N_GE0 exactly), then a coarse grid
CHECKPOINTS = list(range(1, 1001)) + list(range(1100, 10_001, 100))

MODELS = {"cnn": (ZaidCNN, ZAID_CONFIG), "mlp": (AscadMLP, ASCAD_MLP_CONFIG)}
FIELDS = ["model", "seed", "params", "epochs", "train_seconds", "final_train_loss", "final_val_loss",
          "final_val_acc", "n_ge", "n_ge0", "ge_at_100", "ge_at_300", "ge_at_1000", "torch", "threads"]


def run(model_name: str, seed: int, prof, att) -> dict:
    build_model, config = MODELS[model_name]
    rng = np.random.default_rng(seed)
    order = rng.permutation(prof.traces.shape[0])
    x, y = prof.traces[order], prof.labels[order]
    offset, factor = fit_scaler(prof.traces)
    x = (x - offset) * factor
    x_att = (att.traces - offset) * factor

    torch.manual_seed(seed)
    model = build_model(prof.traces.shape[1])
    t0 = time.perf_counter()
    history = train(model, x[:N_TRAIN], y[:N_TRAIN], config, seed, x[N_TRAIN:], y[N_TRAIN:],
                    log_every=max(1, config.epochs // 10))
    seconds = time.perf_counter() - t0

    log_probs = log_softmax_predict(model, x_att)
    BUILD.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(BUILD / f"{model_name}_seed{seed}.npz", log_probs=log_probs.astype(np.float32))

    def attack(lp, p, cps):
        return scores_from_log_probs(lp, p, cps)

    out = evaluate(attack, log_probs, att.plaintexts, att.key, CHECKPOINTS, N_EXPERIMENTS,
                   np.random.default_rng(EVAL_SEED))
    ge = out["ge"]
    np.save(BUILD / f"{model_name}_seed{seed}_ge.npy", ge)
    at = {n: float(ge[CHECKPOINTS.index(n)]) for n in (100, 300, 1000)}
    last = history[-1]
    return {
        "model": model_name, "seed": seed, "params": n_trainable(model), "epochs": config.epochs,
        "train_seconds": f"{seconds:.0f}", "final_train_loss": f"{last['train_loss']:.4f}",
        "final_val_loss": f"{last['val_loss']:.4f}", "final_val_acc": f"{last['val_acc']:.4f}",
        "n_ge": n_ge(CHECKPOINTS, ge) or "", "n_ge0": n_ge(CHECKPOINTS, ge, threshold=0.0) or "",
        "ge_at_100": f"{at[100]:.2f}", "ge_at_300": f"{at[300]:.2f}", "ge_at_1000": f"{at[1000]:.2f}",
        "torch": torch.__version__, "threads": torch.get_num_threads(),
    }


def save_row(row: dict) -> None:
    runs_csv = RESULTS / f"j2_runs_{row['model']}.csv"
    rows = []
    if runs_csv.exists():
        with open(runs_csv, newline="") as f:
            rows = [r for r in csv.DictReader(f) if not (r["model"] == row["model"] and r["seed"] == str(row["seed"]))]
    rows.append({k: str(v) for k, v in row.items()})
    rows.sort(key=lambda r: (r["model"], int(r["seed"])))
    with open(runs_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()

    torch.use_deterministic_algorithms(True)
    path = DATA_DIR / "ASCAD.h5"
    prof, att = load(path, "Profiling_traces"), load(path, "Attack_traces")
    for seed in args.seeds:
        print(f"== {args.model} seed {seed}")
        row = run(args.model, seed, prof, att)
        save_row(row)
        print(f"   {row['train_seconds']} s, val acc {row['final_val_acc']}, "
              f"N_GE = {row['n_ge'] or 'not reached'}, N_GE0 = {row['n_ge0'] or 'not reached'}")


if __name__ == "__main__":
    main()
