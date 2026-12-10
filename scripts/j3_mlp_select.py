"""Milestone 3: fix the MLP of milestone 2, choosing its settings on validation traces only.

In milestone 2 the ASCAD-shaped MLP (6 dense layers of 200) failed on 5 seeds
out of 5 with [0, 1] inputs and RMSprop at 1e-5: under-trained. Here I try
three input scalings and three learning rates, and read the guessing entropy
on the 5,000 validation traces of the profiling set every 10 epochs. The
attack set is never touched.

The selection criterion is the validation N_GE, averaged over the seeds given
(a config that fails on one seed counts as failed there). Ties go to the
smaller number of epochs.

    python scripts/j3_mlp_select.py --seed 0     # one seed per process, run two in parallel
    python scripts/j3_mlp_select.py --seed 1

Writes results/j3_mlp_selection_seed<k>.csv.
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
from dlmask.metrics import evaluate, log_checkpoints, n_ge
from dlmask.nn import SCALERS, AscadMLP, TrainConfig, log_softmax_predict, train

ROOT = Path(__file__).resolve().parents[1]
N_TRAIN = 45_000
EPOCHS = 100
EVAL_EVERY = 10
N_EXPERIMENTS = 50
CONFIGS = [(s, lr) for s in ("minmax01", "standard") for lr in (1e-5, 1e-4, 1e-3)] + [("raw", 1e-5)]
CHECKPOINTS = log_checkpoints(1, 5000, per_decade=12)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)

    prof = load(DATA_DIR / "ASCAD.h5", "Profiling_traces")
    order = np.random.default_rng(args.seed).permutation(prof.traces.shape[0])
    x_all, y_all, p_all = prof.traces[order], prof.labels[order], prof.plaintexts[order]

    out_path = ROOT / "results" / f"j3_mlp_selection_seed{args.seed}.csv"
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "scaling", "lr", "epoch", "train_loss", "val_loss", "val_n_ge", "val_ge_at_5000"])
        for scaling, lr in CONFIGS:
            offset, factor = SCALERS[scaling](prof.traces)
            x = (x_all - offset) * factor
            x_tr, x_val = x[:N_TRAIN], x[N_TRAIN:]

            def watch(model, record):
                if record["epoch"] % EVAL_EVERY:
                    return
                lp = log_softmax_predict(model, x_val)
                ge = evaluate(lambda a, b, c: scores_from_log_probs(a, b, c), lp, p_all[N_TRAIN:], prof.key,
                              CHECKPOINTS, N_EXPERIMENTS, np.random.default_rng(0))["ge"]
                found = n_ge(CHECKPOINTS, ge)
                w.writerow([args.seed, scaling, lr, record["epoch"], f"{record['train_loss']:.4f}",
                            f"{record['val_loss']:.4f}", "" if found is None else found, f"{ge[-1]:.2f}"])
                f.flush()
                print(f"seed {args.seed} {scaling:8s} lr={lr:g} epoch {record['epoch']:3d} "
                      f"val_loss {record['val_loss']:.4f} N_GE {found}", flush=True)

            torch.manual_seed(args.seed)
            model = AscadMLP(prof.traces.shape[1])
            t0 = time.perf_counter()
            train(model, x_tr, y_all[:N_TRAIN], TrainConfig(EPOCHS, 100, lr, "rmsprop"), args.seed,
                  x_val, y_all[N_TRAIN:], on_epoch_end=watch)
            print(f"  {scaling} lr={lr:g}: {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
