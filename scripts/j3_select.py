"""Milestone 3: choose a network's learning rate (and stopping epoch) on validation traces.

Generalises j3_mlp_select.py to any file and any network. The 5,000 last
profiling traces (after the seed's shuffle) are the validation set; the
attack set is never read. Every --eval-every epochs the guessing entropy on
the validation traces is measured and written down.

With variable keys the validation traces carry their own keys; the loader
turns them into a virtual key 0 (see ascad.load), so the same ranking code
applies.

--pois K is the sanity check used when a network learns nothing: it keeps
only the K samples where the masked value and the K where the mask leak most
(SNR on the training part, masks known there), so a small MLP gets the
information on a plate. If even that fails, the problem is the pipeline, not
the tuning.

    python scripts/j3_select.py --data var_desync0 --model mlp --scaling standard \\
        --lrs 1e-4 3e-5 --epochs 50 --eval-every 5 --seeds 0 1

Writes results/j3_select/<data>_<model>_<scaling>[_pois<K>].csv.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch  # noqa: E402

from dlmask.ascad import DATASETS, load  # noqa: E402
from dlmask.likelihood import scores_from_log_probs  # noqa: E402
from dlmask.metrics import evaluate, log_checkpoints, n_ge  # noqa: E402
from dlmask.nn import SCALERS, AscadMLP, TrainConfig, log_softmax_predict, train  # noqa: E402
from dlmask.snr import snr, top_samples  # noqa: E402
from j3_train import MODELS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
N_VALIDATION = 5000
N_EXPERIMENTS = 50
CHECKPOINTS = log_checkpoints(1, N_VALIDATION, per_decade=12)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", choices=sorted(DATASETS), required=True)
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--scaling", choices=sorted(SCALERS))
    parser.add_argument("--lrs", type=float, nargs="+", required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--pois", type=int, default=0, help="sanity check: keep K POIs per share, MLP only")
    args = parser.parse_args()
    if args.pois and args.model != "mlp":
        parser.error("--pois is meant for the MLP")

    build_model, default_config, default_scaling = MODELS[args.model]
    scaling = args.scaling or default_scaling
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prof = load(DATASETS[args.data], "Profiling_traces")
    n_fit = prof.traces.shape[0] - N_VALIDATION

    tag = f"{args.data}_{args.model}_{scaling}" + (f"_pois{args.pois}" if args.pois else "")
    out = ROOT / "results" / "j3_select" / f"{tag}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["data", "model", "scaling", "pois", "seed", "lr", "epoch", "train_loss", "val_loss",
                    "val_n_ge", "val_ge_at_5000", "seconds", "device"])
        for seed in args.seeds:
            order = np.random.default_rng(seed).permutation(prof.traces.shape[0])
            x, y, p, r2 = prof.traces[order], prof.labels[order], prof.plaintexts[order], prof.r2[order]
            offset, factor = SCALERS[scaling](prof.traces)
            x = (x - offset) * factor
            if args.pois:
                z_fit = y[:n_fit]
                cols = top_samples(snr(x[:n_fit], z_fit ^ r2[:n_fit]), args.pois) + top_samples(snr(x[:n_fit], r2[:n_fit]), args.pois)
                x = np.ascontiguousarray(x[:, cols])
                print(f"sanity check on samples {cols}", flush=True)
            x_val, p_val = x[n_fit:], p[n_fit:]
            for lr in args.lrs:
                t0 = time.perf_counter()

                def watch(model, record, lr=lr, seed=seed, t0=t0):
                    if record["epoch"] % args.eval_every and record["epoch"] != args.epochs:
                        return
                    lp = log_softmax_predict(model, x_val)
                    ge = evaluate(lambda a, b, c: scores_from_log_probs(a, b, c), lp, p_val, prof.key,
                                  CHECKPOINTS, N_EXPERIMENTS, np.random.default_rng(0))["ge"]
                    found = n_ge(CHECKPOINTS, ge)
                    w.writerow([args.data, args.model, scaling, args.pois, seed, f"{lr:g}", record["epoch"],
                                f"{record['train_loss']:.4f}", f"{record['val_loss']:.4f}", "" if found is None else found,
                                f"{ge[-1]:.2f}", f"{time.perf_counter() - t0:.0f}", device.type])
                    f.flush()
                    print(f"{tag} seed {seed} lr {lr:g} epoch {record['epoch']}: train {record['train_loss']:.4f} "
                          f"val {record['val_loss']:.4f} N_GE {found} GE@5000 {ge[-1]:.1f}", flush=True)

                torch.manual_seed(seed)
                model = (AscadMLP(x.shape[1]) if args.pois else build_model(x.shape[1])).to(device)
                config = TrainConfig(args.epochs, default_config.batch_size, lr, default_config.optimizer)
                train(model, x[:n_fit], y[:n_fit], config, seed, x_val, y[n_fit:], on_epoch_end=watch)


if __name__ == "__main__":
    main()
