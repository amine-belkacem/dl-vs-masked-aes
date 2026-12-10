"""Milestone 3: train any network of the benchmark on any ASCADv1 fixed-key file, several seeds.

Same protocol as milestone 2 (j2_train.py): profiling shuffled with the seed,
45,000 to train, 5,000 only watched, last epoch kept, statistics of the
profiling set only, same 100 attack orderings for everyone. What changes is
that the file (desync 0, 50, 100), the network and its input scaling and
learning rate are arguments, so the settings chosen on validation traces
(j3_mlp_select.py) can be run without editing code.

    python scripts/j3_train.py --data desync50  --model cnn_d50  --seeds 0 1 2 3 4 5 6 7 8 9
    python scripts/j3_train.py --data desync0   --model mlp --scaling standard --lr 1e-4 --epochs 50 --seeds 0 1 2

One file per (data, model, scaling, lr, epochs) so that several processes can
run side by side: results/j3_runs/<tag>.csv, GE curves in build/j3/<tag>_seed<k>_ge.npy.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np

# needed for deterministic cuBLAS on GPU; must be set before CUDA starts
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch  # noqa: E402

from dlmask.ascad import DATA_DIR, load
from dlmask.likelihood import scores_from_log_probs
from dlmask.metrics import evaluate, n_ge
from dlmask.nn import (
    ASCAD_MLP_CONFIG,
    SCALERS,
    ZAID_CONFIG,
    ZAID_DESYNC50_CONFIG,
    ZAID_DESYNC100_CONFIG,
    AscadMLP,
    TrainConfig,
    ZaidCNN,
    log_softmax_predict,
    n_trainable,
    train,
    zaid_desync50,
    zaid_desync100,
)

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "j3"
RUNS_DIR = ROOT / "results" / "j3_runs"
N_TRAIN = 45_000
N_EXPERIMENTS = 100
EVAL_SEED = 2026
CHECKPOINTS = list(range(1, 1001)) + list(range(1100, 10_001, 100))

DATA = {"desync0": "ASCAD.h5", "desync50": "ASCAD_desync50.h5", "desync100": "ASCAD_desync100.h5"}
# network builder, default training config, default input scaling
MODELS = {
    "cnn": (ZaidCNN, ZAID_CONFIG, "minmax01"),
    "cnn_d50": (zaid_desync50, ZAID_DESYNC50_CONFIG, "minmax01"),
    "cnn_d100": (zaid_desync100, ZAID_DESYNC100_CONFIG, "minmax01"),
    "mlp": (AscadMLP, ASCAD_MLP_CONFIG, "minmax01"),
}
FIELDS = ["data", "model", "scaling", "lr", "seed", "params", "epochs", "train_seconds", "final_train_loss",
          "final_val_loss", "final_val_acc", "n_ge", "n_ge0", "ge_at_100", "ge_at_300", "ge_at_1000",
          "torch", "device", "threads"]


def run(args, seed: int, prof, att, config: TrainConfig, tag: str) -> dict:
    build_model = MODELS[args.model][0]
    order = np.random.default_rng(seed).permutation(prof.traces.shape[0])
    x, y = prof.traces[order], prof.labels[order]
    offset, factor = SCALERS[args.scaling](prof.traces)
    x = (x - offset) * factor
    x_att = (att.traces - offset) * factor

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(prof.traces.shape[1]).to(device)
    t0 = time.perf_counter()
    history = train(model, x[:N_TRAIN], y[:N_TRAIN], config, seed, x[N_TRAIN:], y[N_TRAIN:])
    seconds = time.perf_counter() - t0

    log_probs = log_softmax_predict(model, x_att)
    out = evaluate(lambda lp, p, c: scores_from_log_probs(lp, p, c), log_probs, att.plaintexts, att.key,
                   CHECKPOINTS, N_EXPERIMENTS, np.random.default_rng(EVAL_SEED))
    ge = out["ge"]
    BUILD.mkdir(parents=True, exist_ok=True)
    np.save(BUILD / f"{tag}_seed{seed}_ge.npy", ge)
    at = {n: float(ge[CHECKPOINTS.index(n)]) for n in (100, 300, 1000)}
    last = history[-1]
    return {
        "data": args.data, "model": args.model, "scaling": args.scaling, "lr": f"{config.lr:g}", "seed": seed,
        "params": n_trainable(model), "epochs": config.epochs, "train_seconds": f"{seconds:.0f}",
        "final_train_loss": f"{last['train_loss']:.4f}", "final_val_loss": f"{last['val_loss']:.4f}",
        "final_val_acc": f"{last['val_acc']:.4f}",
        "n_ge": n_ge(CHECKPOINTS, ge) or "", "n_ge0": n_ge(CHECKPOINTS, ge, threshold=0.0) or "",
        "ge_at_100": f"{at[100]:.2f}", "ge_at_300": f"{at[300]:.2f}", "ge_at_1000": f"{at[1000]:.2f}",
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "threads": torch.get_num_threads(),
    }


def save_row(row: dict, path: Path) -> None:
    rows = []
    if path.exists():
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["seed"] != str(row["seed"])]
    rows.append({k: str(v) for k, v in row.items()})
    rows.sort(key=lambda r: int(r["seed"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", choices=sorted(DATA), required=True)
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--scaling", choices=sorted(SCALERS))
    parser.add_argument("--lr", type=float, help="override the learning rate (peak lr for one-cycle)")
    parser.add_argument("--epochs", type=int, help="override the number of epochs")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()

    _, default_config, default_scaling = MODELS[args.model]
    args.scaling = args.scaling or default_scaling
    config = TrainConfig(
        epochs=args.epochs or default_config.epochs,
        batch_size=default_config.batch_size,
        lr=args.lr or default_config.lr,
        optimizer=default_config.optimizer,
    )
    tag = f"{args.data}_{args.model}_{args.scaling}_lr{config.lr:g}_ep{config.epochs}"
    # warn_only: a few CUDA kernels have no deterministic version; runs stay seeded, but
    # GPU results are not bit-identical to CPU ones (the device is written in every row)
    torch.use_deterministic_algorithms(True, warn_only=True)

    path = DATA_DIR / DATA[args.data]
    prof, att = load(path, "Profiling_traces"), load(path, "Attack_traces")
    for seed in args.seeds:
        row = run(args, seed, prof, att, config, tag)
        save_row(row, RUNS_DIR / f"{tag}.csv")
        print(f"{tag} seed {seed}: {row['train_seconds']} s, N_GE = {row['n_ge'] or 'not reached'}, "
              f"N_GE0 = {row['n_ge0'] or 'not reached'}", flush=True)


if __name__ == "__main__":
    main()
