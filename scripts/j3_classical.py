"""Milestone 3: the classical attacks of milestone 1 on every ASCADv1 file.

Same protocol as j1_ascad_classical.py, whose functions are reused: POIs from
the SNR of the shares on profiling traces (masks known there), number of POIs
chosen on 5,000 validation traces of the profiling set, then one final run on
the attack set. Nothing realigns the traces: the point is to see how much a
random shift costs an attack that relies on fixed sample positions.

Writes results/j3_classical.csv (fixed key) or results/j3_classical_var.csv
(variable key), and the GE curves in build/j3/<data>_<attack>_ge.npy,
on the same checkpoint grid as j3_train.py.

    python scripts/j3_classical.py               # the three fixed-key files
    python scripts/j3_classical.py --variable    # the three variable-key files (~10 GB of RAM)
"""

from __future__ import annotations

import argparse
import csv

import numpy as np

# scripts/ is on sys.path when this file is run, so the milestone code is importable
from j1_ascad_classical import CPA_K, N_VALIDATION, TEMPLATE_K, fit_templates, make_cpa2
from j3_train import BUILD, CHECKPOINTS, EVAL_SEED, N_EXPERIMENTS, ROOT

from dlmask.ascad import DATASETS, load
from dlmask.likelihood import scores_from_log_probs
from dlmask.metrics import evaluate, log_checkpoints, n_ge
from dlmask.snr import snr, top_samples


def rank_key(row):
    """Lowest validation N_GE first (not reached = worst), then lowest final GE, then fewest POIs."""
    k, found, ge_end = row
    return (found is None, found or 0, ge_end, k)


def template_scores(lp, p, cps):
    return scores_from_log_probs(lp, p, cps)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variable", action="store_true", help="run on the variable-key files")
    args = parser.parse_args()
    files = {name: path for name, path in DATASETS.items() if name.startswith("var_") == args.variable}
    out = ROOT / "results" / ("j3_classical_var.csv" if args.variable else "j3_classical.csv")

    BUILD.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(exist_ok=True)  # the Kaggle bundle ships no results/ folder
    val_cps = log_checkpoints(1, N_VALIDATION, per_decade=12)
    rows = []
    for data, path in files.items():
        prof, att = load(path, "Profiling_traces"), load(path, "Attack_traces")
        masks = prof.r2
        n_fit = prof.traces.shape[0] - N_VALIDATION
        fit_t, fit_z, fit_m = prof.traces[:n_fit], prof.z[:n_fit], masks[:n_fit]
        val_t, val_p = prof.traces[n_fit:], prof.plaintexts[n_fit:]
        snr_v, snr_m = snr(fit_t, fit_z ^ fit_m), snr(fit_t, fit_m)

        cpa_rows, tpl_rows = [], []
        for k in CPA_K:
            ge = evaluate(make_cpa2(top_samples(snr_v, k), top_samples(snr_m, k)), val_t, val_p, prof.key,
                          val_cps, N_EXPERIMENTS, np.random.default_rng(0))["ge"]
            cpa_rows.append((k, n_ge(val_cps, ge), float(ge[-1])))
        for k in TEMPLATE_K:
            lp = fit_templates(fit_t, fit_z, fit_m, k, snr_v, snr_m).log_probs_z(val_t)
            ge = evaluate(template_scores, lp, val_p, prof.key, val_cps, N_EXPERIMENTS,
                          np.random.default_rng(0))["ge"]
            tpl_rows.append((k, n_ge(val_cps, ge), float(ge[-1])))
        k_cpa, k_tpl = min(cpa_rows, key=rank_key)[0], min(tpl_rows, key=rank_key)[0]

        # rebuilt on all 50,000 profiling traces, then the attack set, once
        snr_v, snr_m = snr(prof.traces, prof.z ^ masks), snr(prof.traces, masks)
        cpa = evaluate(make_cpa2(top_samples(snr_v, k_cpa), top_samples(snr_m, k_cpa)), att.traces, att.plaintexts,
                       att.key, CHECKPOINTS, N_EXPERIMENTS, np.random.default_rng(EVAL_SEED))["ge"]
        lp = fit_templates(prof.traces, prof.z, masks, k_tpl, snr_v, snr_m).log_probs_z(att.traces)
        tpl = evaluate(template_scores, lp, att.plaintexts, att.key, CHECKPOINTS, N_EXPERIMENTS,
                       np.random.default_rng(EVAL_SEED))["ge"]
        for attack, k, ge in (("cpa2", k_cpa, cpa), ("templates", k_tpl, tpl)):
            np.save(BUILD / f"{data}_{attack}_ge.npy", ge)
            found, found0 = n_ge(CHECKPOINTS, ge), n_ge(CHECKPOINTS, ge, threshold=0.0)
            rows.append([data, attack, k, f"{snr_v.max():.3f}", f"{snr_m.max():.3f}", found or "", found0 or "",
                         f"{ge[CHECKPOINTS.index(1000)]:.2f}", f"{ge[-1]:.2f}"])
            print(f"{data:9s} {attack:9s} k={k:2d} N_GE={found} N_GE0={found0} GE@10000={ge[-1]:.2f}", flush=True)

    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["data", "attack", "k_pois_per_share", "max_snr_masked_value", "max_snr_mask",
                    "n_ge", "n_ge0", "ge_at_1000", "ge_at_10000"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
