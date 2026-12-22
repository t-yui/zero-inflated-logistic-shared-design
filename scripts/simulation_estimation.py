#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Simulation study of maximum likelihood estimation in the zero-inflated
logistic regression model with the shared design.
"""

import os

for _var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_var, "1")

from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import special
from experiments_sign_flip import pseudo_true, zero_rate
from zilr import (
    boundary_diagnostic,
    fit_zilr,
    generate_covariates,
    generate_response,
    label_invariant_error,
    lr_rule,
    lr_weighted_fit,
)

ROOT = Path(__file__).resolve().parents[1]

BETA = np.array([0.5, 1.0, 0.5, 0.5, 0.25])
GAMMA_SLOPES = np.array([-1.0, -1.0, 0.5, 0.5])

CONFIG = {
    "SCENARIOS": {
        "very_low": 4.3,
        "low": 3.0,
        "moderate": 1.7,
        "high": 1.0,
    },
    "N": 1000,
    "N_REPEATS": 10000,
    "N_STARTS": 5,
    "INIT_SD": 0.1,
    "MAX_ITER": 1000,
    "DIVERGENCE_BOUND": 20.0,
    "N_NODES": 160,
    "N_JOBS": 8,
    "RANDOM_STATE": 1,
    "RESULT_DIR": ROOT / "results_simulation",
}


def true_params(scenario):
    gamma = np.concatenate([[CONFIG["SCENARIOS"][scenario]], GAMMA_SLOPES])
    return BETA.copy(), gamma


def population_quantities(scenario):
    """structural-zero proportion and pseudo-true value of the logistic regression model,
    computed by Gauss-Hermite quadrature as in experiments_sign_flip.py"""
    beta, gamma = true_params(scenario)
    theta = pseudo_true(beta, gamma, CONFIG["N_NODES"])[0]
    correct = np.linalg.norm(beta - theta) <= np.linalg.norm(gamma - theta)
    out = {"scenario": scenario, "zero_rate": zero_rate(gamma), "lr_rule_population_correct": correct}
    for k in range(len(beta)):
        out[f"theta_lr_{k}"] = theta[k]
    return out


def one_replicate(scenario, s_idx, rep):
    beta, gamma = true_params(scenario)
    d = len(beta)
    rng = np.random.default_rng([CONFIG["RANDOM_STATE"], s_idx, rep])
    X = generate_covariates(CONFIG["N"], d, rng, "continuous")
    y = generate_response(X, X, beta, gamma, rng)

    lr = lr_weighted_fit(X, y, max_iter=CONFIG["MAX_ITER"])
    zi = fit_zilr(
        X,
        X,
        y,
        rng,
        n_starts=CONFIG["N_STARTS"],
        init_sd=CONFIG["INIT_SD"],
        max_iter=CONFIG["MAX_ITER"],
    )
    b_lab, g_lab = lr_rule(zi["beta"], zi["gamma"], lr["coef"])
    theta_lab = np.concatenate([b_lab, g_lab])
    correct_order = np.linalg.norm(theta_lab - np.concatenate([beta, gamma])) <= np.linalg.norm(
        theta_lab - np.concatenate([gamma, beta])
    )

    row = {
        "scenario": scenario,
        "rep": rep,
        "n_events": int(y.sum()),
        "lr_converged": lr["success"],
        "zilr_converged": zi["success"],
        "zilr_grad_max": zi["grad_max"],
        "zilr_coef_max": zi["coef_max"],
        "divergent": zi["coef_max"] > CONFIG["DIVERGENCE_BOUND"],
        "loglik_zilr": zi["loglik"],
        "loglik_lr": lr["loglik"],
        "label_invariant_error": label_invariant_error(zi["beta"], zi["gamma"], beta, gamma),
        "lr_rule_correct": bool(correct_order),
    }
    diag = (
        boundary_diagnostic(zi["beta"], zi["gamma"], X, y)
        if row["divergent"]
        else {"ones_nonnegative": np.nan, "negative_all_zero": np.nan, "n_cut_zeros": np.nan, "face_loglik": np.nan}
    )
    row.update(diag)
    for k in range(d):
        row[f"lr_beta_{k}"] = lr["coef"][k]
        row[f"zilr_beta_{k}"] = b_lab[k]
        row[f"zilr_gamma_{k}"] = g_lab[k]
    return row


def main():
    out = CONFIG["RESULT_DIR"]
    out.mkdir(parents=True, exist_ok=True)

    pop = pd.DataFrame([population_quantities(s) for s in CONFIG["SCENARIOS"]])
    pop.to_csv(out / "population.csv", index=False)
    print(pop.to_string(index=False))
    if os.environ.get("POPULATION_ONLY") == "1":
        return

    for s_idx, scenario in enumerate(CONFIG["SCENARIOS"]):
        rows = Parallel(n_jobs=CONFIG["N_JOBS"])(
            delayed(one_replicate)(scenario, s_idx, rep) for rep in range(CONFIG["N_REPEATS"])
        )
        df = pd.DataFrame(rows)
        df.to_csv(out / f"replicates_{scenario}.csv", index=False)
        ok = df["zilr_converged"] & ~df["divergent"]
        print(
            f"{scenario}: converged {df['zilr_converged'].mean():.3f}, "
            f"divergent {df['divergent'].mean():.3f}, "
            f"LR rule correct (among converged, non-divergent) {df.loc[ok, 'lr_rule_correct'].mean():.3f}, "
            f"median label-invariant error {df.loc[ok, 'label_invariant_error'].median():.3f}"
        )


if __name__ == "__main__":
    main()
