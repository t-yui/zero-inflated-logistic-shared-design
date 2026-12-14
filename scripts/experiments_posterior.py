#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Posterior sampling for the zero-inflated logistic regression model with the
shared design by a Polya-Gamma Gibbs sampler, in which each sweep is followed
by the exchange (beta, gamma) -> (gamma, beta) with probability 1/2. The
exchange leaves the posterior distribution invariant when the two components
share the design matrix and the prior distribution.
"""

import os

for _var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_var, "1")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from polyagamma import random_polyagamma
from scipy import special
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from zilr import generate_covariates, generate_response
from utils import effective_sample_size, save_figure

ROOT = Path(__file__).resolve().parents[1]

CONFIG = {
    "BETA": np.array([0.5, 1.0, 0.5, 0.5, 0.25]),
    "GAMMA": np.array([1.7, -1.0, -1.0, 0.5, 0.5]),
    "DESIGNS": {
        "continuous": {"design": "continuous", "n_continuous": None},
        "binary": {"design": "binary", "n_continuous": None},
        "mixed": {"design": "mixed", "n_continuous": 2},
    },
    "N": 2000,
    "PRIOR_VAR": 100.0,
    "BURN_IN": 3000,
    "N_ITER": 50000,
    "N_JOBS": 3,
    "RANDOM_STATE": 1,
    "RESULT_DIR": ROOT / "results_posterior",
}


def draw_logistic_coef(D, t, coef, prior_prec, rng):
    """one Polya-Gamma Gibbs update of the coefficient vector of a logistic regression of t on D"""
    omega = random_polyagamma(1.0, D @ coef, random_state=rng)
    prec = D.T @ (omega[:, None] * D) + prior_prec
    chol = np.linalg.cholesky(prec)
    mean = np.linalg.solve(prec, D.T @ (t - 0.5))
    return mean + np.linalg.solve(chol.T, rng.standard_normal(len(coef)))


def gibbs_with_exchange(X, y, rng):
    n, d = X.shape
    prior_prec = np.eye(d) / CONFIG["PRIOR_VAR"]
    beta, gamma = np.zeros(d), np.zeros(d)
    n_total = CONFIG["BURN_IN"] + CONFIG["N_ITER"]
    samples = np.empty((CONFIG["N_ITER"], 2 * d))
    for it in range(n_total):
        # latent indicator h (h = 1: not a structural zero)
        prob_h = np.where(y == 1, 1.0, special.expit(X @ gamma - np.logaddexp(0.0, X @ beta)))
        h = rng.binomial(1, prob_h)
        # structural-zero component
        gamma = draw_logistic_coef(X, h, gamma, prior_prec, rng)
        # ordinary logistic regression component on {i : h_i = 1}
        idx = h == 1
        beta = draw_logistic_coef(X[idx], y[idx], beta, prior_prec, rng)
        # exchange step
        if rng.random() < 0.5:
            beta, gamma = gamma, beta
        if it >= CONFIG["BURN_IN"]:
            samples[it - CONFIG["BURN_IN"]] = np.concatenate([beta, gamma])
    return samples


def run_design(name, spec, k):
    rng = np.random.default_rng([CONFIG["RANDOM_STATE"], k])
    d = len(CONFIG["BETA"])
    X = generate_covariates(CONFIG["N"], d, rng, spec["design"], spec["n_continuous"])
    y = generate_response(X, X, CONFIG["BETA"], CONFIG["GAMMA"], rng)
    samples = gibbs_with_exchange(X, y, rng)
    np.save(CONFIG["RESULT_DIR"] / f"samples_{name}.npy", samples)
    return name, samples


def summarize(name, samples):
    out = CONFIG["RESULT_DIR"]
    d = len(CONFIG["BETA"])
    labels = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=1).fit_predict(samples)
    # cluster 1 is the cluster whose mean of beta is closer to the true value
    means = [samples[labels == k].mean(axis=0) for k in range(2)]
    if np.linalg.norm(means[1][:d] - CONFIG["BETA"]) < np.linalg.norm(means[0][:d] - CONFIG["BETA"]):
        labels = 1 - labels
    rows = []
    names = [f"beta_{j}" for j in range(d)] + [f"gamma_{j}" for j in range(d)]
    for k in range(2):
        m = samples[labels == k].mean(axis=0)
        rows.append({"cluster": k + 1, "size": int((labels == k).sum()), **dict(zip(names, m))})
    pd.DataFrame(rows).to_csv(out / f"cluster_means_{name}.csv", index=False)

    # effective sample sizes of exchange-invariant functions
    ess = {}
    for j in range(d):
        lo = np.minimum(samples[:, j], samples[:, d + j])
        hi = np.maximum(samples[:, j], samples[:, d + j])
        ess[f"min_{j}"] = effective_sample_size(lo)
        ess[f"max_{j}"] = effective_sample_size(hi)
    pd.DataFrame([ess]).to_csv(out / f"ess_{name}.csv", index=False)

    # PCA plot coloured by cluster
    plt.rcParams["font.size"] = 16
    z = PCA(n_components=2).fit_transform(samples)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(z[:, 0], z[:, 1], c=labels, cmap="viridis", alpha=0.3, s=4, rasterized=True)
    ax.set_xlabel("PC1", fontsize=24)
    ax.set_ylabel("PC2", fontsize=24)
    fig.tight_layout()
    save_figure(fig, out / f"posterior_pca_{name}")
    plt.close(fig)

    # marginal histograms
    fig, axes = plt.subplots(d, 2, figsize=(9, 2.2 * d))
    for j in range(d):
        for c, sym in enumerate(["beta", "gamma"]):
            axes[j, c].hist(samples[:, c * d + j], bins=60, color="gray")
            axes[j, c].set_title(f"$\\{sym}_{j}$", fontsize=14)
            axes[j, c].tick_params(labelsize=10)
    fig.tight_layout()
    save_figure(fig, out / f"posterior_hist_{name}")
    plt.close(fig)


def main():
    CONFIG["RESULT_DIR"].mkdir(parents=True, exist_ok=True)
    results = Parallel(n_jobs=CONFIG["N_JOBS"])(
        delayed(run_design)(name, spec, k) for k, (name, spec) in enumerate(CONFIG["DESIGNS"].items())
    )
    for name, samples in results:
        summarize(name, samples)
        print(name, pd.read_csv(CONFIG["RESULT_DIR"] / f"cluster_means_{name}.csv").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
