#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Pseudo-true coefficients of the misspecified logistic regression model when the
data are generated from the zero-inflated logistic regression model with the
shared design x = z = (1, U) and U ~ N(0, I).

The true event probability depends on U only through V = (b'U, g'U), where b
and g are the non-intercept coefficient vectors of the two components. For
Gaussian U, the score equations of the logistic regression model are solved by
a coefficient vector of the form (theta0, B'alpha) with B = [b; g], and
E[U h(V)] = B' Sigma^{-1} E[V h(V)] with Sigma = B B'. All expectations are
therefore two-dimensional Gaussian integrals, which are computed by tensor
Gauss-Hermite quadrature.

Outputs
- pseudo_true.csv: pseudo-true value of the varied coefficient on a grid of c
- threshold.csv: threshold c0 and the proportion of structural zeros at c0
- simulation_scenarios.csv: pseudo-true values of the first two coefficients
  and the threshold of the second coefficient for the simulation scenarios
- sign_flip.pdf / sign_flip.png: figure of the pseudo-true value
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numpy.polynomial.hermite_e import hermegauss
from scipy.optimize import brentq, root
from scipy import special

ROOT = Path(__file__).resolve().parents[1]

CONFIG = {
    "BETA": np.array([0.5, 1.0, 0.5, 0.5, 0.25]),
    "GAMMA_BASE": np.array([1.7, np.nan, -1.0, 0.5, 0.5]),  # nan: varied value c
    "INDEX_J": 1,
    "C_GRID": np.round(np.arange(-4.0, 1.0001, 0.25), 2),
    # simulation scenarios: intercept of the structural-zero component
    "SCENARIOS": {"Very low": 4.3, "Low": 3.0, "Moderate": 1.7, "High": 1.0},
    "GAMMA_SLOPES": np.array([-1.0, -1.0, 0.5, 0.5]),
    "N_NODES": 160,
    "RESULT_DIR": ROOT / "results_sign_flip",
}


class Gauss2D:
    """expectations of functions of V ~ N(0, Sigma) by tensor Gauss-Hermite quadrature"""

    def __init__(self, sigma, n_nodes):
        z, w = hermegauss(n_nodes)
        w = w / np.sqrt(2 * np.pi)
        z1, z2 = np.meshgrid(z, z, indexing="ij")
        self.w = (w[:, None] * w[None, :]).ravel()
        L = np.linalg.cholesky(sigma)
        self.v = np.column_stack([z1.ravel(), z2.ravel()]) @ L.T

    def mean(self, values):
        return self.w @ values


def components(beta, gamma):
    b, g = beta[1:], gamma[1:]
    B = np.vstack([b, g])
    return B, B @ B.T


def pseudo_true(beta, gamma, n_nodes):
    """pseudo-true value of the logistic regression model of y on x = (1, U)"""
    B, sigma = components(beta, gamma)
    q = Gauss2D(sigma, n_nodes)
    pi = special.expit(beta[0] + q.v[:, 0]) * special.expit(gamma[0] + q.v[:, 1])

    def score(par):
        r = pi - special.expit(par[0] + q.v @ par[1:])
        return np.concatenate([[q.mean(r)], q.mean(q.v * r[:, None])])

    sol = root(score, np.zeros(3), tol=1e-14)
    theta = np.concatenate([[sol.x[0]], B.T @ sol.x[1:]])
    return theta, float(np.max(np.abs(score(sol.x))))


def f_value(beta, gamma, j, n_nodes):
    """f = E[pi(x) U_j] for the j-th non-intercept covariate (j >= 1)"""
    B, sigma = components(beta, gamma)
    q = Gauss2D(sigma, n_nodes)
    pi = special.expit(beta[0] + q.v[:, 0]) * special.expit(gamma[0] + q.v[:, 1])
    ev_pi = q.mean(q.v * pi[:, None])
    return float((B.T @ np.linalg.solve(sigma, ev_pi))[j - 1])


def zero_rate(gamma):
    """population proportion of structural zeros, 1 - E[F(gamma'x)]"""
    z, w = hermegauss(200)
    s = np.linalg.norm(gamma[1:])
    return float(1 - special.expit(gamma[0] + s * z) @ w / np.sqrt(2 * np.pi))


def gamma_of(c, base, j):
    g = base.copy()
    g[j] = c
    return g


def main():
    out = CONFIG["RESULT_DIR"]
    out.mkdir(parents=True, exist_ok=True)
    beta, j, n = CONFIG["BETA"], CONFIG["INDEX_J"], CONFIG["N_NODES"]
    base = CONFIG["GAMMA_BASE"]

    # pseudo-true value of the j-th coefficient as a function of c
    rows = []
    for c in CONFIG["C_GRID"]:
        gamma = gamma_of(c, base, j)
        theta, err = pseudo_true(beta, gamma, n)
        rows.append(
            {
                "c": c,
                "t_star": theta[j],
                "f": f_value(beta, gamma, j, n),
                "zero_rate": zero_rate(gamma),
                "max_abs_score": err,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out / "pseudo_true.csv", index=False)

    c0 = brentq(lambda c: f_value(beta, gamma_of(c, base, j), j, n), -10.0, 0.0, xtol=1e-12)
    t0 = pseudo_true(beta, gamma_of(c0, base, j), n)[0][j]
    # agreement with a smaller number of quadrature nodes
    c0_half = brentq(lambda c: f_value(beta, gamma_of(c, base, j), j, n // 2), -10.0, 0.0, xtol=1e-12)
    pd.DataFrame(
        {
            "c0": [c0],
            "zero_rate_at_c0": [zero_rate(gamma_of(c0, base, j))],
            "t_star_at_c0": [t0],
            "c0_with_half_nodes": [c0_half],
        }
    ).to_csv(out / "threshold.csv", index=False)
    print(df.to_string(index=False))
    print(f"c0 = {c0:.6f}, zero rate at c0 = {zero_rate(gamma_of(c0, base, j)):.6f}, t* at c0 = {t0:.2e}")

    # simulation scenarios: pseudo-true values and the threshold of the second coefficient
    srows = []
    for name, g0 in CONFIG["SCENARIOS"].items():
        gamma = np.concatenate([[g0], CONFIG["GAMMA_SLOPES"]])
        theta, err = pseudo_true(beta, gamma, n)
        c0_2 = brentq(lambda c: f_value(beta, gamma_of(c, gamma, 2), 2, n), -10.0, 5.0, xtol=1e-12)
        srows.append(
            {
                "scenario": name,
                "gamma0": g0,
                "zero_rate": zero_rate(gamma),
                "theta_1": theta[1],
                "theta_2": theta[2],
                "threshold_2": c0_2,
                "gamma_2": gamma[2],
                "max_abs_score": err,
            }
        )
    sdf = pd.DataFrame(srows)
    sdf.to_csv(out / "simulation_scenarios.csv", index=False)
    print(sdf.to_string(index=False))

    plt.rcParams["font.size"] = 14
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(df["c"], df["t_star"], marker="o", color="black", label="pseudo-true value $t_c^*$")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.axvline(c0, color="gray", linestyle="--", linewidth=1.0, label="$c_0$")
    ax.set_xlabel("$c$")
    ax.set_ylabel("$t_c^*$")
    ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(out / f"sign_flip.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
