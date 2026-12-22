#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Application of the zero-inflated logistic regression model to self-reported
diabetes in NHANES 2017-2018.

y = 1 if the participant reported a previous diagnosis of diabetes. In the
zero-inflated model, F(beta' x) is the probability of diabetes and F(gamma' z)
is the probability that diabetes, if present, has been diagnosed.
"""

import os

for _var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_var, "1")

import json
from pathlib import Path
import numpy as np
import pandas as pd
from zilr import fit_zilr, lr_rule, lr_weighted_fit, zilr_hessian, zilr_loglik, zilr_score
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]

CONFIG = {
    "DATA_DIR": ROOT / "data" / "nhanes",
    "MIN_AGE": 20,
    "N_STARTS": 20,
    "INIT_SD": 0.1,
    "N_LOCAL_STARTS": 200,
    "INIT_SD_LOCAL": 1.5,
    "AGE_GROUPS": [20, 40, 60, 81],
    "MAX_ITER": 3000,
    "RANDOM_STATE": 1,
    "RESULT_DIR": ROOT / "results_application",
}

COVARIATES_SHARED = ["insured", "usualcare", "age", "bmi", "female"]
COVARIATES_DIABETES = ["age", "bmi", "female"]
COVARIATES_DIAGNOSIS = ["insured", "usualcare", "age", "female"]


def read_xpt(stem):
    return pd.read_sas(CONFIG["DATA_DIR"] / f"{stem}_J.XPT", format="xport")


def load_data():
    dat = read_xpt("DEMO")[["SEQN", "RIDAGEYR", "RIAGENDR", "WTMEC2YR"]]
    for stem, cols in [
        ("DIQ", ["DIQ010"]),
        ("GHB", ["LBXGH"]),
        ("BMX", ["BMXBMI"]),
        ("HIQ", ["HIQ011"]),
        ("HUQ", ["HUQ030"]),
    ]:
        dat = dat.merge(read_xpt(stem)[["SEQN"] + cols], on="SEQN", how="left")
    # pandas reads the value 0 in SAS XPORT files as a number of order 1e-79
    dat["WTMEC2YR"] = dat["WTMEC2YR"].where(dat["WTMEC2YR"] > 1e-10, 0.0)
    dat["y"] = dat["DIQ010"].map({1: 1, 2: 0})
    dat["insured"] = dat["HIQ011"].map({1: 1, 2: 0})
    # HUQ030: 1 = yes, 2 = there is no place, 3 = there is more than one place
    dat["usualcare"] = dat["HUQ030"].map({1: 1, 3: 1, 2: 0})
    dat["female"] = dat["RIAGENDR"].map({2: 1, 1: 0})
    dat["age"] = dat["RIDAGEYR"]
    dat["bmi"] = dat["BMXBMI"]
    dat["a1c_high"] = np.where(dat["LBXGH"].isna(), np.nan, (dat["LBXGH"] >= 6.5).astype(float))
    return dat


def sample_flow(dat):
    steps = []
    cur = dat
    steps.append(("Interviewed participants", len(cur)))
    cur = cur[cur["age"] >= CONFIG["MIN_AGE"]]
    steps.append((f"Aged {CONFIG['MIN_AGE']} years or older", len(cur)))
    cur = cur[cur["WTMEC2YR"] > 0]
    steps.append(("Examined at the mobile examination center", len(cur)))
    cur = cur[cur["y"].notna()]
    steps.append(("Self-reported diabetes status observed", len(cur)))
    cur = cur.dropna(subset=COVARIATES_SHARED)
    steps.append(("All covariates observed", len(cur)))
    return cur.copy(), pd.DataFrame(steps, columns=["step", "n"])


def design(df, covariates):
    return np.column_stack([np.ones(len(df))] + [df[c].to_numpy(float) for c in covariates])


def refit_from(theta, X, Z, y):
    res = minimize(
        lambda t: -zilr_loglik(t, X, Z, y),
        theta,
        jac=lambda t: -zilr_score(t, X, Z, y),
        method="L-BFGS-B",
        options={"maxiter": CONFIG["MAX_ITER"]},
    )
    return res.x, -res.fun


def main():
    out = CONFIG["RESULT_DIR"]
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(CONFIG["RANDOM_STATE"])

    dat = load_data()
    df, flow = sample_flow(dat)
    flow.to_csv(out / "sample_flow.csv", index=False)
    print(flow.to_string(index=False))

    age_group = pd.cut(df["age"], CONFIG["AGE_GROUPS"], right=False)
    for c in ["age", "bmi"]:
        df[c] = (df[c] - df[c].mean()) / df[c].std()
    y = df["y"].to_numpy(float)

    a1c = df[df["a1c_high"] == 1]
    summary = {
        "n": len(df),
        "n_events": int(y.sum()),
        "n_a1c_observed": int(df["a1c_high"].notna().sum()),
        "n_a1c_high": len(a1c),
        "prop_y0_given_a1c_high": float((a1c["y"] == 0).mean()),
    }
    print(summary)

    X_s = design(df, COVARIATES_SHARED)
    X_d = design(df, COVARIATES_DIABETES)
    Z_d = design(df, COVARIATES_DIAGNOSIS)

    lr = lr_weighted_fit(X_s, y)
    shared = fit_zilr(X_s, X_s, y, rng, CONFIG["N_STARTS"], CONFIG["INIT_SD"], CONFIG["MAX_ITER"])
    context = fit_zilr(X_d, Z_d, y, rng, CONFIG["N_STARTS"], CONFIG["INIT_SD"], CONFIG["MAX_ITER"])

    comp = []
    for name, ll, k, gmax in [
        ("Logistic regression", lr["loglik"], X_s.shape[1], lr["grad_max"]),
        ("Zero-inflated, shared design", shared["loglik"], 2 * X_s.shape[1], shared["grad_max"]),
        ("Zero-inflated, partially shared", context["loglik"], X_d.shape[1] + Z_d.shape[1], context["grad_max"]),
    ]:
        comp.append({"model": name, "n_params": k, "loglik": ll, "AIC": -2 * ll + 2 * k, "grad_max": gmax})
    comp = pd.DataFrame(comp)
    comp.to_csv(out / "model_comparison.csv", index=False)
    print(comp.to_string(index=False))

    # shared design: the fitted solution and the solution computed from its exchange
    d = X_s.shape[1]
    theta_a = np.concatenate([shared["beta"], shared["gamma"]])
    theta_b, ll_b = refit_from(np.concatenate([shared["gamma"], shared["beta"]]), X_s, X_s, y)
    terms = ["intercept"] + COVARIATES_SHARED
    tab = pd.DataFrame(
        {
            "term": terms,
            "beta_A": theta_a[:d],
            "gamma_A": theta_a[d:],
            "beta_B": theta_b[:d],
            "gamma_B": theta_b[d:],
            "beta_LR": lr["coef"],
        }
    )
    tab.to_csv(out / "shared_solutions.csv", index=False)
    b_lab, _ = lr_rule(shared["beta"], shared["gamma"], lr["coef"])
    shared_info = {
        "loglik_A": shared["loglik"],
        "loglik_B": ll_b,
        "max_abs_beta_A_minus_gamma_B": float(np.max(np.abs(theta_a[:d] - theta_b[d:]))),
        "max_abs_gamma_A_minus_beta_B": float(np.max(np.abs(theta_a[d:] - theta_b[:d]))),
        "sqdist_beta_A_to_LR": float(np.sum((theta_a[:d] - lr["coef"]) ** 2)),
        "sqdist_beta_B_to_LR": float(np.sum((theta_b[:d] - lr["coef"]) ** 2)),
        "lr_rule_selects": "A" if np.allclose(b_lab, shared["beta"]) else "B",
    }
    print(shared_info)

    # model with partially shared covariates: estimates and standard errors
    theta_c = np.concatenate([context["beta"], context["gamma"]])
    cov = np.linalg.inv(-zilr_hessian(theta_c, X_d, Z_d, y))
    se = np.sqrt(np.diag(cov))
    est = pd.DataFrame(
        {
            "component": ["Diabetes"] * X_d.shape[1] + ["Diagnosis"] * Z_d.shape[1],
            "term": ["intercept"] + COVARIATES_DIABETES + ["intercept"] + COVARIATES_DIAGNOSIS,
            "estimate": theta_c,
            "se": se,
        }
    )
    est.to_csv(out / "context_estimates.csv", index=False)
    print(est.round(3).to_string(index=False))

    # local maxima of the model with partially shared covariates
    sols = []
    for _ in range(CONFIG["N_LOCAL_STARTS"]):
        r = fit_zilr(X_d, Z_d, y, rng, 1, CONFIG["INIT_SD_LOCAL"], CONFIG["MAX_ITER"])
        if r["success"] and r["coef_max"] < 20:
            sols.append(np.concatenate([[r["loglik"]], r["beta"], r["gamma"]]))
    sols = np.array(sorted(sols, key=lambda v: -v[0]))
    distinct = [sols[0]]
    for v in sols[1:]:
        if all(np.max(np.abs(v[1:] - w[1:])) > 1e-2 for w in distinct):
            distinct.append(v)
    cols = ["loglik"] + [f"beta_{t}" for t in ["intercept"] + COVARIATES_DIABETES] + [
        f"gamma_{t}" for t in ["intercept"] + COVARIATES_DIAGNOSIS
    ]
    pd.DataFrame(distinct, columns=cols).to_csv(out / "local_maxima.csv", index=False)
    print(pd.DataFrame(distinct, columns=cols).round(3).to_string(index=False))

    # decomposition by age group compared with the HbA1c-based benchmark
    rows = []
    d_bench = np.where(df["a1c_high"].isna(), np.nan, np.maximum(y, df["a1c_high"].fillna(0)))
    for g in age_group.cat.categories:
        idx = (age_group == g).to_numpy()
        obs = idx & ~np.isnan(d_bench)
        row = {
            "age_group": f"{int(g.left)}--{int(g.right) - 1}",
            "n": int(idx.sum()),
            "self_report": y[idx].mean(),
            "benchmark_prevalence": d_bench[obs].mean(),
            "benchmark_diagnosis": y[obs & (d_bench == 1)].mean(),
        }
        for k, v in enumerate(distinct[:2]):
            p = expit(X_d[idx] @ v[1 : 1 + X_d.shape[1]])
            q = expit(Z_d[idx] @ v[1 + X_d.shape[1] :])
            row[f"solution{k + 1}_prevalence"] = p.mean()
            row[f"solution{k + 1}_diagnosis"] = np.sum(p * q) / np.sum(p)
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "age_comparison.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    with open(out / "summary.json", "w") as fh:
        json.dump({"summary": summary, "shared": shared_info}, fh, indent=2)


if __name__ == "__main__":
    main()
