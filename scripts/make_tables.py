#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Create the LaTeX tables and the values reported in the paper."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

CONFIG = {
    "SIGN_DIR": ROOT / "results_sign_flip",
    "SIMULATION_DIR": ROOT / "results_simulation",
    "POSTERIOR_DIR": ROOT / "results_posterior",
    "APPLICATION_DIR": ROOT / "results_application",
    "OUTPUT_DIR": ROOT / "results_for_paper",
    "FACE_TOL": 1e-3,
}

SCENARIOS = {
    "very_low": "Very low",
    "low": "Low",
    "moderate": "Moderate",
    "high": "High",
}
DESIGNS = {"continuous": "Scenario 1", "binary": "Scenario 2", "mixed": "Scenario 3"}
D = 5


def fmt(x, digits=3):
    return "--" if pd.isna(x) else f"{x:.{digits}f}"


def write(name, text):
    path = CONFIG["OUTPUT_DIR"] / name
    path.write_text(text)
    print(f"--- {path.name}\n{text}")


def table_bias(rows_by_scenario, prefix_list, labels, symbol, true_of):
    lines = []
    for s, df in rows_by_scenario.items():
        truth = true_of(s)
        for m, (prefix, label) in enumerate(zip(prefix_list, labels)):
            est = df[[f"{prefix}_{k}" for k in range(D)]].to_numpy()
            bias, sd = est.mean(axis=0) - truth, est.std(axis=0)
            head = f"\\multirow{{{len(prefix_list)}}}{{*}}{{{SCENARIOS[s]}}}" if m == 0 else ""
            cells = " & ".join(f"{fmt(b)} ({fmt(v)})" for b, v in zip(bias, sd))
            lines.append(f"{head} & {label} & {cells} \\\\")
        lines.append("\\midrule")
    lines = lines[:-1]
    cols = " & ".join(f"${symbol}_{k}$" for k in range(D))
    return (
        "\\begin{tabular}{llrrrrr}\n\\toprule\n"
        "\\multirow{2}{*}{Scenario} & \\multirow{2}{*}{Method} & \\multicolumn{5}{c}{Bias (SD)} \\\\\n"
        f"\\cmidrule{{3-7}}\n& & {cols} \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    )


def simulation_tables():
    sim = CONFIG["SIMULATION_DIR"]
    pop = pd.read_csv(sim / "population.csv").set_index("scenario")
    beta_true = np.array([0.5, 1.0, 0.5, 0.5, 0.25])
    gamma_slopes = np.array([-1.0, -1.0, 0.5, 0.5])
    intercepts = {"very_low": 4.3, "low": 3.0, "moderate": 1.7, "high": 1.0}

    reps, ok_reps, comp_rows = {}, {}, []
    for s in SCENARIOS:
        df = pd.read_csv(sim / f"replicates_{s}.csv")
        ok = df["zilr_converged"] & ~df["divergent"]
        reps[s], ok_reps[s] = df, df[ok]
        div = df[df["divergent"]]
        face = (
            div["ones_nonnegative"].astype(bool)
            & div["negative_all_zero"].astype(bool)
            & ((div["loglik_zilr"] - div["face_loglik"]).abs() < CONFIG["FACE_TOL"])
        )
        comp_rows.append(
            {
                "scenario": SCENARIOS[s],
                "zero_rate": 100 * pop.loc[s, "zero_rate"],
                "converged": 100 * df["zilr_converged"].mean(),
                "divergent": 100 * df["divergent"].mean(),
                "divergent_face": 100 * face.mean() if len(div) else np.nan,
                "lr_rule_correct": 100 * df.loc[ok, "lr_rule_correct"].mean(),
                "population_correct": ("Yes" if pop.loc[s, "lr_rule_population_correct"] else "No"),
                "error_median": df.loc[ok, "label_invariant_error"].median(),
                "n_ok": int(ok.sum()),
            }
        )
    comp = pd.DataFrame(comp_rows)
    comp.to_csv(CONFIG["OUTPUT_DIR"] / "simulation_computation.csv", index=False)
    lines = [
        f"{r.scenario} & {fmt(r.zero_rate, 1)} & {fmt(r.converged, 1)} & {fmt(r.divergent, 1)} & "
        f"{fmt(r.divergent_face, 1)} & {fmt(r.lr_rule_correct, 1)} & "
        f"{fmt(r.error_median)} \\\\"
        for r in comp.itertuples()
    ]
    write(
        "tab_simulation_computation.tex",
        "\\begin{tabular}{lrrrrrr}\n\\toprule\n"
        "Scenario & Zeros (\\%) & Criterion met (\\%) & Divergent (\\%) & Boundary (\\%) & Correct order (\\%) & "
        "Error \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n",
    )
    write(
        "tab_simulation_beta.tex",
        table_bias(
            ok_reps,
            ["zilr_beta", "lr_beta"],
            ["ZILR", "LR"],
            "\\beta",
            lambda s: beta_true,
        ),
    )
    write(
        "tab_simulation_gamma.tex",
        table_bias(
            ok_reps,
            ["zilr_gamma"],
            ["ZILR"],
            "\\gamma",
            lambda s: np.concatenate([[intercepts[s]], gamma_slopes]),
        ),
    )


def posterior_tables():
    post = CONFIG["POSTERIOR_DIR"]
    names = [f"beta_{j}" for j in range(D)] + [f"gamma_{j}" for j in range(D)]
    syms = [f"$\\beta_{j}$" for j in range(D)] + [f"$\\gamma_{j}$" for j in range(D)]
    truth = [0.5, 1.0, 0.5, 0.5, 0.25, 1.7, -1.0, -1.0, 0.5, 0.5]
    cm = {k: pd.read_csv(post / f"cluster_means_{k}.csv") for k in DESIGNS}
    lines = []
    for i, (nm, sy) in enumerate(zip(names, syms)):
        cells = " & ".join(f"{fmt(cm[k].loc[c, nm])}" for k in DESIGNS for c in range(2))
        lines.append(f"{sy} & {truth[i]} & {cells} \\\\")
    sizes = " & ".join(f"{int(cm[k].loc[c, 'size']):,}" for k in DESIGNS for c in range(2))
    write(
        "tab_posterior_means.tex",
        "\\begin{tabular}{cccccccc}\n\\toprule\n"
        "\\multirow{2}{*}{Parameter} & \\multirow{2}{*}{True} & \\multicolumn{2}{c}{Scenario 1} & "
        "\\multicolumn{2}{c}{Scenario 2} & \\multicolumn{2}{c}{Scenario 3} \\\\\n"
        "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6} \\cmidrule(lr){7-8}\n"
        "& & Cluster 1 & Cluster 2 & Cluster 1 & Cluster 2 & Cluster 1 & Cluster 2 \\\\\n\\midrule\n"
        + "\n".join(lines)
        + f"\n\\midrule\n\\multicolumn{{2}}{{c}}{{Cluster size}} & {sizes} \\\\\n\\bottomrule\n\\end{{tabular}}\n",
    )
    ess = {k: pd.read_csv(post / f"ess_{k}.csv").iloc[0] for k in DESIGNS}
    lines = []
    for j in range(D):
        cells = " & ".join(f"{ess[k][f'min_{j}']:.0f} & {ess[k][f'max_{j}']:.0f}" for k in DESIGNS)
        lines.append(f"$j={j}$ & {cells} \\\\")
    write(
        "tab_posterior_ess.tex",
        "\\begin{tabular}{lrrrrrr}\n\\toprule\n"
        "& \\multicolumn{2}{c}{Scenario 1} & \\multicolumn{2}{c}{Scenario 2} & \\multicolumn{2}{c}{Scenario 3} \\\\\n"
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}\n"
        "& min & max & min & max & min & max \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n",
    )


def application_tables():
    app = CONFIG["APPLICATION_DIR"]
    flow = pd.read_csv(app / "sample_flow.csv")
    write(
        "tab_nhanes_flow.tex",
        "\\begin{tabular}{lr}\n\\toprule\nStep & $n$ \\\\\n\\midrule\n"
        + "\n".join(f"{r.step} & {r.n:,} \\\\" for r in flow.itertuples())
        + "\n\\bottomrule\n\\end{tabular}\n",
    )
    tab = pd.read_csv(app / "shared_solutions.csv")
    labels = {
        "intercept": "Intercept",
        "insured": "insured",
        "usualcare": "usualcare",
        "age": "age",
        "bmi": "bmi",
        "female": "female",
    }
    write(
        "tab_nhanes_shared.tex",
        "\\begin{tabular}{lrrrrr}\n\\toprule\n"
        "Term & $\\hat\\beta_{\\mathrm{A}}$ & $\\hat\\gamma_{\\mathrm{A}}$ & $\\hat\\beta_{\\mathrm{B}}$ & "
        "$\\hat\\gamma_{\\mathrm{B}}$ & $\\hat\\beta_{\\mathrm{LR}}$ \\\\\n\\midrule\n"
        + "\n".join(
            f"{labels[r.term]} & {fmt(r.beta_A)} & {fmt(r.gamma_A)} & {fmt(r.beta_B)} & {fmt(r.gamma_B)} & {fmt(r.beta_LR)} \\\\"
            for r in tab.itertuples()
        )
        + "\n\\bottomrule\n\\end{tabular}\n",
    )
    comp = pd.read_csv(app / "model_comparison.csv")
    est = pd.read_csv(app / "context_estimates.csv")
    write(
        "tab_nhanes_models.tex",
        "\\begin{tabular}{lrrr}\n\\toprule\nModel & Parameters & Log-likelihood & AIC \\\\\n\\midrule\n"
        + "\n".join(f"{r.model} & {r.n_params} & {fmt(r.loglik)} & {fmt(r.AIC)} \\\\" for r in comp.itertuples())
        + "\n\\bottomrule\n\\end{tabular}\n",
    )
    write(
        "tab_nhanes_context.tex",
        "\\begin{tabular}{llrr}\n\\toprule\nComponent & Term & Estimate & SE \\\\\n\\midrule\n"
        + "\n".join(
            f"{r.component} & {labels[r.term]} & {fmt(r.estimate)} & {fmt(r.se)} \\\\" for r in est.itertuples()
        )
        + "\n\\bottomrule\n\\end{tabular}\n",
    )
    age = pd.read_csv(app / "age_comparison.csv")
    write(
        "tab_nhanes_age.tex",
        "\\begin{tabular}{lrrrrrrr}\n\\toprule\n"
        "& & \\multicolumn{2}{c}{Benchmark} & \\multicolumn{2}{c}{Solution 1} & \\multicolumn{2}{c}{Solution 2} \\\\\n"
        "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6} \\cmidrule(lr){7-8}\n"
        "Age & Self-report & Diabetes & Diagnosis & Diabetes & Diagnosis & Diabetes & Diagnosis \\\\\n\\midrule\n"
        + "\n".join(
            f"{r.age_group} & {fmt(r.self_report)} & {fmt(r.benchmark_prevalence)} & {fmt(r.benchmark_diagnosis)} & "
            f"{fmt(r.solution1_prevalence)} & {fmt(r.solution1_diagnosis)} & {fmt(r.solution2_prevalence)} & {fmt(r.solution2_diagnosis)} \\\\"
            for r in age.itertuples()
        )
        + "\n\\bottomrule\n\\end{tabular}\n",
    )
    print(pd.read_csv(app / "local_maxima.csv").round(3).to_string(index=False))
    with open(app / "summary.json") as fh:
        print(json.dumps(json.load(fh), indent=2))
    print(comp.to_string(index=False))


def main():
    CONFIG["OUTPUT_DIR"].mkdir(parents=True, exist_ok=True)
    sign = CONFIG["SIGN_DIR"]
    if sign.exists():
        print(pd.read_csv(sign / "threshold.csv").to_string(index=False))
        print(pd.read_csv(sign / "simulation_scenarios.csv").to_string(index=False))
    for f in [simulation_tables, posterior_tables, application_tables]:
        try:
            f()
        except FileNotFoundError as e:
            print(f"skipped {f.__name__}: {e}")


if __name__ == "__main__":
    main()
