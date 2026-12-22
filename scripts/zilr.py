#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Zero-inflated logistic regression (ZILR) model.

The model is P(y = 1 | x, z) = F(beta' x) F(gamma' z), where F is the inverse
logit function, beta is the coefficient vector of the ordinary logistic
regression component, and gamma is that of the structural-zero component,
i.e., F(gamma' z) is the probability of not being a structural zero.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


# basic functions


def log_inv_logit(eta):
    """log F(eta), computed stably"""
    return -np.logaddexp(0.0, -eta)


def log1m_exp(a):
    """log(1 - exp(a)) for a <= 0, computed stably"""
    a = np.minimum(a, -1e-300)
    with np.errstate(divide="ignore"):
        return np.where(a > -0.693, np.log(-np.expm1(a)), np.log1p(-np.exp(a)))


# ordinary logistic regression model


def lr_loglik(beta, X, y):
    eta = X @ beta
    return np.sum(y * log_inv_logit(eta) + (1 - y) * log_inv_logit(-eta))


def lr_score(beta, X, y):
    return X.T @ (y - expit(X @ beta))


def lr_weighted_fit(X, w, max_iter=1000):
    """
    maximizer of sum_i {w_i log F(x_i' theta) + (1 - w_i) log(1 - F(x_i' theta))}
    for w_i in [0, 1]; with w = y, this is the maximum likelihood estimate of
    the logistic regression model
    """
    d = X.shape[1]
    res = minimize(
        lambda b: -lr_loglik(b, X, w),
        np.zeros(d),
        jac=lambda b: -lr_score(b, X, w),
        method="L-BFGS-B",
        options={"maxiter": max_iter},
    )
    return {
        "coef": res.x,
        "loglik": -res.fun,
        "success": bool(res.success),
        "grad_max": float(np.max(np.abs(lr_score(res.x, X, w)))),
    }


# zero-inflated logistic regression model


def zilr_loglik(params, X, Z, y):
    d = X.shape[1]
    beta, gamma = params[:d], params[d:]
    log_pi = log_inv_logit(X @ beta) + log_inv_logit(Z @ gamma)
    return np.sum(y * log_pi + (1 - y) * log1m_exp(log_pi))


def zilr_score(params, X, Z, y):
    d = X.shape[1]
    beta, gamma = params[:d], params[d:]
    eta_b, eta_g = X @ beta, Z @ gamma
    log_pi = log_inv_logit(eta_b) + log_inv_logit(eta_g)
    pi = np.exp(log_pi)
    one_m_pi = np.exp(log1m_exp(log_pi))
    r = (y - pi) / one_m_pi
    grad_beta = X.T @ (expit(-eta_b) * r)
    grad_gamma = Z.T @ (expit(-eta_g) * r)
    return np.concatenate([grad_beta, grad_gamma])


def zilr_hessian(params, X, Z, y, h=1e-5):
    """numerical Hessian matrix from central differences of the score"""
    k = len(params)
    H = np.zeros((k, k))
    for j in range(k):
        e = np.zeros(k)
        e[j] = h
        H[:, j] = (zilr_score(params + e, X, Z, y) - zilr_score(params - e, X, Z, y)) / (
            2 * h
        )
    return (H + H.T) / 2


def fit_zilr(X, Z, y, rng, n_starts=5, init_sd=0.1, max_iter=1000):
    """
    maximum likelihood computation by L-BFGS-B from n_starts initial values
    drawn from N(0, init_sd^2 I); the solution with the largest value of the
    log-likelihood function is returned
    """
    d, p = X.shape[1], Z.shape[1]
    best = None
    for _ in range(n_starts):
        init = rng.normal(scale=init_sd, size=d + p)
        res = minimize(
            lambda t: -zilr_loglik(t, X, Z, y),
            init,
            jac=lambda t: -zilr_score(t, X, Z, y),
            method="L-BFGS-B",
            options={"maxiter": max_iter},
        )
        if best is None or -res.fun > best["loglik"]:
            best = {
                "beta": res.x[:d],
                "gamma": res.x[d:],
                "loglik": -res.fun,
                "success": bool(res.success),
                "n_iter": int(res.nit),
            }
    theta = np.concatenate([best["beta"], best["gamma"]])
    best["grad_max"] = float(np.max(np.abs(zilr_score(theta, X, Z, y))))
    best["coef_max"] = float(np.max(np.abs(theta)))
    return best


def boundary_diagnostic(beta, gamma, X, y, tol=1e-6):
    """
    For a computation in which one coefficient vector diverges (shared design),
    let u be the direction of the diverging vector and P = {i : u' x_i > 0}.
    Returns whether u' x_i >= 0 for all i with y_i = 1, whether all i with
    u' x_i < 0 have y_i = 0, and the maximized log-likelihood function of the
    logistic regression model on P, which is the limit value of the zero-inflated
    log-likelihood function along u.
    """
    diverging = beta if np.linalg.norm(beta) >= np.linalg.norm(gamma) else gamma
    u = diverging / np.linalg.norm(diverging)
    s = X @ u
    scale = np.max(np.abs(s))
    pos = s > tol * scale
    neg = s < -tol * scale
    face = lr_weighted_fit(X[pos], y[pos])
    return {
        "ones_nonnegative": bool(np.all(s[y == 1] >= -tol * scale)),
        "negative_all_zero": bool(np.all(y[neg] == 0)),
        "n_cut_zeros": int(neg.sum()),
        "face_loglik": face["loglik"],
    }


# labeling of the two components under the shared design


def lr_rule(beta, gamma, beta_lr):
    """ordered pair whose first component is closer to the logistic regression estimate"""
    if np.linalg.norm(beta - beta_lr) <= np.linalg.norm(gamma - beta_lr):
        return beta, gamma
    return gamma, beta


def label_invariant_error(beta, gamma, beta_true, gamma_true):
    theta = np.concatenate([beta, gamma])
    e1 = np.linalg.norm(theta - np.concatenate([beta_true, gamma_true]))
    e2 = np.linalg.norm(theta - np.concatenate([gamma_true, beta_true]))
    return min(e1, e2)


# data generation


def generate_covariates(n, d, rng, design="continuous", n_continuous=None):
    """
    covariate matrix with an intercept column; the non-intercept covariates are
    independent standard normal ('continuous'), Bernoulli(0.5) ('binary'), or
    the first n_continuous are standard normal and the rest Bernoulli(0.5)
    ('mixed')
    """
    X = np.ones((n, d))
    if design == "continuous":
        X[:, 1:] = rng.standard_normal((n, d - 1))
    elif design == "binary":
        X[:, 1:] = rng.binomial(1, 0.5, size=(n, d - 1))
    elif design == "mixed":
        X[:, 1 : 1 + n_continuous] = rng.standard_normal((n, n_continuous))
        X[:, 1 + n_continuous :] = rng.binomial(1, 0.5, size=(n, d - 1 - n_continuous))
    else:
        raise ValueError(design)
    return X


def generate_response(X, Z, beta, gamma, rng):
    """h ~ Bernoulli(F(gamma' z)), y* ~ Bernoulli(F(beta' x)), y = h y*"""
    h = rng.binomial(1, expit(Z @ gamma))
    y_star = rng.binomial(1, expit(X @ beta))
    return h * y_star
