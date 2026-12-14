#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np


def save_figure(fig, base):
    for ext in ["pdf", "png"]:
        fig.savefig(f"{base}.{ext}", dpi=300, bbox_inches="tight")


def effective_sample_size(x):
    """effective sample size with Geyer's initial positive sequence estimator"""
    x = np.asarray(x, dtype=float)
    n = len(x)
    x = x - x.mean()
    f = np.fft.rfft(x, n=2 * n)
    acov = np.fft.irfft(f * np.conj(f))[:n] / n
    if acov[0] <= 0:
        return float(n)
    rho = acov / acov[0]
    s = 0.0
    for k in range(0, n - 1, 2):
        pair = rho[k] + rho[k + 1]
        if pair <= 0:
            break
        s += pair
    tau = 2 * s - 1
    return float(n / max(tau, 1e-12))
