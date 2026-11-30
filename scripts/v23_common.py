#!/usr/bin/env python3
"""Release 9.0.0. Selectors of docs/v23_analysis_plan.md, Section A, on a common interface:
est (K,) selection-set quality, boot (B x K) cluster-bootstrap replicates, names (K), default name, alpha.
Each returns (choice, info)."""
from __future__ import annotations
import numpy as np
from scipy.stats import norm

SELECTORS = ["argmax", "cert_bonf", "cert_stepdown", "one_se", "sign_holm", "stability"]


def _holm(p, alpha):
    """Indices rejected by Holm's step-down procedure."""
    order = np.argsort(p); m = p.size; rej = []
    for i, j in enumerate(order):
        if p[j] <= alpha / (m - i):
            rej.append(j)
        else:
            break
    return rej


def select(method, est, boot, names, default, alpha=0.05):
    K = len(names); d = names.index(default); c = int(np.argmax(est))
    diff = boot - boot[:, [d]]                       # B x K replicate gains over the default
    gain = est - est[d]
    sd = diff.std(axis=0, ddof=1)
    info = {"argmax": names[c]}
    if method == "argmax":
        ch = c
    elif method == "cert_bonf":
        lcb = gain[c] - norm.ppf(1 - alpha / K) * sd[c]
        info["lcb"] = float(lcb); ch = c if (c != d and lcb > 0) else d
    elif method == "cert_stepdown":
        idx = [k for k in range(K) if k != d]
        z = np.array([gain[k] / sd[k] if sd[k] > 0 else (np.inf if gain[k] > 0 else -np.inf) for k in idx])
        p = 1 - norm.cdf(z)
        rej = [idx[j] for j in _holm(p, alpha)]
        info["n_certified"] = len(rej)
        ch = max(rej, key=lambda k: est[k]) if rej else d
    elif method == "one_se":
        ch = c if (c != d and gain[c] > sd[c]) else d
    elif method == "sign_holm":
        idx = [k for k in range(K) if k != d]
        B = diff.shape[0]
        p = np.array([(1 + (diff[:, k] <= 0).sum()) / (B + 1) for k in idx])
        rej = [idx[j] for j in _holm(p, alpha)]
        ch = max(rej, key=lambda k: est[k]) if rej else d
    elif method == "stability":
        am = np.bincount(boot.argmax(axis=1), minlength=K)
        ch = int(np.argmax(am)); info["freq"] = float(am[ch] / boot.shape[0])
    else:
        raise ValueError(method)
    info["switched"] = bool(ch != d)
    return names[ch], info


def per_candidate_lcb(est, boot, names, default, alpha=0.05):
    """Unadjusted-by-selection lower bounds of every candidate's gain at level alpha / K (the premise of the lemma)."""
    K = len(names); d = names.index(default)
    diff = boot - boot[:, [d]]; sd = diff.std(axis=0, ddof=1)
    return (est - est[d]) - norm.ppf(1 - alpha / K) * sd
