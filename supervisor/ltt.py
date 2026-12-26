"""Learn-then-Test calibration of the execute-or-fallback supervisor (Section 3.12 of ANALYSIS_PLAN.md).

Decision rule for parameters lambda = (t, m): execute the planner's chosen plan if r(x) < t, otherwise execute
fallback m. The controlled risk is the catastrophic rate of the *executed* plan, which includes fallback failures,
so it is not monotone in t. Validity therefore comes from fixed-sequence testing along a pre-specified order
(from "always fall back" to "never fall back"), which controls the family-wise error rate for any loss shape.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binom


def threshold_grid(risk_cal: np.ndarray, n_grid: int = 101) -> np.ndarray:
    """Thresholds ordered from always-fallback (-inf) to never-fallback (+inf); interior points are quantiles."""
    qs = np.linspace(0.0, 1.0, n_grid)[1:-1]
    return np.concatenate([[-np.inf], np.quantile(risk_cal, qs), [np.inf]])


def executed_loss(risk, t, loss_primary, loss_fallback):
    """Per-scene loss of the executed plan under threshold t."""
    use_primary = risk < t
    return np.where(use_primary, loss_primary, loss_fallback), ~use_primary


def binom_pvalue(k: float, n: float, alpha: float) -> float:
    """p-value for H0: risk > alpha given k losses in n i.i.d. binary trials (exact lower binomial tail)."""
    n_int = max(int(np.floor(n)), 1)
    k_int = int(np.ceil(k))
    return float(binom.cdf(k_int, n_int, alpha))


def calibrate(risk, loss_primary, fallbacks: dict, epdms_primary, epdms_fallbacks: dict,
              alpha: float, delta: float, n_grid: int = 101, weights=None):
    """Select lambda = (t, m).

    risk, loss_primary, epdms_primary: arrays over calibration scenes.
    fallbacks: {name: loss array}; epdms_fallbacks: {name: epdms array}.
    weights: optional importance weights (covariate shift). The weighted risk is tested with the effective sample
    size n_eff = (sum w)^2 / sum w^2.
    Returns dict with the selected lambda, the valid set and diagnostics. If no lambda is valid, 'selected' is None.
    """
    risk = np.asarray(risk, float); loss_primary = np.asarray(loss_primary, float)
    n = len(risk)
    w = np.ones(n) if weights is None else np.asarray(weights, float)
    w_norm = w / w.sum()
    n_eff = w.sum() ** 2 / (w ** 2).sum()
    grid = threshold_grid(risk, n_grid)
    level = delta / max(len(fallbacks), 1)            # Bonferroni over fallbacks
    valid, table = [], []
    for m, lf in fallbacks.items():
        lf = np.asarray(lf, float)
        for j, t in enumerate(grid):                  # fixed sequence: stop at the first non-rejection
            L, intervene = executed_loss(risk, t, loss_primary, lf)
            r_hat = float((w_norm * L).sum())
            p = binom_pvalue(r_hat * n_eff, n_eff, alpha)
            e = np.where(intervene, epdms_fallbacks[m], epdms_primary)
            row = {"m": m, "j": j, "t": float(t), "risk_hat": r_hat, "p": p,
                   "interv": float((w_norm * intervene).sum()), "epdms": float((w_norm * e).sum())}
            table.append(row)
            if p <= level:
                valid.append(row)
            else:
                break
    selected = None
    if valid:
        selected = max(valid, key=lambda r: (r["epdms"], -r["interv"]))
    return {"selected": selected, "valid": valid, "table": table, "n": n, "n_eff": n_eff, "level": level}


def apply(selected: dict, risk, loss_primary, fallbacks: dict, epdms_primary, epdms_fallbacks: dict):
    """Evaluate a selected lambda on (test) scenes. Returns rates and means."""
    if selected is None:
        return None
    m, t = selected["m"], selected["t"]
    L, intervene = executed_loss(np.asarray(risk, float), t, np.asarray(loss_primary, float), np.asarray(fallbacks[m], float))
    e = np.where(intervene, epdms_fallbacks[m], epdms_primary)
    return {"risk": float(L.mean()), "interv": float(intervene.mean()), "epdms": float(np.mean(e)), "m": m, "t": t}


def calibrate_mondrian(groups, *args, **kwargs):
    """Separate calibration in every group (one lambda per group); each group gets its own guarantee."""
    groups = np.asarray(groups)
    risk, loss_primary, fallbacks, epdms_primary, epdms_fallbacks = args[:5]
    out = {}
    for g in np.unique(groups):
        idx = groups == g
        out[g] = calibrate(np.asarray(risk)[idx], np.asarray(loss_primary)[idx],
                           {m: np.asarray(v)[idx] for m, v in fallbacks.items()}, np.asarray(epdms_primary)[idx],
                           {m: np.asarray(v)[idx] for m, v in epdms_fallbacks.items()}, *args[5:], **kwargs)
    return out
