"""Synthetic check of the binomial and the cluster-robust fixed-sequence tests when scenes are correlated within logs.
48 logs (calibration half) of ~88 scenes (sizes drawn from a gamma law); the scene failure probability of a rule is scaled by a log-level gamma
factor with mean 1 and variance phi. A sequence of rules has true risks rising through alpha. Error = any rule with true risk > alpha is accepted
(family-wise error, must be <= delta = 0.1). 4,000 trials per cell."""
import sys, json
import numpy as np
from scipy.stats import binom, t as tdist
ALPHA, DELTA, NT, G = 0.02, 0.1, 4000, 48
risks = np.array([0.006, 0.008, 0.010, 0.012, 0.014, 0.016, 0.018, 0.0201, 0.022, 0.025]); out = {}
BASES = [0.0265, 0.053, 0.107]      # failure rate of the unsupervised planner (as Dense, DD, DP); only used to estimate the design effect
for phi, BASE in [(ph, b) for ph in (0.0, 0.5, 1.0, 2.0) for b in BASES]:
    rng = np.random.default_rng(2026); e = {k: 0 for k in ("binomial", "cluster_t", "deff_binomial")}; acc = dict(e); deff = []
    for _ in range(NT):
        m = np.maximum(rng.gamma(2.0, 44.0, G).astype(int), 5); f = rng.gamma(1 / phi, phi, G) if phi else np.ones(G); n = m.sum()
        # nested rules: failures of rule j are a superset of those of rule j-1 (as for thresholds of one risk score)
        inc = np.diff(np.concatenate([[0], risks, [BASE]])); K = np.cumsum(rng.binomial(m[None], np.clip(inc[:, None] * f[None], 0, 1)), 0)
        rh = K.sum(1) / n; se = np.sqrt(((K - rh[:, None] * m) ** 2).sum(1) * G / (G - 1)) / n; deff.append(se[7] ** 2 / max(rh[7] * (1 - rh[7]) / n, 1e-12))
        D = max(1.0, se[-1] ** 2 / max(rh[-1] * (1 - rh[-1]) / n, 1e-12)); K, rh, se = K[:-1], rh[:-1], se[:-1]    # design effect of the unsupervised planner
        for nm, p in (("deff_binomial", binom.cdf(np.ceil(K.sum(1) / D), int(n / D), ALPHA)), ("binomial", binom.cdf(K.sum(1), n, ALPHA)), ("cluster_t", tdist.sf((ALPHA - rh) / np.maximum(se, 1e-12), G - 1))):
            ok = p <= DELTA; k = len(ok) if ok.all() else ok.argmin(); e[nm] += k > 7; acc[nm] += k
    out[f"phi{phi}_base{BASE}"] = {"design_effect": float(np.mean(deff)), **{nm: {"fwer": float(e[nm] / NT), "mean_rules_accepted": float(acc[nm] / NT)} for nm in e}}; print(phi, BASE, round(float(np.mean(deff)), 2), {k: (round(e[k] / NT, 3), round(acc[k] / NT, 2)) for k in e}, flush=True)
json.dump(out, open(__file__.rsplit("/", 2)[0] + "/results/p26/cluster_synthetic.json", "w"), indent=1)
