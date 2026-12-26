"""Robustness to within-log dependence (exploratory, post-hoc). The binomial test of 3.13 treats scenes as independent, but scenes of one
log are correlated. Compares it with a cluster-robust one-sided t test over logs, along the same order and with the same selection.
Reports the violation frequency on the test half (as elsewhere) and on the whole calibration/test pool (rate of the selected rule).
Usage: python run_cluster.py <planner>. Output: results/p3/cluster_<P>.json"""
import sys, json, pickle
import numpy as np
from scipy.stats import binom, t as tdist
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import run_rq13 as R13
ROOT = __file__.rsplit("/", 2)[0]; DELTA, NS = 0.1, 200; ALPHAS = [0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06]


def main(P):
    c = pickle.load(open(f"{ROOT}/results/cache/clean_{P}.pkl", "rb")); T, tr = c["T"], c["tr"]; ct = ~tr; r = c["r"][0]
    T = T.assign(cat_F4_lowrisk=c["f4c"][0], score_F4_lowrisk=c["f4s"][0]); lg = T.log_name.values.astype(str)[ct]; logs = np.array(sorted(set(lg)))
    gt = np.concatenate([[-np.inf], np.quantile(r[tr], np.linspace(0, 1, 101)[1:-1]), [np.inf]])
    lam, L, S, I = R13.lam_matrices(T, r, T.f_rt_chosen_cat.values, gt, R13.FB); o = np.argsort(L[:, tr].mean(1), kind="stable")
    li = np.searchsorted(logs, lg); H = np.zeros((len(lg), len(logs))); H[np.arange(len(lg)), li] = 1; nl = H.sum(0)
    LG, SG, IG = (x[:, ct].astype(np.float64) @ H for x in (L, S, I)); pool = LG.sum(1) / nl.sum()
    MG = np.stack([np.isin(logs, np.random.default_rng(s).permutation(logs)[: len(logs) // 2]) for s in range(NS)], 1).astype(float)
    n = nl @ MG; K = LG @ MG; rh = K / n; G = MG.sum(0)
    V = (LG ** 2) @ MG - 2 * rh * ((LG * nl) @ MG) + rh ** 2 * ((nl ** 2) @ MG); se = np.sqrt(np.maximum(V, 0) * G / (G - 1)) / n
    icc_deff = float((se[np.arange(len(lam)) == len(lam) // 2 - 1] ** 2 / (rh[len(lam) // 2 - 1] * (1 - rh[len(lam) // 2 - 1]) / n)).mean())   # design effect, last g0 rule = unsupervised planner
    u = len(lam) // 2 - 1; DE = np.maximum(1.0, se[u] ** 2 / (rh[u] * (1 - rh[u]) / n))            # per split, from the calibration half only
    q_ = o[:60]; near = se[q_] ** 2 / np.maximum(rh[q_] * (1 - rh[q_]) / n, 1e-12)
    res = {"design_effect_unsupervised": icc_deff, "design_effect_low_risk_rules_median": float(np.median(near)), "design_effect_low_risk_rules_max_rule": float(near.mean(1).max())}
    for a in ALPHAS:
        res[a] = {}
        for nm in ("binomial", "cluster_t", "deff_binomial"):
            p = binom.cdf(K, n[None], a) if nm == "binomial" else binom.cdf(np.ceil(K / DE), np.floor(n / DE)[None], a) if nm == "deff_binomial" else np.where(se > 0, tdist.sf((a - rh) / np.maximum(se, 1e-12), G - 1), binom.cdf(K, n[None], a))
            ok = p[o] <= DELTA; m = np.where(ok.all(0), len(o), ok.argmin(0)); j = np.zeros(NS, int)
            for s in range(NS):
                v = o[: m[s]]; j[s] = o[0] if m[s] == 0 else v[np.lexsort((IG[v] @ MG[:, s], -np.round(SG[v] @ MG[:, s] / n[s], 9)))[0]]
            s_ = np.arange(NS); nt = nl.sum() - n; rt = (LG.sum(1)[j] - K[j, s_]) / nt; iv = (IG.sum(1)[j] - (IG[j] * MG.T).sum(1)) / nt
            res[a][nm] = {"valid": float((m > 0).mean()), "risk": float(rt.mean()), "viol_test": float((rt > a).mean()), "viol_pool": float((pool[j] > a).mean()),
                          "interv": float(iv.mean()), "viol_test_when_valid": float((rt[m > 0] > a).mean()) if (m > 0).any() else None}
    json.dump(res, open(f"{ROOT}/results/p3/cluster_{P}.json", "w"), indent=1)
    print(P, {k: round(v, 2) for k, v in res.items() if isinstance(v, float)}); [print("  a", a, {k: tuple(round(v[q], 3) for q in ("valid", "risk", "viol_test", "viol_pool", "interv")) for k, v in res[a].items()}) for a in ALPHAS]


if __name__ == "__main__": main(sys.argv[1])
