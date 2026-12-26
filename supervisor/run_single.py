"""Single test of the run-time check (added 2026-12-27 after the second internal review, post-hoc and exploratory; design logged before any result of this script).
The rule "intervene if and only if the check flags the chosen plan" with one fixed fallback plan is tested alone, without the rule family and without the order, with the correlation-aware test of 3.14 and with the stricter test (larger design effect).
Same 200 divisions as elsewhere. Clean data: all planners. Degraded inputs (needs run_rq3.py): the same single test on labelled scenes of the target condition from the calibration drives.
Usage: python run_single.py <planner>. Output: results/p3/single_<P>.json"""
import sys, json, os, pickle
import numpy as np
from scipy.stats import binom
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import run_rq13 as R13
ROOT = __file__.rsplit("/", 2)[0]; DELTA, NS = 0.1, 200; ALPHAS = [0.01, 0.02, 0.03]


def single(k, ku, ki, nl, MG, a):
    """k, ku, ki: failures of the rule, failures of the chosen plans and interventions per drive; nl: scenes per drive; MG: drives x divisions (calibration half = 1)."""
    n = nl @ MG; nt = nl.sum() - n; G = ((nl[:, None] * MG) > 0).sum(0)
    def deff(x): r = (x @ MG) / n; V = (((x[:, None] - r * nl[:, None]) ** 2) * MG).sum(0); return np.maximum(1.0, V * G / (G - 1) / n ** 2 / np.maximum(r * (1 - r) / n, 1e-12))
    K = k @ MG; rk = (k.sum() - K) / nt; D0 = deff(ku); out = {"risk": float(rk.mean()), "viol": float((rk > a).mean()), "interv": float(((ki.sum() - ki @ MG) / nt).mean()), "risk_pool": float(k.sum() / nl.sum())}
    for nm, D in (("deff", D0), ("deff_max", np.maximum(D0, deff(k)))):
        ok = binom.cdf(np.ceil(np.round(K / D, 9)), np.floor(n / D), a) <= DELTA; out[nm] = {"accepted": float(ok.mean()), "viol_and_accepted": float((ok & (rk > a)).mean())}
    return out


def main(P):
    c = pickle.load(open(f"{ROOT}/results/cache/clean_{P}.pkl", "rb")); T0, tr = c["T"], c["tr"]; ct = ~tr; lg = T0.log_name.values.astype(str)[ct]; logs = np.array(sorted(set(lg)))
    T = T0.assign(cat_F4_lowrisk=c["f4c"][0], score_F4_lowrisk=c["f4s"][0]); r = c["r"][0]; gt = np.concatenate([[-np.inf], np.quantile(r[tr], np.linspace(0, 1, 101)[1:-1]), [np.inf]])
    lam, L, S, I = R13.lam_matrices(T, r, T.f_rt_chosen_cat.values, gt, R13.FB); u = len(lam) // 2 - 1; ix = {m: next(i for i, (g, mm, t) in enumerate(lam) if g == 1 and mm == m and t == np.inf) for m in ("F7_rtsafe", "F6_rtclose")}
    MG = np.stack([np.isin(logs, np.random.default_rng(s).permutation(logs)[: len(logs) // 2]) for s in range(NS)], 1).astype(float)
    def sums(A, g): H = np.zeros((len(g), len(logs))); H[np.arange(len(g)), np.searchsorted(logs, g)] = 1; return A.astype(float) @ H, H.sum(0)
    rows = [u, *ix.values()]; Lg, nl = sums(L[rows][:, ct], lg); Ig, _ = sums(I[rows][:, ct], lg)
    assert np.array_equal(L[u][ct], T0.cat_chosen.values[ct]), "rule u must be the chosen plan without interventions"
    res = {"clean": {str(a): {m: single(Lg[1 + q], Lg[0], Ig[1 + q], nl, MG, a) for q, m in enumerate(ix)} for a in ALPHAS}}
    f = f"{ROOT}/results/cache/rq3_mat_{P}.pkl"
    if os.path.exists(f):
        X = pickle.load(open(f, "rb")); assert (X["logs"] == logs).all()
        for v, t in X["shift"].items(): Lv, nv = sums(t[0][rows], t[3]); Iv, _ = sums(t[1][rows], t[3]); res[v] = {str(a): {m: single(Lv[1 + q], Lv[0], Iv[1 + q], nv, MG, a) for q, m in enumerate(ix)} for a in ALPHAS}
        old = json.load(open(f"{ROOT}/results/p3/rq3_{P}.json")); d = max(abs(res[v][a]["F7_rtsafe"][k] - old[f"{v}|privileged"][a]["rt_rule_F7"][k]) for v in X["shift"] for a in ("0.02", "0.03") for k in ("risk", "viol", "interv")); print("REPRO degraded", d); assert d < 1e-5
    rv = json.load(open(f"{ROOT}/results/p3/review_{P}.json")); d = max(abs(res["clean"][a]["F7_rtsafe"][k] - rv[a]["run_time_check"][k]) for a in ("0.02", "0.03") for k in ("risk", "viol", "interv")); print("REPRO clean", d); assert d < 1e-9
    json.dump(res, open(f"{ROOT}/results/p3/single_{P}.json", "w"), indent=1); print("SINGLE_OK", P, {v: {a: {m: (round(100 * z["risk"], 2), z["viol"], z["deff"]["accepted"], z["deff_max"]["accepted"]) for m, z in y.items()} for a, y in x.items()} for v, x in res.items()})


if __name__ == "__main__": main(sys.argv[1])
