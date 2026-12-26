"""RQ3, exploratory (fixed 2026-12-23 before the extended shift sets exist): calibration with labelled shifted scenes.
Rule family, order and correlation-aware test (3.14) are unchanged. For each split the calibration scenes come from calibration-half drives, the evaluation scenes from test-half drives.
  clean   : clean scenes only (= corr_aware of run_rq3.py, reproduced as a check)
  same    : shifted scenes of the target shift only. The bound then refers to the target condition.
  pooled  : clean scenes plus all other shifts. The target shift is unseen, and the bound refers to the pool, not to the target.
Usage: python run_rq3_shiftcal.py <planner>   (after run_rq3.py)  -> results/p3/rq3_shiftcal_<planner>.json"""
import sys, json, pickle
import numpy as np
from scipy.stats import binom
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from run_rq3 import select, ROOT, ALPHAS
import os; NS = int(os.environ.get("RQ3_SPLITS", 200))


def main(P):
    c = pickle.load(open(f"{ROOT}/results/cache/rq3_mat_{P}.pkl", "rb")); logs, o = c["logs"], c["order"]
    half = np.stack([np.isin(logs, list(np.random.default_rng(s).permutation(logs)[: len(logs) // 2])) for s in range(NS)], 1)      # logs x splits
    # per-drive sums are enough: k[rule, drive], n[drive]
    def sums(t):
        A = np.zeros((len(t[3]), len(logs))); A[np.arange(len(t[3])), np.searchsorted(logs, t[3])] = 1; return [x.astype(np.float64) @ A for x in t[:3]] + [A.sum(0)]
    Q = {"clean": sums(c["clean"]), **{v: sums(t) for v, t in c["shift"].items()}}; u = c["clean"][0].shape[0] // 2 - 1
    def ltt(q, a, minimal):
        K, KI, KS = (x @ half for x in q[:3]); n = q[3] @ half; ok = n > 0; nn = np.maximum(n, 1)
        ku, m = q[0][u][:, None] * half, q[3][:, None] * half; ru = K[u] / nn; G = np.maximum((m > 0).sum(0), 2); v = np.maximum(ru * (1 - ru) / nn, 1e-12)
        D = np.maximum(1, ((ku - ru * m) ** 2).sum(0) * G / (G - 1) / nn ** 2 / v); p = binom.cdf(np.ceil(np.round(K / D, 9)), np.floor(nn / D)[None], a); p[:, ~ok] = 1
        return select(o, K, KS, KI, nn, p, minimal)
    res = {}
    for v in c["shift"]:
        E = Q[v]; te = ~half; ne = E[3] @ te; use = (ne >= 50) & (E[3] @ half >= 50); s = np.arange(NS); res[v] = {"n_splits_used": int(use.sum()), "n_drives": int((E[3] > 0).sum())}
        pool = [sum(Q[w][i] for w in Q if w != v) for i in range(4)]
        for a in ALPHAS:
            r = {}
            for nm, q in (("clean", Q["clean"]), ("same", E), ("pooled", pool)):
                for sel, mn in (("score", False), ("min", True)):
                    j, ok = ltt(q, a, mn); rk, iv, sc = (((x @ te)[j, s] / np.maximum(ne, 1))[use] for x in E[:3]); k = np.asarray(ok, bool)[use]
                    r[f"{nm}_{sel}"] = {"found": float(k.mean()), "risk": float(rk.mean()), "viol": float((rk > a).mean()), "viol_and_found": float(((rk > a) & k).mean()), "interv": float(iv.mean()), "score": float(sc.mean())}
            res[v][str(a)] = r
    json.dump(res, open(f"{ROOT}/results/p3/rq3_shiftcal_{P}.json", "w"), indent=1)
    M = json.load(open(f"{ROOT}/results/p3/rq3_{P}.json")); bad = [(v, a) for v in res for a in map(str, ALPHAS) if abs(res[v][a]["clean_score"]["risk"] - M[f"{v}|privileged"][a]["corr_aware"]["risk"]) > 1e-5]
    print(P, "check against run_rq3 corr_aware:", "identical" if not bad else f"DIFFERENT {bad}")
    for v in res:
        print(f"  {v:16s} drives {res[v]['n_drives']:2d} a=3% found/risk/viol&found/interv:", {k: "%.2f/%.1f/%.2f/%.0f" % (x["found"], 100 * x["risk"], x["viol_and_found"], 100 * x["interv"]) for k, x in res[v]["0.03"].items() if k.endswith("score")})


if __name__ == "__main__": main(sys.argv[1])
