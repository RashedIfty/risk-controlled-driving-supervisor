"""Intervention-budget frontier (pre-specified in 3.12) for the revised supervisor, with the binomial (3.13) and the correlation-aware (3.14) test.
Among the certified rules whose calibration intervention rate is <= beta, the best calibration score is selected ('min': fewest interventions).
Also reports how often the plain run-time rules (g1, F6/F7, t = +inf; members of the family) are certified. Output: results/p3/frontier.json"""
import sys, json, pickle
import numpy as np
from scipy.stats import binom
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import run_rq13 as R13
ROOT = __file__.rsplit("/", 2)[0]; DELTA, NS = 0.1, 200; ALPHAS = [0.02, 0.025, 0.03]; BETAS = [0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 1.0]; out = {}
for P in ["dd", "dp", "gtrs_dense", "hydra_mdp", "gtrs_aug"]:
    c = pickle.load(open(f"{ROOT}/results/cache/clean_{P}.pkl", "rb")); T, tr = c["T"], c["tr"]; ct = ~tr; r = c["r"][0]
    T = T.assign(cat_F4_lowrisk=c["f4c"][0], score_F4_lowrisk=c["f4s"][0]); lg = T.log_name.values.astype(str)[ct]; logs = np.array(sorted(set(lg)))
    gt = np.concatenate([[-np.inf], np.quantile(r[tr], np.linspace(0, 1, 101)[1:-1]), [np.inf]])
    lam, L, S, I = R13.lam_matrices(T, r, T.f_rt_chosen_cat.values, gt, R13.FB); o = np.argsort(L[:, tr].mean(1), kind="stable")
    H = np.zeros((len(lg), len(logs))); H[np.arange(len(lg)), np.searchsorted(logs, lg)] = 1; nl = H.sum(0); LG, SG, IG = (x[:, ct].astype(np.float64) @ H for x in (L, S, I))
    MG = np.stack([np.isin(logs, np.random.default_rng(s).permutation(logs)[: len(logs) // 2]) for s in range(NS)], 1).astype(float); G = MG.sum(0)
    n = nl @ MG; K, KS, KI = LG @ MG, SG @ MG, IG @ MG; nt = nl.sum() - n; u = len(lam) // 2 - 1; ru = K[u] / n
    V = (LG[u] ** 2) @ MG - 2 * ru * ((LG[u] * nl) @ MG) + ru ** 2 * ((nl ** 2) @ MG); D = np.maximum(1, V * G / (G - 1) / n ** 2 / (ru * (1 - ru) / n)); out[P] = {}
    rt = {m: [i for i, (g, mm, t) in enumerate(lam) if g == 1 and mm == m and np.isinf(t) and t > 0][0] for m in ("F6_rtclose", "F7_rtsafe")}
    for a in ALPHAS:
        for nm, p in (("binomial", binom.cdf(K, n[None], a)), ("deff", binom.cdf(np.ceil(K / D), np.floor(n / D)[None], a))):
            ok = p[o] <= DELTA; m = np.where(ok.all(0), len(o), ok.argmin(0)); res = {}
            for b in BETAS + ["min"]:
                j, have = np.full(NS, o[0]), np.zeros(NS, bool)
                for s in range(NS):
                    v = o[: m[s]]
                    if b != "min": v = v[KI[v, s] / n[s] <= b]
                    if len(v): have[s] = True; sc = -np.round(KS[v, s] / n[s], 9); iv = KI[v, s]; j[s] = v[np.lexsort((sc, iv) if b == "min" else (iv, sc))[0]]
                s_ = np.arange(NS); f = lambda A, KA: (A.sum(1)[j] - KA[j, s_]) / nt; rk = f(LG, K)
                res[str(b)] = {"valid": float(have.mean()), "risk": float(rk.mean()), "viol": float((rk > a).mean()), "interv": float(f(IG, KI).mean()), "score": float(f(SG, KS).mean())}
            res["rt_rule_certified"] = {k: float(np.mean([i in set(o[: m[s]]) for s in range(NS)])) for k, i in rt.items()}; out[P][f"{a}|{nm}"] = res
            print(P, a, nm.ljust(8), {b: "%.2f %.2f/%.2f/%.1f/%.3f" % (x["valid"], 100 * x["risk"], x["viol"], 100 * x["interv"], x["score"]) for b, x in res.items() if b in ("0.05", "0.1", "0.2", "1.0", "min")}, "rt certified", res["rt_rule_certified"])
json.dump(out, open(f"{ROOT}/results/p3/frontier.json", "w"), indent=1)
