"""Additional analyses after an internal review (post-hoc, exploratory; design logged in ANALYSIS_PLAN.md on 2026-12-23 before any result). Clean data, same 200 divisions, same rule family and risk model as 3.13/3.14.
 A fallback term: the same order, test and selection, once with the complete loss and once with a loss that ignores failures of the fallback plan (loss 0 after an intervention)
 B no supervisor: violation frequency   C violations with and without an accepted rule   D selected rules (g, m, t)   E design effect of the selected rules and a test with max(D_chosen, D_rule)
 F retrained models (5 replicates) with the correlation-aware test   G paired bootstrap over drives (10,000) against the run-time check
Usage: python run_review.py <planner>. Output: results/p3/review_<P>.json"""
import sys, json, pickle, collections
import numpy as np
from scipy.stats import binom
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import run_rq13 as R13
ROOT = __file__.rsplit("/", 2)[0]; DELTA, NS, NB = 0.1, 200, 10000; ALPHAS = [0.01, 0.02, 0.03]


def main(P):
    c = pickle.load(open(f"{ROOT}/results/cache/clean_{P}.pkl", "rb")); T0, tr = c["T"], c["tr"]; ct = ~tr; lg = T0.log_name.values.astype(str)[ct]; logs = np.array(sorted(set(lg)))
    H = np.zeros((len(lg), len(logs))); H[np.arange(len(lg)), np.searchsorted(logs, lg)] = 1; nl = H.sum(0); s_ = np.arange(NS)
    MG = np.stack([np.isin(logs, np.random.default_rng(s).permutation(logs)[: len(logs) // 2]) for s in range(NS)], 1).astype(float); G = MG.sum(0); n = nl @ MG; nt = nl.sum() - n
    lp = T0.cat_chosen.values.astype(float); lpg = lp[ct] @ H; k0 = lpg @ MG; r0 = k0 / n
    def deff(LG_):                                                                   # design effect of every rule (rows) in every division (columns), calibration half only
        K = LG_ @ MG; rh = K / n; V = (LG_ ** 2) @ MG - 2 * rh * ((LG_ * nl) @ MG) + rh ** 2 * ((nl ** 2) @ MG); return np.maximum(1.0, np.maximum(V, 0) * G / (G - 1) / n ** 2 / np.maximum(rh * (1 - rh) / n, 1e-12))
    D0 = deff(lpg[None])[0]
    def family(rep):
        T = T0.assign(cat_F4_lowrisk=c["f4c"][rep], score_F4_lowrisk=c["f4s"][rep]); r = c["r"][rep]; gt = np.concatenate([[-np.inf], np.quantile(r[tr], np.linspace(0, 1, 101)[1:-1]), [np.inf]])
        lam, L, S, I = R13.lam_matrices(T, r, T.f_rt_chosen_cat.values, gt, R13.FB); L0 = np.where(I, 0, lp[None].astype(np.int8))
        g = lambda x: x[:, ct].astype(np.float64) @ H
        return dict(lam=lam, o=np.argsort(L[:, tr].mean(1), kind="stable"), o0=np.argsort(L0[:, tr].mean(1), kind="stable"), LG=g(L), L0G=g(L0), SG=g(S), IG=g(I))
    def select(F, LGx, order, a, test, how):
        K = LGx @ MG; D = {"binomial": np.ones(NS), "deff": D0}.get(test); D = np.maximum(D0, deff(LGx)) if D is None else D
        ok = (binom.cdf(np.ceil(K / D), np.floor(n / D) if np.ndim(D) == 2 else np.floor(n / D)[None], a)[order]) <= DELTA; m = np.where(ok.all(0), len(order), ok.argmin(0)); KS, KI = F["SG"] @ MG, F["IG"] @ MG; j = np.zeros(NS, int)
        for s in range(NS):
            v = order[: m[s]]; j[s] = order[0]
            if m[s]: sc, iv = -np.round(KS[v, s] / n[s], 9), KI[v, s]; j[s] = v[np.lexsort((iv, sc) if how == "score" else (sc, iv))[0]]
        return j, m > 0
    def result(F, j, ok, a):                                                          # always evaluated with the complete loss on the test half
        f = lambda A: (A.sum(1)[j] - (A[j] * MG.T).sum(1)) / nt; rk = f(F["LG"]); over = rk > a
        return {"valid": float(ok.mean()), "risk": float(rk.mean()), "viol": float(over.mean()), "viol_accepted": float((over & ok).mean()), "viol_given_accepted": float(over[ok].mean()) if ok.any() else None,
                "viol_pool": float((F["LG"].sum(1)[j] / nl.sum() > a).mean()), "interv": float(f(F["IG"]).mean()), "score": float(f(F["SG"]).mean())}
    F = family(0); res = {"base": float(lpg.sum() / nl.sum()), "D_chosen": [float(x) for x in np.quantile(D0, [0, .5, 1])]}; DR = deff(F["LG"]); B = np.random.default_rng(99).multinomial(len(logs), np.ones(len(logs)) / len(logs), size=NB).astype(float)
    rt = next(i for i, (g, m, t) in enumerate(F["lam"]) if g == 1 and m == "F7_rtsafe" and t == np.inf); rk0 = (lpg.sum() - k0) / nt
    for a in ALPHAS:
        out = {"none": {"risk": float(rk0.mean()), "viol": float((rk0 > a).mean()), "score": float(((T0.score_chosen.values[ct].astype(float) @ H).sum() - (T0.score_chosen.values[ct].astype(float) @ H) @ MG).__truediv__(nt).mean())}}
        jr = np.full(NS, rt); out["run_time_check"] = result(F, jr, np.ones(NS, bool), a)
        for test in ("binomial", "deff", "deff_max"):
            KK = F["LG"] @ MG; D = {"binomial": np.ones(NS), "deff": D0}.get(test); D = np.maximum(D0, DR) if D is None else D; p = binom.cdf(np.ceil(KK / D), np.floor(n / D) if np.ndim(D) == 2 else np.floor(n / D)[None], a)[F["o"]]; ok = p <= DELTA; m = np.where(ok.all(0), len(p), ok.argmin(0))
            out["run_time_check"][f"accepted_{test}"] = float((np.where(F["o"] == rt)[0][0] < m).mean())
            for how in ("score", "min"):
                for nm, LGx, o in (("complete", F["LG"], F["o"]), ("ignore_fallback", F["L0G"], F["o0"])):
                    j, ok_ = select(F, LGx, o, a, test, how); q = result(F, j, ok_, a)
                    if nm == "complete":
                        rules = [F["lam"][x] for x in j]; q["rules"] = {f"g{g}|{mm}": c_ for (g, mm), c_ in collections.Counter((g, mm) for g, mm, _ in rules).most_common()}; q["t_quartiles"] = [float(x) for x in np.quantile([min(max(t, -1), 2) for *_, t in rules], [.25, .5, .75])]
                        q["D_rule_quartiles"] = [float(x) for x in np.quantile(DR[j, s_], [0, .5, 1])]; q["share_D_rule_above_D_chosen"] = float((DR[j, s_] > D0).mean())
                        W = 1 - MG; cnt = np.maximum(W.sum(1), 1); q["minus_run_time_check"] = {}
                        for lab, A in (("risk", F["LG"]), ("interv", F["IG"]), ("score", F["SG"])):
                            dl = ((A[j].T - A[rt][:, None]) * W).sum(1) / cnt; bs = (B @ dl) / (B @ nl); q["minus_run_time_check"][lab] = {"est": float(dl.sum() / nl.sum()), "ci95": [float(x) for x in np.quantile(bs, [.025, .975])]}
                    out[f"{test}|{how}|{nm}"] = q
        res[a] = out
    for rep in range(1, c["r"].shape[0]):
        Fr = family(rep)
        for a in ALPHAS[1:]:
            for how in ("score", "min"): res[a].setdefault(f"replicates|deff|{how}", []).append(result(Fr, *select(Fr, Fr["LG"], Fr["o"], a, "deff", how), a))
    json.dump(res, open(f"{ROOT}/results/p3/review_{P}.json", "w"), indent=1); old = json.load(open(f"{ROOT}/results/p3/cluster_{P}.json")); fr = json.load(open(f"{ROOT}/results/p3/frontier.json"))[P]; E = []
    for a in ALPHAS[1:]:
        for x, y in ((res[a]["deff|score|complete"], {"viol": old[str(a)]["deff_binomial"]["viol_test"], **{k: old[str(a)]["deff_binomial"][k] for k in ("valid", "risk", "interv")}}), (res[a]["deff|min|complete"], fr[f"{a}|deff"]["min"])): E += [abs(x[k] - y[k]) for k in ("valid", "risk", "viol", "interv")]
    print("REPRO max difference to the stored results", max(E)); assert max(E) < 1e-9; print("REVIEW_OK", P)


if __name__ == "__main__": main(sys.argv[1])
