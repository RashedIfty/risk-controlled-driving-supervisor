"""Collisions and departures from the drivable area separately (3.18, post-hoc and exploratory; design fixed before any result). Clean data, same 200 divisions, rule family, risk model and thresholds as 3.13/3.14.
 A rate of each type for no supervisor, the check with F7 and both selections of the 3.14 test   B joint calibration with one bound for collisions and one for departures (p = maximum of both corrected tests)
Usage: python run_types.py <planner>. Output: results/p3/types_<P>.json"""
import sys, json, glob, pickle
import numpy as np
from scipy.stats import binom
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pipeline as PL, run_rq13 as R13, dev_revision as DV
from sklearn.model_selection import GroupKFold
ROOT = __file__.rsplit("/", 2)[0]; DELTA, NS = 0.1, 200; PAIRS = [(0.015, 0.005), (0.02, 0.01)]; COL = {"collision": "no_at_fault_collisions", "departure": "drivable_area_compliance"}


def type_tables(P, c):
    """Copies of the scene table whose labels contain one failure type only. The plans behind the fallbacks are the same as in the main analysis (checked against the stored labels)."""
    d = PL.load_clean(); T, tr = c["T"], c["tr"]; npzs = sorted(glob.glob(f"{ROOT}/results/p14b/q*/gtrs_q*.npz")) + sorted(glob.glob(f"{ROOT}/results/p13a/dd_q*.npz")); tj = DV.traj_arrays(npzs, P, list(T.index))
    _, C = PL.planner_table(d, P); pos = {t: i for i, t in enumerate(T.index)}; C = C[C.token.isin(pos)]; cp, rk = C.token.map(pos).values, C["rank"].values; row = np.full((len(T), rk.max() + 1), -1); row[cp, rk] = np.arange(len(C)); X, y = C[PL.CAND_FEATS].values, C["cat"].values
    pick = np.zeros(len(T), int); itr, ite, lg = np.where(tr)[0], np.where(~tr)[0], T.log_name.values.astype(str)                     # candidate of F4, same models as build_cache.py (replicate 0)
    def put(a, b): m = R13.HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0).fit(X[np.isin(cp, a)], y[np.isin(cp, a)]); pick[b] = m.predict_proba(X[row[b].ravel()])[:, 1].reshape(len(b), -1).argmin(1)
    for a, b in GroupKFold(5).split(itr, itr, lg[tr]): put(itr[a], itr[b])
    put(itr, ite); at = lambda v: v[row[np.arange(len(T)), pick]]; assert np.array_equal(at(y), c["f4c"][0]), "F4 differs from the stored fallback"
    out = {}
    for n, k in COL.items():
        e = d.copy(); lab = (e["mode"] == "batch_nr").values; e["cat"] = np.where(lab, (e[k] == 0).values.astype(int), e["cat"].values); T2, C2 = PL.planner_table(e, P); T2 = T2.loc[T.index].copy(); C2 = C2[C2.token.isin(pos)]; assert (C2.token.values == C.token.values).all() and (C2["rank"].values == rk).all()
        T2["cat_F4_lowrisk"], T2["score_F4_lowrisk"] = at(C2["cat"].values), c["f4s"][0]; T2["cat_F6_rtclose"], T2["score_F6_rtclose"], T2["cat_F7_rtsafe"], T2["score_F7_rtsafe"] = DV.safe_fallbacks(e, P, T2, tj); out[n] = T2
    for m in ["chosen"] + R13.FB: assert np.array_equal(np.maximum(out["collision"][f"cat_{m}"].values, out["departure"][f"cat_{m}"].values), (T[f"cat_{m}"].values if m != "F4_lowrisk" else c["f4c"][0])), m
    return out


def main(P):
    c = pickle.load(open(f"{ROOT}/results/cache/clean_{P}.pkl", "rb")); T, tr, r = c["T"], c["tr"], c["r"][0]; ct = ~tr; T = T.assign(cat_F4_lowrisk=c["f4c"][0], score_F4_lowrisk=c["f4s"][0]); lg = T.log_name.values.astype(str)[ct]; logs = np.array(sorted(set(lg)))
    H = np.zeros((len(lg), len(logs))); H[np.arange(len(lg)), np.searchsorted(logs, lg)] = 1; nl = H.sum(0); MG = np.stack([np.isin(logs, np.random.default_rng(s).permutation(logs)[: len(logs) // 2]) for s in range(NS)], 1).astype(float); G = MG.sum(0); n = nl @ MG; nt = nl.sum() - n
    gt = np.concatenate([[-np.inf], np.quantile(r[tr], np.linspace(0, 1, 101)[1:-1]), [np.inf]]); fl = T.f_rt_chosen_cat.values; lam, L, S, I = R13.lam_matrices(T, r, fl, gt, R13.FB); u = len(lam) // 2 - 1; ck = next(i for i, (g, m, t) in enumerate(lam) if g == 1 and m == "F7_rtsafe" and t == np.inf)
    TT = type_tables(P, c); LT = {k: R13.lam_matrices(x, r, fl, gt, R13.FB)[1] for k, x in TT.items()}; assert np.array_equal(np.maximum(LT["collision"], LT["departure"]), L)
    g = lambda x: x[:, ct].astype(np.float64) @ H; LG, SG, IG = g(L), g(S), g(I); TG = {k: g(x) for k, x in LT.items()}; KS, KI = SG @ MG, IG @ MG; s_ = np.arange(NS); te = lambda A, j: (A.sum(1)[j] - (A[j] * MG.T).sum(1)) / nt
    def deff(k): h = k @ MG; q = h / n; V = (((k[:, None] - q * nl[:, None]) ** 2) * MG).sum(0); return np.maximum(1.0, V * G / (G - 1) / n ** 2 / np.maximum(q * (1 - q) / n, 1e-12))
    pv = lambda A, D, a: binom.cdf(np.ceil(np.round(A @ MG / D, 9)), np.floor(n / D)[None], a)
    def select(p, o, how):
        ok = p[o] <= DELTA; m = np.where(ok.all(0), len(o), ok.argmin(0)); j = np.full(NS, o[0])
        for s in range(NS):
            if m[s]: v = o[: m[s]]; sc, iv = -np.round(KS[v, s] / n[s], 9), KI[v, s]; j[s] = v[np.lexsort((iv, sc) if how == "score" else (sc, iv))[0]]
        return j, m > 0
    rates = lambda j: {**{k: float(te(x, j).mean()) for k, x in TG.items()}, "risk": float(te(LG, j).mean()), "interv": float(te(IG, j).mean()), "score": float(te(SG, j).mean())}
    y = {k: x.cat_chosen.values[ct] == 1 for k, x in TT.items()}; F = fl[ct] == 1; bad = y["collision"] | y["departure"]; one = {"departure": y["departure"], "collision_only": y["collision"] & ~y["departure"]}
    flag = {"flagged": float(F.mean()), **{f"detected_{k}": float(F[v].mean()) for k, v in one.items()}, "flagged_not_catastrophic": float((F & ~bad).mean())}
    res = {"flag": flag, "pool_rates": {k: {m: float(x[ct][f"cat_{m}"].mean()) for m in ["chosen"] + R13.FB} for k, x in TT.items()}, "by_type": {"none": rates(np.full(NS, u)), "check": rates(np.full(NS, ck))}, "joint": {}}
    o = np.argsort(L[:, tr].mean(1), kind="stable"); D0 = deff(LG[u]); rv = json.load(open(f"{ROOT}/results/p3/review_{P}.json")); E = []
    for a in (0.02, 0.03):
        for how in ("score", "min"): j, ok = select(pv(LG, D0, a), o, how); q = res["by_type"][f"{a}|{how}"] = rates(j); w = rv[str(a)][f"deff|{how}|complete"]; E += [abs(q[k] - w[k]) for k in ("risk", "interv")] + [abs(ok.mean() - w["valid"])]
    print("REPRO", max(E)); assert max(E) < 1e-9
    DT = {k: deff(x[u]) for k, x in TG.items()}
    for ac, ad in PAIRS:
        A = {"collision": ac, "departure": ad}; oj = np.argsort(np.maximum(LT["collision"][:, tr].mean(1) / ac, LT["departure"][:, tr].mean(1) / ad), kind="stable"); p = np.maximum(pv(TG["collision"], DT["collision"], ac), pv(TG["departure"], DT["departure"], ad)); q = {}
        def ev(j, ok): z = rates(j); z["accepted"] = float(ok.mean()); z.update({f"viol_{k}": float((te(TG[k], j) > a).mean()) for k, a in A.items()}); z["viol_any"] = float(np.any([te(TG[k], j) > a for k, a in A.items()], 0).mean()); z["viol_any_and_accepted"] = float((ok & np.any([te(TG[k], j) > a for k, a in A.items()], 0)).mean()); return z
        q["none"] = ev(np.full(NS, u), np.zeros(NS, bool)); q["check"] = ev(np.full(NS, ck), p[ck] <= DELTA)
        for how in ("score", "min"): q[how] = ev(*select(p, oj, how))
        res["joint"][f"{ac}|{ad}"] = q
    json.dump(res, open(f"{ROOT}/results/p3/types_{P}.json", "w"), indent=1); f = lambda z: {k: round(100 * v, 2) for k, v in z.items()}
    print("TYPES_OK", P, "flag", f(flag)); [print("  ", k, f(v)) for k, v in res["by_type"].items()]; [print("  ", k, m, f(v)) for k, x in res["joint"].items() for m, v in x.items()]


if __name__ == "__main__": main(sys.argv[1])
