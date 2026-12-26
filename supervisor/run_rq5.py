"""RQ5 ablations of the revised supervisor (3.13) on the calibration+test pool, alpha = 2% and 3%, 200 log-level splits.
Variants: full | no run-time features in the risk model | no g1 gate (g0 only) | g1 only | each single fallback |
risk model without the planner's own features. Output: results/p3/rq5_ablation.json"""
import os, sys, json, glob
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pipeline as PL, run_rq as RR, run_rq13 as R13, dev_revision as DV

ROOT = __file__.rsplit("/", 2)[0]
CLUSTER = os.environ.get('CLUSTER') == '1'      # correlation-aware test (3.14) with both selections; output rq5_ablation_cluster.json
HGB = R13.HGB; ALPHAS = [0.02, 0.03]; N_SPLITS = 200


def risk_scores(T, feats, tr, ct):
    X = T[feats].fillna(-1).values; y = T.cat_chosen.values.astype(int); r = np.zeros(len(T)); itr = np.where(tr)[0]
    for a_, b_ in GroupKFold(5).split(X[tr], y[tr], T.log_name.values[tr]):
        r[itr[b_]] = HGB().fit(X[itr[a_]], y[itr[a_]]).predict_proba(X[itr[b_]])[:, 1]
    r[ct] = HGB().fit(X[tr], y[tr]).predict_proba(X[ct])[:, 1]
    return r


def run_variant(T, r, rtflag, tr, ct, fbs, gates, alphas):
    grid_t = np.concatenate([[-np.inf], np.quantile(r[tr], np.linspace(0, 1, 101)[1:-1]), [np.inf]])
    lam, L, S, I = R13.lam_matrices(T, r, rtflag, grid_t, fbs)
    keep = [i for i, l in enumerate(lam) if l[0] in gates]; lam = [lam[i] for i in keep]; L, S, I = L[keep], S[keep], I[keep]
    order = np.argsort(L[:, tr].mean(1), kind="stable"); L, S, I = L[:, ct], S[:, ct], I[:, ct]
    Tc = T[ct]; logs = np.array(sorted(Tc.log_name.unique())); out = {}
    for a in alphas:
        rows = []
        for s in range(N_SPLITS):
            rng = np.random.default_rng(s); ic = Tc.log_name.isin(set(rng.permutation(logs)[: len(logs) // 2])).values; it = ~ic
            j, ok = R13.ltt_select(order, L, S, I, ic, a, R13.DELTA); rows.append((L[j, it].mean(), I[j, it].mean(), S[j, it].mean(), ok))
        out[str(a)] = {"risk": float(np.mean([x[0] for x in rows])), "viol": float(np.mean([x[0] > a for x in rows])),
                       "interv": float(np.mean([x[1] for x in rows])), "score": float(np.mean([x[2] for x in rows])), "valid": float(np.mean([x[3] for x in rows]))}
    return out


def run_cluster_variant(T, r, rtflag, tr, ct, fbs, gates, alphas):
    """As run_variant with the correlation-aware test of 3.14 and both selections among the accepted rules."""
    from scipy.stats import binom
    grid_t = np.concatenate([[-np.inf], np.quantile(r[tr], np.linspace(0, 1, 101)[1:-1]), [np.inf]]); lam, L, S, I = R13.lam_matrices(T, r, rtflag, grid_t, fbs); keep = [i for i, l in enumerate(lam) if l[0] in gates]; L, S, I = L[keep], S[keep], I[keep]
    o = np.argsort(L[:, tr].mean(1), kind="stable"); lg = T.log_name.values.astype(str)[ct]; logs = np.array(sorted(set(lg))); H = np.zeros((len(lg), len(logs))); H[np.arange(len(lg)), np.searchsorted(logs, lg)] = 1; nl = H.sum(0)
    LG, SG, IG = (x[:, ct].astype(np.float64) @ H for x in (L, S, I)); MG = np.stack([np.isin(logs, np.random.default_rng(s).permutation(logs)[: len(logs) // 2]) for s in range(N_SPLITS)], 1).astype(float); n = nl @ MG; nt = nl.sum() - n; G = MG.sum(0)
    c0 = T.cat_chosen.values[ct].astype(float) @ H; ru = (c0 @ MG) / n; V = (c0 ** 2) @ MG - 2 * ru * ((c0 * nl) @ MG) + ru ** 2 * ((nl ** 2) @ MG); D = np.maximum(1, V * G / (G - 1) / n ** 2 / (ru * (1 - ru) / n)); K, KS, KI = LG @ MG, SG @ MG, IG @ MG; s_ = np.arange(N_SPLITS); out = {}
    for a in alphas:
        ok = binom.cdf(np.ceil(K / D), np.floor(n / D)[None], a)[o] <= R13.DELTA; m = np.where(ok.all(0), len(o), ok.argmin(0)); out[str(a)] = {}
        for how in ("score", "min"):
            j = np.full(N_SPLITS, o[0])
            for s in range(N_SPLITS):
                if m[s]: v = o[: m[s]]; sc, iv = -np.round(KS[v, s] / n[s], 9), KI[v, s]; j[s] = v[np.lexsort((iv, sc) if how == "score" else (sc, iv))[0]]
            f = lambda A, KA: (A.sum(1)[j] - KA[j, s_]) / nt; rk = f(LG, K); over = rk > a; out[str(a)][how] = {"valid": float((m > 0).mean()), "risk": float(rk.mean()), "viol": float(over.mean()), "viol_accepted": float((over & (m > 0)).mean()), "interv": float(f(IG, KI).mean()), "score": float(f(SG, KS).mean())}
    return out


def main():
    part = json.load(open(f"{ROOT}/results/splits/log_partition.json")); trl, ctl = set(part["train_logs"]), set(part["caltest_logs"])
    d = PL.load_clean()
    npzs = sorted(glob.glob(f"{ROOT}/results/p14b/q*/gtrs_q*.npz")) + sorted(glob.glob(f"{ROOT}/results/p13a/dd_q*.npz"))
    res = {}; run_variant = run_cluster_variant if CLUSTER else globals()['run_variant']
    for P in PL.PLANNERS:
        T, C = PL.planner_table(d, P); T = T.join(RR.planner_features(npzs, P), how="left")
        tr = T.log_name.isin(trl).values; ct = T.log_name.isin(ctl).values
        # F4 (out-of-fold on the training pool, full model on cal/test) and F6/F7, as in run_rq13
        pos = {t: i for i, t in enumerate(T.index)}; f4c = np.zeros(len(T)); f4s = np.zeros(len(T)); itr = np.where(tr)[0]
        def put(model, toks):
            Ct = C[C.token.isin(toks)]; p = model.predict_proba(Ct[PL.CAND_FEATS].values)[:, 1]
            b = Ct.assign(pr=p).sort_values(["token", "pr"]).drop_duplicates("token")
            for t, c_, s_ in zip(b.token, b.cat, b.score): f4c[pos[t]] = c_; f4s[pos[t]] = s_
        for a_, b_ in GroupKFold(5).split(itr, itr, T.log_name.values[tr]):
            put(PL.fit_candidate_model(C, set(T.index[itr[a_]])), set(T.index[itr[b_]]))
        put(PL.fit_candidate_model(C, set(T.index[tr])), set(T.index[ct]))
        T = T.copy(); T["cat_F4_lowrisk"], T["score_F4_lowrisk"] = f4c, f4s
        ch, ca = DV.traj_arrays(npzs, P, list(T.index))
        T["cat_F6_rtclose"], T["score_F6_rtclose"], T["cat_F7_rtsafe"], T["score_F7_rtsafe"] = DV.safe_fallbacks(d, P, T, (ch, ca))
        rtflag = T.f_rt_chosen_cat.values
        allf = [c for c in T.columns if c.startswith("f_")]
        feat_sets = {"full": allf, "no_rt_features": [c for c in allf if not c.startswith("f_rt_")], "no_own_features": [c for c in allf if not c.startswith("f_own_")]}
        R = {}
        rs = {k: risk_scores(T, v, tr, ct) for k, v in feat_sets.items() if v}
        R["full"] = run_variant(T, rs["full"], rtflag, tr, ct, R13.FB, (0, 1), ALPHAS)
        if "no_rt_features" in rs: R["no_rt_features"] = run_variant(T, rs["no_rt_features"], rtflag, tr, ct, R13.FB, (0, 1), ALPHAS)
        R["no_own_features"] = run_variant(T, rs["no_own_features"], rtflag, tr, ct, R13.FB, (0, 1), ALPHAS)
        R["gate_g0_only"] = run_variant(T, rs["full"], rtflag, tr, ct, R13.FB, (0,), ALPHAS)
        R["gate_g1_only"] = run_variant(T, rs["full"], rtflag, tr, ct, R13.FB, (1,), ALPHAS)
        for m in R13.FB: R[f"only_{m}"] = run_variant(T, rs["full"], rtflag, tr, ct, [m], (0, 1), ALPHAS)
        res[P] = R
        if CLUSTER: print(P, {k: {a: {h: (round(x['valid'], 3), round(x['viol'], 3), round(x['interv'], 3)) for h, x in w.items()} for a, w in v.items()} for k, v in R.items()}, flush=True); continue
        print(P, {k: {a: (round(v[a]["risk"], 4), round(v[a]["viol"], 3), round(v[a]["interv"], 3), round(v[a]["score"], 4), round(v[a]["valid"], 2)) for a in v} for k, v in R.items()}, flush=True)
    json.dump(res, open(f"{ROOT}/results/p3/rq5_ablation{'_cluster' if CLUSTER else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
