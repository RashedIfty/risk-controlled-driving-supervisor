"""Evaluation of the revised supervisor (Section 3.13, post-hoc revision) on the calibration+test pool, once.
Output: results/p3/rq2_revised.json"""
import sys, json, glob
import numpy as np, pandas as pd
from scipy.stats import binom
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pipeline as PL, run_rq as RR, dev_revision as DV

ROOT = __file__.rsplit("/", 2)[0]
DELTA, N_SPLITS = 0.1, 200
FB = ["F1_pdm", "F2_brake_chosen", "F3_brake_pdm", "F4_lowrisk", "F6_rtclose", "F7_rtsafe"]
HGB = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)


def lam_matrices(T, r, rtflag, grid_t, fbs):
    """Loss, score and intervention of every lambda on every scene (lambda x scene)."""
    lp, sp = T.cat_chosen.values.astype(np.int8), T.score_chosen.values.astype(np.float32)
    lam, Ls, Ss, Is = [], [], [], []
    for g in (0, 1):
        for m in fbs:
            lf, sf = T[f"cat_{m}"].values.astype(np.int8), T[f"score_{m}"].values.astype(np.float32)
            for t in grid_t:
                iv = (r >= t) | ((rtflag == 1) if g == 1 else False)
                lam.append((g, m, float(t))); Is.append(iv); Ls.append(np.where(iv, lf, lp)); Ss.append(np.where(iv, sf, sp))
    return lam, np.array(Ls, np.int8), np.array(Ss, np.float32), np.array(Is, bool)


def ltt_select(order, L, S, I, cal, alpha, delta):
    n = int(cal.sum()); k = L[:, cal].sum(1)
    valid = []
    for j in order:
        if binom.cdf(int(k[j]), n, alpha) <= delta: valid.append(j)
        else: break
    if not valid: return order[0], False
    sc = S[valid][:, cal].mean(1); iv = I[valid][:, cal].mean(1)
    best = max(range(len(valid)), key=lambda q: (sc[q], -iv[q]))
    return valid[best], True


def main():
    part = json.load(open(f"{ROOT}/results/splits/log_partition.json")); train_logs, ct_logs = set(part["train_logs"]), set(part["caltest_logs"])
    d = PL.load_clean()
    npzs = sorted(glob.glob(f"{ROOT}/results/p14b/q*/gtrs_q*.npz")) + sorted(glob.glob(f"{ROOT}/results/p13a/dd_q*.npz"))
    res = {}
    for P in PL.PLANNERS:
        T, C = PL.planner_table(d, P); T = T.join(RR.planner_features(npzs, P), how="left")
        tr = T.log_name.isin(train_logs).values; ct = T.log_name.isin(ct_logs).values
        feats = [c for c in T.columns if c.startswith("f_")]; X = T[feats].fillna(-1).values; y = T.cat_chosen.values.astype(int)
        # out-of-fold risk and F4 on the training pool (for the order), full-training-pool models for the cal/test pool
        r = np.zeros(len(T)); f4c = np.zeros(len(T)); f4s = np.zeros(len(T)); pos = {t: i for i, t in enumerate(T.index)}
        def put_f4(model, toks):
            Ct = C[C.token.isin(toks)]; p = model.predict_proba(Ct[PL.CAND_FEATS].values)[:, 1]
            b = Ct.assign(pr=p).sort_values(["token", "pr"]).drop_duplicates("token")
            for t, c, s_ in zip(b.token, b.cat, b.score): f4c[pos[t]] = c; f4s[pos[t]] = s_
        Ttr = T[tr]; gtr = Ttr.log_name.values; itr = np.where(tr)[0]
        for a_, b_ in GroupKFold(5).split(X[tr], y[tr], gtr):
            r[itr[b_]] = HGB().fit(X[itr[a_]], y[itr[a_]]).predict_proba(X[itr[b_]])[:, 1]
            put_f4(PL.fit_candidate_model(C, set(T.index[itr[a_]])), set(T.index[itr[b_]]))
        r[ct] = HGB().fit(X[tr], y[tr]).predict_proba(X[ct])[:, 1]
        put_f4(PL.fit_candidate_model(C, set(T.index[tr])), set(T.index[ct]))
        T = T.copy(); T["cat_F4_lowrisk"], T["score_F4_lowrisk"] = f4c, f4s
        ch, ca = DV.traj_arrays(npzs, P, list(T.index))
        T["cat_F6_rtclose"], T["score_F6_rtclose"], T["cat_F7_rtsafe"], T["score_F7_rtsafe"] = DV.safe_fallbacks(d, P, T, (ch, ca))
        rtflag = T.f_rt_chosen_cat.values; own = RR.own_risk(T)
        R = {"n_caltest": int(ct.sum()), "base_caltest": float(y[ct].mean()), "fallback_rates_caltest": {m: float(T.loc[ct, f"cat_{m}"].mean()) for m in FB + ["F5_rtbest"]}}
        base = R["base_caltest"]; alphas = [0.01, 0.02, 0.03] + ([round(f * base, 5) for f in (0.25, 0.5, 0.75)] if base < 0.02 else [])
        R["alphas_used"] = alphas
        variants = {}
        for vname, score in (("ours", r), ("own_score", own)):
            grid_t = np.concatenate([[-np.inf], np.quantile(score[tr], np.linspace(0, 1, 101)[1:-1]), [np.inf]])
            lam, L, S, I = lam_matrices(T, score, rtflag, grid_t, FB)
            order = np.argsort(L[:, tr].mean(1), kind="stable")             # order fixed on the training pool
            variants[vname] = (lam, L[:, ct], S[:, ct], I[:, ct], order)
        Tc = T[ct]; logs = np.array(sorted(Tc.log_name.unique())); lp, sp = Tc.cat_chosen.values, Tc.score_chosen.values
        for a in alphas:
            agg = {k: [] for k in ["ours", "own_score", "plugin", "rt_rule_F5", "rt_rule_F6", "rt_rule_F7", "none"]}
            for s in range(N_SPLITS):
                rng = np.random.default_rng(s); cal_logs = set(rng.permutation(logs)[: len(logs) // 2])
                ic = Tc.log_name.isin(cal_logs).values; it = ~ic
                for vname in ("ours", "own_score"):
                    lam, L, S, I, order = variants[vname]
                    j, ok = ltt_select(order, L, S, I, ic, a, DELTA)
                    agg[vname].append((L[j, it].mean(), I[j, it].mean(), S[j, it].mean(), ok, f"g{lam[j][0]}|{lam[j][1]}"))
                lam, L, S, I, _ = variants["ours"]
                er = L[:, ic].mean(1); okp = np.where(er <= a)[0]
                j = okp[np.argmax(S[okp][:, ic].mean(1))] if len(okp) else int(np.argmin(er))
                agg["plugin"].append((L[j, it].mean(), I[j, it].mean(), S[j, it].mean(), len(okp) > 0, f"g{lam[j][0]}|{lam[j][1]}"))
                f = rtflag[ct][it] == 1
                for m, key in (("F5_rtbest", "rt_rule_F5"), ("F6_rtclose", "rt_rule_F6"), ("F7_rtsafe", "rt_rule_F7")):
                    lf, sf = Tc[f"cat_{m}"].values[it], Tc[f"score_{m}"].values[it]
                    agg[key].append((np.where(f, lf, lp[it]).mean(), f.mean(), np.where(f, sf, sp[it]).mean(), True, m))
                agg["none"].append((lp[it].mean(), 0.0, sp[it].mean(), True, "none"))
            R[str(a)] = {k: {"risk_mean": float(np.mean([x[0] for x in v])), "violation_freq": float(np.mean([x[0] > a for x in v])),
                             "interv_mean": float(np.mean([x[1] for x in v])), "score_mean": float(np.mean([x[2] for x in v])),
                             "frac_valid": float(np.mean([x[3] for x in v])), "rules": pd.Series([x[4] for x in v]).value_counts().head(5).to_dict(),
                             "per_split_risk": [float(x[0]) for x in v], "per_split_score": [float(x[2]) for x in v], "per_split_interv": [float(x[1]) for x in v]}
                         for k, v in agg.items()}
        res[P] = R
        print(P, "base", round(base, 4), {a: {k: (round(R[str(a)][k]["risk_mean"], 4), round(R[str(a)][k]["violation_freq"], 3), round(R[str(a)][k]["interv_mean"], 3),
                                                 round(R[str(a)][k]["score_mean"], 4), round(R[str(a)][k]["frac_valid"], 2)) for k in R[str(a)]} for a in alphas}, flush=True)
    json.dump(res, open(f"{ROOT}/results/p3/rq2_revised.json", "w"), indent=1)


if __name__ == "__main__":
    main()
