"""Development of the revised supervisor on the TRAINING POOL ONLY (log 2026-12-22, revision plan).
Out-of-fold (5-fold, log-grouped) risk and candidate models give predictions for every training scene.
Internal repeated splits of the 41 training logs into thirds: ORDER (orders the lambda grid), CAL (fixed-sequence
tests), TEST (evaluation). Variants:
  frozen   : rule r>=t, fallbacks F1..F5, order from always-fallback upwards, Bonferroni over fallbacks (as 3.12)
  revised  : rules {r>=t, rt_flag OR r>=t} x fallbacks {F1..F4, F6, F7}, single fixed sequence ordered by estimated risk
             on ORDER; default if nothing is valid = lowest-risk lambda on ORDER
New fallbacks: F6 = passing candidate (run-time check) closest to the chosen plan, else braking along the chosen path;
               F7 = PDM-Closed if it passes the check, else F6."""
import sys, json, glob
import numpy as np, pandas as pd
from scipy.stats import binom
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pipeline as PL, run_rq as RR

ROOT = __file__.rsplit("/", 2)[0]
ALPHAS, DELTA, N_REP, K = [0.01, 0.02, 0.03], 0.1, 100, 20
HGB = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)


def safe_fallbacks(d, P, T, cand_npz_traj):
    """F6/F7 labels for planner P using the run-time check of every candidate in the batch."""
    W = PL.wide_both(d, P).loc[T.index]
    cands = [f"{P}_cand_{k:02d}" for k in range(K) if f"rt_cat|{P}_cand_{k:02d}" in W]
    ok = np.stack([(W[f"rt_cat|{c}"] == 0).values for c in cands], 1)
    lc = np.stack([W[f"lab_cat|{c}"].values for c in cands], 1); ls = np.stack([W[f"lab_pdm_score|{c}"].values for c in cands], 1)
    chosen, cand = cand_npz_traj
    dist = np.stack([np.linalg.norm(cand[:, k, -1, :2] - chosen[:, -1, :2], axis=1) for k in range(len(cands))], 1)
    dist = np.where(ok, dist, np.inf); has = ok.any(1); j = dist.argmin(1); idx = np.arange(len(T))
    f6c = np.where(has, lc[idx, j], T["cat_F2_brake_chosen"].values); f6s = np.where(has, ls[idx, j], T["score_F2_brake_chosen"].values)
    pdm_ok = (W["rt_cat|pdm_closed"] == 0).values
    f7c = np.where(pdm_ok, T["cat_F1_pdm"].values, f6c); f7s = np.where(pdm_ok, T["score_F1_pdm"].values, f6s)
    return f6c, f6s, f7c, f7s


def traj_arrays(npzs, P, tokens):
    tok2 = {}
    for f in npzs:
        z = np.load(f)                                                     # decompress each needed array ONCE
        if P == "dd" and "all_traj" in z.files:
            tt, tr, ct = z["token"].astype(str), z["traj"], z["all_traj"]
        elif f"{P}__token" in z.files:
            ck = f"{P}__all_traj" if P == "dd" else f"{P}__cand_traj"
            tt, tr, ct = z[f"{P}__token"].astype(str), z[f"{P}__traj"], z[ck]
        else:
            continue
        for i, t in enumerate(tt): tok2[t] = (tr[i].copy(), ct[i].copy())
    ch = np.stack([tok2[t][0] for t in tokens]); ca = np.stack([tok2[t][1] for t in tokens])
    return ch, ca


def fixed_sequence(order_risk_idx, L_cal, n, alpha, level):
    valid = []
    for j in order_risk_idx:
        k = L_cal[j]; p = binom.cdf(int(np.ceil(k)), n, alpha)
        if p <= level: valid.append(j)
        else: break
    return valid


def evaluate(T, r, rtflag, groups, rng_seed, alpha, fb_names):
    logs = np.array(sorted(set(groups))); rng = np.random.default_rng(rng_seed); perm = rng.permutation(logs)
    thirds = np.array_split(perm, 3); io, ic, it = [np.isin(groups, x) for x in thirds]
    lp, sp = T.cat_chosen.values, T.score_chosen.values
    out = {}
    qs = np.quantile(r[io], np.linspace(0, 1, 101)[1:-1]); grid_t = np.concatenate([[-np.inf], qs, [np.inf]])
    # ---- frozen design (3.12): r>=t, fallbacks F1..F5, sequence from always-fallback upwards, Bonferroni over fallbacks
    best = None
    frozen_fb = [m for m in ["F1_pdm", "F2_brake_chosen", "F3_brake_pdm", "F4_lowrisk", "F5_rtbest"] if f"cat_{m}" in T]
    for m in frozen_fb:
        lf = T[f"cat_{m}"].values; sf = T[f"score_{m}"].values
        for t in grid_t:
            iv = r[ic] >= t; L = np.where(iv, lf[ic], lp[ic]).sum()
            if binom.cdf(int(L), ic.sum(), alpha) <= DELTA / len(frozen_fb):
                e = np.where(iv, sf[ic], sp[ic]).mean()
                if best is None or e > best[0]: best = (e, m, t)
            else: break
    if best: m, t = best[1], best[2]
    else: m, t = "F5_rtbest", -np.inf
    iv = r[it] >= t; out["frozen"] = (np.where(iv, T[f"cat_{m}"].values[it], lp[it]).mean(), iv.mean(), np.where(iv, T[f"score_{m}"].values[it], sp[it]).mean(), best is not None)
    # ---- revised: gates x fallbacks, single fixed sequence ordered by ORDER-third risk
    lam = [(g, m, t) for g in (0, 1) for m in fb_names for t in grid_t]
    def exec_loss(idx, g, m, t):
        iv = (r[idx] >= t) | ((rtflag[idx] == 1) if g == 1 else False)
        return np.where(iv, T[f"cat_{m}"].values[idx], lp[idx]), iv, np.where(iv, T[f"score_{m}"].values[idx], sp[idx])
    risk_o = np.array([exec_loss(io, g, m, t)[0].mean() for g, m, t in lam])
    order = np.argsort(risk_o, kind="stable")
    Lc = np.array([exec_loss(ic, g, m, t)[0].sum() for g, m, t in lam])
    valid = fixed_sequence(order, Lc, int(ic.sum()), alpha, DELTA)
    if valid:
        ec = {j: exec_loss(ic, *lam[j])[2].mean() for j in valid}; jbest = max(valid, key=lambda j: ec[j])
    else:
        jbest = order[0]
    L, iv, S = exec_loss(it, *lam[jbest]); out["revised"] = (L.mean(), iv.mean(), S.mean(), bool(valid))
    # ---- uncalibrated run-time rule with F7 (reference)
    for name, m in (("rt_rule_F5", "F5_rtbest"), ("rt_rule_F7", "F7_rtsafe")):
        if f"cat_{m}" in T:
            f = rtflag[it] == 1; out[name] = (np.where(f, T[f"cat_{m}"].values[it], lp[it]).mean(), f.mean(), np.where(f, T[f"score_{m}"].values[it], sp[it]).mean(), True)
    out["none"] = (lp[it].mean(), 0.0, sp[it].mean(), True)
    out["_chosen"] = lam[jbest]
    return out


def main():
    part = json.load(open(f"{ROOT}/results/splits/log_partition.json")); train_logs = set(part["train_logs"])
    d = PL.load_clean()
    npzs = sorted(glob.glob(f"{ROOT}/results/p14b/q*/gtrs_q*.npz")) + sorted(glob.glob(f"{ROOT}/results/p13a/dd_q*.npz"))
    res = {}
    for P in PL.PLANNERS:
        T, C = PL.planner_table(d, P); T = T.join(RR.planner_features(npzs, P), how="left")
        T = T[T.log_name.isin(train_logs)]; C = C[C.token.isin(T.index)]
        g = T.log_name.values; feats = [c for c in T.columns if c.startswith("f_")]; X = T[feats].fillna(-1).values; y = T.cat_chosen.values.astype(int)
        r = np.zeros(len(T)); f4c = np.zeros(len(T)); f4s = np.zeros(len(T))
        tok_idx = {t: i for i, t in enumerate(T.index)}
        for tr, te in GroupKFold(5).split(X, y, g):                       # out-of-fold risk and candidate models
            r[te] = HGB().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            trt, tet = set(T.index[tr]), set(T.index[te])
            cm = PL.fit_candidate_model(C, trt); Ct = C[C.token.isin(tet)]
            p = cm.predict_proba(Ct[PL.CAND_FEATS].values)[:, 1]
            best = Ct.assign(pr=p).sort_values(["token", "pr"]).drop_duplicates("token")
            for t, c, s_ in zip(best.token, best.cat, best.score): f4c[tok_idx[t]] = c; f4s[tok_idx[t]] = s_
        T = T.copy(); T["cat_F4_lowrisk"] = f4c; T["score_F4_lowrisk"] = f4s
        ch, ca = traj_arrays(npzs, P, list(T.index))
        f6c, f6s, f7c, f7s = safe_fallbacks(d, P, T, (ch, ca))
        T["cat_F6_rtclose"], T["score_F6_rtclose"], T["cat_F7_rtsafe"], T["score_F7_rtsafe"] = f6c, f6s, f7c, f7s
        rtflag = T.f_rt_chosen_cat.values
        fb_names = [m for m in ["F1_pdm", "F2_brake_chosen", "F3_brake_pdm", "F4_lowrisk", "F6_rtclose", "F7_rtsafe"] if f"cat_{m}" in T]
        R = {"n": int(len(T)), "base": float(y.mean()), "fallback_rates": {m: float(T[f"cat_{m}"].mean()) for m in fb_names + ["F5_rtbest"] if f"cat_{m}" in T}}
        for a in ALPHAS:
            runs = [evaluate(T, r, rtflag, g, s, a, fb_names) for s in range(N_REP)]
            R[a] = {k: {"risk": float(np.mean([x[k][0] for x in runs])), "viol": float(np.mean([x[k][0] > a for x in runs])),
                        "interv": float(np.mean([x[k][1] for x in runs])), "score": float(np.mean([x[k][2] for x in runs])),
                        "valid": float(np.mean([x[k][3] for x in runs]))} for k in runs[0] if not k.startswith("_")}
            R[a]["chosen_rules"] = pd.Series([f"g{x['_chosen'][0]}|{x['_chosen'][1]}" for x in runs]).value_counts().to_dict()
        res[P] = R; print(P, json.dumps({k: v for k, v in R.items() if k in ("n", "base", "fallback_rates")}))
        for a in ALPHAS:
            print("  a", a, {k: (round(v["risk"], 4), round(v["viol"], 2), round(v["interv"], 3), round(v["score"], 4), round(v["valid"], 2)) for k, v in R[a].items() if k != "chosen_rules"}, R[a]["chosen_rules"])
    json.dump(res, open(f"{ROOT}/results/p24/dev_revision_trainpool.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
