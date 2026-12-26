"""RQ1/RQ2 harness (Section 3.12): risk model on the training pool, LTT on 200 log-level splits of the
calibration+test pool, baselines. Usage: python run_rq.py <scores csv glob> <planner-npz glob> <out json> [--smoke]"""
import sys, json, glob
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pipeline as PL, ltt

ROOT = __file__.rsplit("/", 2)[0]
ALPHAS, DELTA, N_SPLITS = [0.01, 0.02, 0.03], 0.1, 200
FALLBACKS = ["F1_pdm", "F2_brake_chosen", "F3_brake_pdm", "F4_lowrisk", "F5_rtbest"]


def planner_features(npz_paths, P):
    """Planner-specific output features (own confidence etc.), indexed by token."""
    rows = []
    for f in npz_paths:
        z = np.load(f); base = f.rsplit("/", 1)[-1]
        if "cand_score" in z.files and base.startswith(P + "_c"):            # per-planner per-chunk file (P1-3b output)
            z = {f"{P}__{k}": z[k] for k in z.files}
        elif "cand_score" in z.files or (P != "dd" and "all_scores" in z.files):
            continue
        if P == "dd" and "all_scores" not in z and "dd__all_scores" in z:      # merged shift/score files
            z = {"all_scores": z["dd__all_scores"], "token": z["dd__token"]}
        if P == "dd" and "all_scores" in z:
            s = z["all_scores"]; e = np.exp(s - s.max(1, keepdims=True)); p = e / e.sum(1, keepdims=True); ps = np.sort(p, 1)
            rows.append(pd.DataFrame({"token": z["token"].astype(str), "f_own_top": ps[:, -1], "f_own_margin": ps[:, -1] - ps[:, -2],
                                      "f_own_entropy": -(p * np.log(p + 1e-12)).sum(1)}))
        elif f"{P}__cand_score" in z:
            sc = z[f"{P}__cand_score"]; sub = z[f"{P}__cand_sub"]
            rows.append(pd.DataFrame({"token": z[f"{P}__token"].astype(str), "f_own_top": sc[:, 0], "f_own_margin": sc[:, 0] - sc[:, 1],
                                      "f_own_entropy": z[f"{P}__imi_entropy"], "f_own_nc": sub[:, 0, 0], "f_own_dac": sub[:, 0, 1],
                                      "f_own_ttc": sub[:, 0, 2]}))
    return pd.concat(rows).drop_duplicates("token").set_index("token") if rows else pd.DataFrame()


def own_risk(T):
    """Baseline risk score from the planner's own confidence (higher = riskier)."""
    if "f_own_dac" in T: return -(T["f_own_nc"] + T["f_own_dac"]).fillna(0).values   # GTRS family: predicted log NC + log DAC
    if "f_own_top" in T: return -T["f_own_top"].fillna(0).values
    return np.zeros(len(T))                                                          # GTRS-DP has no scores: no own-score baseline


def run(scores_glob, npz_glob, out, smoke=False):
    part = json.load(open(f"{ROOT}/results/splits/log_partition.json"))
    train_logs, ct_logs = set(part["train_logs"]), sorted(part["caltest_logs"])
    d = PL.load_scores(sorted(glob.glob(scores_glob))) if smoke else PL.load_clean(); npzs = sorted(f for g in npz_glob.split(",") for f in glob.glob(g))
    res = {}
    for P in PL.PLANNERS:
        T, C = PL.planner_table(d, P)
        if not len(T): continue
        T = T.join(planner_features(npzs, P), how="left")
        tr = T.log_name.isin(train_logs); ct = T.log_name.isin(ct_logs)
        if smoke: tr = pd.Series(np.arange(len(T)) % 3 == 0, index=T.index); ct = ~tr        # code-path test only
        T = PL.add_F4(T, C, PL.fit_candidate_model(C, set(T.index[tr])))
        feats = [c for c in T.columns if c.startswith("f_")]
        X = T[feats].fillna(-1).values; y = T.cat_chosen.values.astype(int)
        risk_model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0).fit(X[tr], y[tr])
        r = risk_model.predict_proba(X)[:, 1]
        own = own_risk(T)
        FB = [m for m in FALLBACKS if f"cat_{m}" in T]
        R = {"fallbacks_used": FB, "n_train": int(tr.sum()), "n_caltest": int(ct.sum()), "base_rate_caltest": float(y[ct].mean()),
             "fallback_rates_caltest": {m: float(T.loc[ct, f"cat_{m}"].mean()) for m in FB},
             "auroc_risk": float(roc_auc_score(y[ct], r[ct])) if 0 < y[ct].sum() < ct.sum() else None,
             "aupr_risk": float(average_precision_score(y[ct], r[ct])) if y[ct].sum() else None,
             "auroc_own": float(roc_auc_score(y[ct], own[ct])) if 0 < y[ct].sum() < ct.sum() else None, "alphas": {}}
        Tc = T[ct]; rc = r[ct.values]; oc = own[ct.values]; logs = np.array(sorted(Tc.log_name.unique()))
        base = float(Tc.cat_chosen.mean())
        alphas = list(ALPHAS) + ([round(f * base, 5) for f in (0.25, 0.5, 0.75)] if base < 0.02 else [])   # relative grid (log 12-22)
        R["alphas_used"] = alphas
        for a in alphas:
            agg = {k: [] for k in ["ours", "own_score", "rt_rule", "plugin"]}
            for s in range(2 if smoke else N_SPLITS):
                rng = np.random.default_rng(s); cal_logs = set(rng.permutation(logs)[: len(logs) // 2])
                ic = Tc.log_name.isin(cal_logs).values; it = ~ic
                fb = {m: Tc[f"cat_{m}"].values for m in FB}; fs = {m: Tc[f"score_{m}"].values for m in FB}
                lp, sp = Tc.cat_chosen.values, Tc.score_chosen.values
                for name, score in [("ours", rc), ("own_score", oc)]:
                    cal = ltt.calibrate(score[ic], lp[ic], {m: v[ic] for m, v in fb.items()}, sp[ic], {m: v[ic] for m, v in fs.items()}, a, DELTA)
                    sel = cal["selected"] or {"m": "F5_rtbest", "t": -np.inf}                     # no valid lambda: always fall back
                    ev = ltt.apply(sel, score[it], lp[it], {m: v[it] for m, v in fb.items()}, sp[it], {m: v[it] for m, v in fs.items()})
                    agg[name].append({**ev, "valid": cal["selected"] is not None})
                # run-time rule without calibration: fall back to F5 whenever the check flags the chosen plan
                flag = Tc.f_rt_chosen_cat.values[it] == 1
                L = np.where(flag, fb["F5_rtbest"][it], lp[it]); S = np.where(flag, fs["F5_rtbest"][it], sp[it])
                agg["rt_rule"].append({"risk": float(L.mean()), "interv": float(flag.mean()), "epdms": float(S.mean())})
                # plug-in threshold on the calibration half (no statistical test), best fallback by calibration score
                best = None
                for m in FB:
                    for t in ltt.threshold_grid(rc[ic]):
                        Lc, iv = ltt.executed_loss(rc[ic], t, lp[ic], fb[m][ic])
                        if Lc.mean() <= a:
                            e = float(np.where(iv, fs[m][ic], sp[ic]).mean())
                            if best is None or e > best[0]: best = (e, m, t)
                sel = {"m": best[1], "t": best[2]} if best else {"m": "F5_rtbest", "t": -np.inf}
                agg["plugin"].append(ltt.apply(sel, rc[it], lp[it], {m: v[it] for m, v in fb.items()}, sp[it], {m: v[it] for m, v in fs.items()}))
            R["alphas"][a] = {k: {"risk_mean": float(np.mean([x["risk"] for x in v])), "violation_freq": float(np.mean([x["risk"] > a for x in v])),
                                  "interv_mean": float(np.mean([x["interv"] for x in v])), "epdms_mean": float(np.mean([x["epdms"] for x in v])),
                                  **({"frac_valid": float(np.mean([x["valid"] for x in v]))} if "valid" in v[0] else {}),
                                  **({"fallback_counts": pd.Series([x["m"] for x in v]).value_counts().to_dict()} if "m" in v[0] else {})}
                              for k, v in agg.items()}
            R["alphas"][a]["no_supervisor"] = {"risk_mean": float(Tc.cat_chosen.mean()), "epdms_mean": float(Tc.score_chosen.mean())}
        res[P] = R
    json.dump(res, open(out, "w"), indent=1, default=float)
    return res


if __name__ == "__main__":
    out = run(sys.argv[1], sys.argv[2], sys.argv[3], smoke="--smoke" in sys.argv)
    print(json.dumps({P: {k: v for k, v in R.items() if k != "alphas"} for P, R in out.items()}, indent=1, default=float))
