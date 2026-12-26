"""RQ3: validity of the calibrated supervisor under shift (3.12 variants, 3.13 rule family, 3.14 correlation-aware test).
Calibration: the 200 log-level calibration halves of RQ2 on clean data with the privileged check. Target: shifted scenes of calibration/test logs.
Per split, E (evaluation) = target scenes whose log is in the TEST half, so no scene is used for both calibration and evaluation;
U (unlabelled inputs of the weighted variant) = target scenes whose log is in the calibration half.
Usage: python run_rq3.py <shift_root> <planner>  -> results/p3/rq3_<planner>.json ; python run_rq3.py --models builds the model cache first."""
import sys, json, glob, os, pickle
import numpy as np, pandas as pd
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pipeline as PL, run_rq as RR, run_rq13 as R13, dev_revision as DV
from run_baselines2 import online_stream

ROOT = __file__.rsplit("/", 2)[0]
ALPHAS = [0.02, 0.03]; NS = int(os.environ.get("RQ3_SPLITS", 200)); DELTA = 0.1        # env overrides are for smoke tests only
OUT = os.environ.get("RQ3_OUT", f"{ROOT}/results/p3")
SHIFT_PLANNERS = ["dd", "dp", "gtrs_dense", "hydra_mdp"]          # GTRS-Aug dropped from shifts (log 12-22)
VARIANTS = ["cam_dark", "cam_fog", "cam_blur", "cam_drop_f0", "ego_speed_bias", "ego_speed_stuck"]


def build(d, npzs, P, risk_model=None, cand_model=None, feats=None, train_logs=None):
    """Planner table with all fallbacks and risk scores. Clean data: fits the models on the training pool (OOF for
    training scenes). Shift data: applies the given models."""
    T, C = PL.planner_table(d, P); T = T.join(RR.planner_features(npzs, P), how="left")
    pos = {t: i for i, t in enumerate(T.index)}; f4c = np.zeros(len(T)); f4s = np.zeros(len(T))
    def put(model, toks):
        Ct = C[C.token.isin(toks)]
        if not len(Ct): return
        p = model.predict_proba(Ct[PL.CAND_FEATS].values)[:, 1]
        b = Ct.assign(pr=p).sort_values(["token", "pr"]).drop_duplicates("token")
        for t, c_, s_ in zip(b.token, b.cat, b.score): f4c[pos[t]] = c_; f4s[pos[t]] = s_
    if risk_model is None:
        feats = [c for c in T.columns if c.startswith("f_")]
        tr = T.log_name.isin(train_logs).values; X = T[feats].fillna(-1).values; y = T.cat_chosen.values.astype(int)
        r = np.zeros(len(T)); itr = np.where(tr)[0]
        for a_, b_ in GroupKFold(5).split(X[tr], y[tr], T.log_name.values[tr]):
            r[itr[b_]] = R13.HGB().fit(X[itr[a_]], y[itr[a_]]).predict_proba(X[itr[b_]])[:, 1]
            put(PL.fit_candidate_model(C, set(T.index[itr[a_]])), set(T.index[itr[b_]]))
        risk_model = R13.HGB().fit(X[tr], y[tr]); cand_model = PL.fit_candidate_model(C, set(T.index[tr]))
        r[~tr] = risk_model.predict_proba(X[~tr])[:, 1]; put(cand_model, set(T.index[~tr]))
    else:
        for f in feats:
            if f not in T: T[f] = np.nan
        r = risk_model.predict_proba(T[feats].fillna(-1).values)[:, 1]; put(cand_model, set(T.index))
    T = T.copy(); T["cat_F4_lowrisk"], T["score_F4_lowrisk"] = f4c, f4s
    ch, ca = DV.traj_arrays(npzs, P, list(T.index))
    T["cat_F6_rtclose"], T["score_F6_rtclose"], T["cat_F7_rtsafe"], T["score_F7_rtsafe"] = DV.safe_fallbacks(d, P, T, (ch, ca))
    T["r"] = r
    return T, risk_model, cand_model, feats


def groups_of(T, cmd):
    band = np.digitize(T.f_v0.values, [5.0, 12.0]); return np.array([f"c{int(c)}_b{int(b)}" for c, b in zip(cmd, band)])


def build_models():
    trl = set(json.load(open(f"{ROOT}/results/splits/log_partition.json"))["train_logs"])
    dC = PL.load_clean()
    npzC = sorted(glob.glob(f"{ROOT}/results/p14b/q*/gtrs_q*.npz")) + sorted(glob.glob(f"{ROOT}/results/p13a/dd_q*.npz")); cmd = {}
    for f in sorted(glob.glob(f"{ROOT}/results/p13a/dd_q*.npz")):
        z = np.load(f)
        for t, c in zip(z["token"].astype(str), z["cmd"].argmax(1)): cmd[t] = int(c)
    for P in SHIFT_PLANNERS:
        T, rm, cm, feats = build(dC, npzC, P, train_logs=trl)
        pickle.dump({"T": T, "rm": rm, "cm": cm, "feats": feats, "cmd": np.array([cmd.get(t, 3) for t in T.index])}, open(f"{ROOT}/results/cache/rq3_{P}.pkl", "wb")); print("models", P, flush=True)


def select(o, K, KS, KI, n, p, minimal=False):
    """Fixed-sequence LTT for every split at once. K, KS, KI: (rule x split) calibration sums; p: p-values. Returns rule index and validity."""
    ok = p[o] <= DELTA; m = np.where(ok.all(0), len(o), ok.argmin(0)); j = np.full(K.shape[1], o[0])
    for s in range(K.shape[1]):
        if m[s]: v = o[: m[s]]; sc = -np.round(KS[v, s] / n[s], 9); iv = KI[v, s]; j[s] = v[np.lexsort((sc, iv) if minimal else (iv, sc))[0]]
    return j, m > 0


def main(root, P):
    part = json.load(open(f"{ROOT}/results/splits/log_partition.json")); ctl = set(part["caltest_logs"]); trl = set(part["train_logs"])
    c = pickle.load(open(f"{ROOT}/results/cache/rq3_{P}.pkl", "rb")); T, feats = c["T"], c["feats"]; tr = T.log_name.isin(trl).values; ct = T.log_name.isin(ctl).values
    gt = np.concatenate([[-np.inf], np.quantile(T.r.values[tr], np.linspace(0, 1, 101)[1:-1]), [np.inf]])
    lam, L, S, I = R13.lam_matrices(T, T.r.values, T.f_rt_chosen_cat.values, gt, R13.FB); o = np.argsort(L[:, tr].mean(1), kind="stable")
    L, S, I = (x[:, ct].astype(np.float64) for x in (L, S, I)); Tc = T[ct]; lg = Tc.log_name.values.astype(str); logs = np.array(sorted(set(lg))); gC = groups_of(Tc, c["cmd"][ct])
    calset = [set(np.random.default_rng(s).permutation(logs)[: len(logs) // 2]) for s in range(NS)]
    M = np.stack([np.isin(lg, list(cs)) for cs in calset], 1).astype(np.float64); n = M.sum(0); u = len(lam) // 2 - 1
    def ltt(Mx, a, deff=False, minimal=False):
        nn = Mx.sum(0); K, KS, KI = L @ Mx, S @ Mx, I @ Mx
        if deff:
            H = np.zeros((len(lg), len(logs))); H[np.arange(len(lg)), np.searchsorted(logs, lg)] = 1; k = (L[u][:, None] * H).T @ Mx; m = H.T @ Mx; ru = K[u] / nn; G = (m > 0).sum(0)
            D = np.maximum(1, ((k - ru * m) ** 2).sum(0) * G / (G - 1) / nn ** 2 / (ru * (1 - ru) / nn)); p = binom.cdf(np.ceil(K / D), np.floor(nn / D)[None], a)
        else: p = binom.cdf(K, nn[None], a)
        return select(o, K, KS, KI, nn, p, minimal)
    rule = {a: {"marginal": ltt(M, a), "corr_aware": ltt(M, a, True), "corr_aware_min": ltt(M, a, True, True)} for a in ALPHAS}
    j = rule[0.02]["marginal"][0]; s_ = np.arange(NS); print(P, "clean check: marginal test risk at 2%% = %.5f" % (((L.sum(1)[j] - (L @ M)[j, s_]) / (len(lg) - n)).mean()), flush=True)
    grp = {}
    for a in ALPHAS:                                                              # Mondrian rules per group (merged within the command, then into the whole half)
        for g in sorted({f"c{x}_b{y}" for x in range(4) for y in range(3)}):
            m0 = M * (gC == g)[:, None]; m1 = M * np.array([x[:2] == g[:2] for x in gC])[:, None]
            mm = np.where(m0.sum(0) >= 200, m0, np.where(m1.sum(0) >= 200, m1, M)); grp[(a, g)] = ltt(mm, a)
    Xc = Tc[feats].fillna(-1).values; res = {}; MAT = {}
    r_tr = np.sort(T.r.values[tr]); B2 = json.load(open(f"{ROOT}/results/p3/baselines2_{P}.json"))["alpha"]; seq = {}                 # online baseline (decided 2026-12-23 before the extended data): step size of the clean run
    for f in sorted(glob.glob(f"{ROOT}/results/p13a/dd_q*.npz")):
        for t in np.load(f)["token"].astype(str): seq[t] = len(seq)
    def online(D, Em, a, mode):                                                    # D: scene table; streams = evaluation scenes in chronological order, outcome revealed after every scene
        so = np.lexsort((np.array([seq[t] for t in D.index]), D.log_name.values.astype(str))); X = online_stream(np.searchsorted(r_tr, D.r.values, side="right")[so] / len(r_tr),
            *(D[k].values.astype(float)[so] for k in ("cat_chosen", "cat_F7_rtsafe", "score_chosen", "score_F7_rtsafe")), Em[so], B2[str(a)]["online_" + mode]["eta"], a, mode); inv = np.argsort(so); return tuple(x[inv] for x in X)
    for v in VARIANTS:
        parts = sorted(glob.glob(f"{root}/k*/shift_scores/{v}_parts/part_*.csv.gz"))
        if not parts: continue
        key = pd.concat([pd.read_csv(q, usecols=lambda k: k in ("token", "plan", "mode", "planner")) for q in parts]).fillna(""); assert not key.duplicated().any(), f"{v}: a scene is scored twice, e.g. in two result folders"
        first = os.environ.get("RT_CHECK") == "first"                      # corrected check (D-6): stored apart from the labels for the chunks that were first scored with the first check, in the same files for later chunks
        rt = [] if first else sorted(glob.glob(f"{root}rt/k*/rt/{v}_parts/part_*.csv.gz")) + [q for q in parts if "planner" in pd.read_csv(q, nrows=0).columns]
        dS = PL.load_scores(parts) if first else PL.load_scores(parts, rt); npzS = sorted(glob.glob(f"{root}/k*/shift_scores/{v}_cands.npz")); cmd = {}
        for f in sorted(glob.glob(f"{root}/k*/ddshift/{v}/dd_c*.npz")):
            z = np.load(f)
            for t, q in zip(z["token"].astype(str), z["cmd"].argmax(1)): cmd[t] = int(q)
        for setting in ("privileged", "perceived"):
            d_use = dS
            if setting == "perceived" and not first: d_use = PL.load_scores(parts, rt, "rt_cv_perc")
            elif setting == "perceived":
                perc = pd.concat([pd.read_csv(q, usecols=lambda k: k in ["token", "plan", "mode", "log_name", "v0"] + PL.RT_COLS) for q in parts]); perc = perc[perc["mode"] == "rt_cv_perc"].copy()
                perc["mode"] = "rt_cv"; perc["cat"] = ((perc.no_at_fault_collisions == 0) | (perc.drivable_area_compliance == 0)).astype(int)
                d_use = pd.concat([dS[dS["mode"] == "batch_nr"].astype({"plan": str, "mode": str}), perc[[k for k in dS.columns if k in perc]].astype({"plan": str, "mode": str})], ignore_index=True)
            Ts, _, _, _ = build(d_use, npzS, P, risk_model=c["rm"], cand_model=c["cm"], feats=feats); Ts = Ts[Ts.log_name.isin(ctl)]
            _, LS, SS, IS = R13.lam_matrices(Ts, Ts.r.values, Ts.f_rt_chosen_cat.values, gt, R13.FB); LS, SS, IS = (x.astype(np.float64) for x in (LS, SS, IS))
            sl = Ts.log_name.values.astype(str); gS = groups_of(Ts, [cmd.get(t, 3) for t in Ts.index]); Xs = Ts[feats].fillna(-1).values; y = Ts.cat_chosen.values.astype(float); sc = Ts.score_chosen.values
            fl = Ts.f_rt_chosen_cat.values == 1; W = np.zeros_like(M); neff = np.full(NS, np.nan); Em = np.stack([~np.isin(sl, list(cs)) for cs in calset], 1); use = (Em.sum(0) >= 50) & ((~Em).sum(0) >= 50)
            for s in np.where(use)[0]:                                            # density ratio: logistic domain classifier, clipped at the 99th percentile
                ic, iu = M[:, s] > 0, ~Em[:, s]; dc = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(np.vstack([Xc[ic], Xs[iu]]), np.r_[np.zeros(ic.sum()), np.ones(iu.sum())])
                pz = dc.predict_proba(Xc[ic])[:, 1].clip(1e-4, 1 - 1e-4); w = pz / (1 - pz) * ic.sum() / iu.sum(); w = np.minimum(w, np.quantile(w, 0.99)); W[ic, s] = w / w.sum(); neff[s] = 1 / (W[ic, s] ** 2).sum()
            R = {"n_target": len(Ts), "n_logs": len(set(sl)), "n_splits_used": int(use.sum()), "base_target": float(y.mean()), "base_clean_same_scenes": float(Tc.cat_chosen.reindex(Ts.index).mean()), "rtflag_rate": float(fl.mean()),
                 "auroc_risk": float(roc_auc_score(y, Ts.r)) if 0 < y.sum() < len(y) else None, "fallback_rates": {m: float(Ts[f"cat_{m}"].mean()) for m in R13.FB}, "neff_median": float(np.nanmedian(neff))}
            for a in ALPHAS:
                E = {k: (LS[j].T, IS[j].T, SS[j].T, ok) for k, (j, ok) in rule[a].items()}
                WL = L @ W; p = binom.cdf(np.ceil(np.round(WL * np.nan_to_num(neff, nan=1.0), 9)), np.maximum(np.floor(np.nan_to_num(neff, nan=1.0)), 1)[None], a); j, ok = select(o, WL, S @ W, I @ W, np.ones(NS), p); E["weighted"] = (LS[j].T, IS[j].T, SS[j].T, ok)
                X3 = [np.zeros((len(Ts), NS)) for _ in range(3)]; okm = np.ones(NS, bool)
                for g in np.unique(gS):
                    jg, og = grp[(a, g)]; q = gS == g; okm &= og
                    for X_, A in zip(X3, (LS, IS, SS)): X_[q] = A[jg][:, q].T
                E["mondrian"] = (*X3, okm); rep = lambda x: np.repeat(np.asarray(x, float)[:, None], NS, 1)
                for m, k in (("F6_rtclose", "rt_rule_F6"), ("F7_rtsafe", "rt_rule_F7")): E[k] = (rep(np.where(fl, Ts[f"cat_{m}"], y)), rep(fl), rep(np.where(fl, Ts[f"score_{m}"], sc)), np.ones(NS, bool))
                E["none"] = (rep(y), rep(np.zeros(len(y))), rep(sc), np.ones(NS, bool)); R[str(a)] = {}
                # control (added 2026-12-23 after the first interim run): the same rules and the same scenes without the shift, to separate the shift from the choice of drives
                ps = Tc.index.get_indexer(Ts.index); assert (ps >= 0).all(); flc = Tc.f_rt_chosen_cat.values[ps] == 1
                for k, (j, ok) in rule[a].items(): E["clean_" + k] = (L[j][:, ps].T, I[j][:, ps].T, S[j][:, ps].T, ok)
                E["clean_rt_rule_F7"] = (rep(np.where(flc, Tc.cat_F7_rtsafe.values[ps], Tc.cat_chosen.values[ps])), rep(flc), rep(np.where(flc, Tc.score_F7_rtsafe.values[ps], Tc.score_chosen.values[ps])), np.ones(NS, bool))
                for mode in ("selective", "executed"): E["online_" + mode] = (*online(Ts, Em, a, mode), np.ones(NS, bool)); E["clean_online_" + mode] = (*online(Tc.iloc[ps], Em, a, mode), np.ones(NS, bool))
                for k, (l_, i_, s2, ok) in E.items():
                    f = lambda A: ((A * Em).sum(0) / np.maximum(Em.sum(0), 1))[use]; rk = f(l_)
                    pooled = (l_ * Em)[:, use].sum(1) / np.maximum(Em[:, use].sum(1), 1); ul = np.unique(sl); dl = np.array([pooled[sl == q].sum() for q in ul]); nl = np.array([(sl == q).sum() for q in ul])
                    B = np.random.default_rng(7).multinomial(len(ul), np.ones(len(ul)) / len(ul), size=2000); ci = np.quantile((B @ dl) / (B @ nl), [.025, .975])
                    R[str(a)][k] = {"risk": float(rk.mean()), "viol": float((rk > a).mean()), "interv": float(f(i_).mean()), "score": float(f(s2).mean()), "valid": float(ok[use].mean()), "risk_pooled": float(pooled.mean()), "risk_ci95_logboot": [float(x) for x in ci]}
            res[f"{v}|{setting}"] = R
            if setting == "privileged": MAT[v] = tuple(x.astype(np.float32) for x in (LS, IS, SS)) + (sl,)
            print(P, v, setting, R["n_target"], R["n_logs"], R["n_splits_used"], "base %.3f" % R["base_target"], {k: "%.2f/%.2f/%.1f" % (100 * x["risk"], x["viol"], 100 * x["interv"]) for k, x in R["0.02"].items()}, flush=True)
    json.dump(res, open(f"{OUT}/rq3_{P}.json", "w"), indent=1)
    pickle.dump({"clean": tuple(x.astype(np.float32) for x in (L, I, S)) + (lg,), "order": o, "logs": logs, "shift": MAT}, open(f"{ROOT}/results/cache/rq3_mat_{P}.pkl", "wb"))   # input of run_rq3_shiftcal.py


if __name__ == "__main__":
    build_models() if sys.argv[1] == "--models" else main(sys.argv[1], sys.argv[2])
