"""Latent features (second part of H4) and latent-probe baseline. Protocol fixed in ANALYSIS_PLAN.md on 2026-12-23 before any latent data existed; everything is fitted on the training pool.
 python run_latent.py <planner> <folder with npz files: token, traj, q_mode, q_ego>   -> results/p3/latent_<P>.json
 probe : logistic regression on the standardised latents, C by 5-fold drive-grouped CV (AUPR)
 plus  : risk model of 3.13 with the first 32 principal components of the latents added, same gradient boosting settings
 base  : risk model of 3.13 (stored r, replicate 0)"""
import sys, json, glob, pickle
import numpy as np
from scipy.stats import binom
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import run_rq13 as R13, deploy as D
ROOT = __file__.rsplit("/", 2)[0]; NS, DELTA, CS = 200, 0.1, [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def main(P, folder):
    c = pickle.load(open(f"{ROOT}/results/cache/clean_{P}.pkl", "rb")); T, tr = c["T"], c["tr"]; ct = ~tr; lg = T.log_name.values.astype(str); y = T.cat_chosen.values.astype(int); Z = {}; ref = {}
    for f in sorted(glob.glob(f"{folder}/*.npz")):
        z = np.load(f); a = {k: z[k] for k in ("token", "traj", "q_mode", "q_ego")}
        for i, t in enumerate(a["token"].astype(str)): Z[t] = (np.concatenate([a["q_mode"][i], a["q_ego"][i]]), a["traj"][i])
    assert all(t in Z for t in T.index), f"missing {sum(t not in Z for t in T.index)}"; Q = np.stack([Z[t][0] for t in T.index]).astype(np.float64); assert np.isfinite(Q).all()
    if P == "dd":                                                                  # the latents belong to the evaluated plans
        for f in glob.glob(f"{ROOT}/results/p13a/dd_q*.npz"): z = np.load(f); tk, tj = z["token"].astype(str), z["traj"]; ref.update({t: tj[i] for i, t in enumerate(tk)})
        dist = np.array([np.linalg.norm(Z[t][1][-1, :2] - ref[t][-1, :2]) for t in T.index]); print("end point difference to the stored plans: median %.2e, max %.3f m, share < 0.01 m %.4f" % (np.median(dist), dist.max(), (dist < .01).mean()), flush=True)
    else: dist = np.zeros(1)
    itr = np.where(tr)[0]; folds = list(GroupKFold(5).split(Q[tr], y[tr], lg[tr])); lr = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)); oof = {}
    for C in CS:
        o = np.zeros(len(itr))
        for a, b in folds: o[b] = lr(C).fit(Q[itr[a]], y[itr[a]]).predict_proba(Q[itr[b]])[:, 1]
        oof[C] = o; print("C", C, "training pool AUPR %.4f AUROC %.4f" % (average_precision_score(y[tr], o), roc_auc_score(y[tr], o)), flush=True)
    C = max(CS, key=lambda k: average_precision_score(y[tr], oof[k])); probe = np.zeros(len(T)); probe[tr] = oof[C]; probe[ct] = lr(C).fit(Q[tr], y[tr]).predict_proba(Q[ct])[:, 1]
    X = T[c["feats"]].fillna(-1).values; base = c["r"][0]; assert np.abs(R13.HGB().fit(X[tr], y[tr]).predict_proba(X[ct])[:, 1] - base[ct]).max() < 1e-9, "risk model of 3.13 not reproduced"
    pca = make_pipeline(StandardScaler(), PCA(32, random_state=0)).fit(Q[tr]); X2 = np.hstack([X, pca.transform(Q)]); plus = np.zeros(len(T)); plus[ct] = R13.HGB().fit(X2[tr], y[tr]).predict_proba(X2[ct])[:, 1]
    S3 = {"probe": probe[ct], "plus": plus[ct], "base": base[ct]}; yt = y[ct]; l = lg[ct]; u = np.array(sorted(set(l))); by = [np.where(l == k)[0] for k in u]; rng = np.random.default_rng(11); B = {k: [] for k in S3}
    for _ in range(2000):
        ix = np.concatenate([by[k] for k in rng.integers(0, len(u), len(u))])
        for k, s in S3.items(): B[k].append(roc_auc_score(yt[ix], s[ix]))
    B = {k: np.array(v) for k, v in B.items()}; q = lambda v: [float(x) for x in np.quantile(v, [.025, .975])]
    res = {"C": C, "end_point_diff_max_m": float(dist.max()), "share_same_plan": float((dist < .01).mean()), **{k: {"auroc": float(roc_auc_score(yt, s)), "ci95": q(B[k]), "aupr": float(average_precision_score(yt, s))} for k, s in S3.items()}}
    res["gain_auroc"] = res["plus"]["auroc"] - res["base"]["auroc"]; res["gain_ci95"] = q(B["plus"] - B["base"]); res["H4_latent_gain_at_most_0.02"] = bool(res["gain_auroc"] <= .02); print({k: v for k, v in res.items()}, flush=True)
    # probe as risk score in the calibration
    T2 = T.assign(cat_F4_lowrisk=c["f4c"][0], score_F4_lowrisk=c["f4s"][0]); gt = np.concatenate([[-np.inf], np.quantile(probe[tr], np.linspace(0, 1, 101)[1:-1]), [np.inf]])
    lam, L, S, I = R13.lam_matrices(T2, probe, T.f_rt_chosen_cat.values, gt, R13.FB); o = np.argsort(L[:, tr].mean(1), kind="stable"); L, S, I = (np.asarray(x[:, ct], float) for x in (L, S, I)); un = len(lam) // 2 - 1; n = int(ct.sum()); res["alpha"] = {}
    M = np.stack([np.isin(l, np.random.default_rng(s).permutation(u)[: len(u) // 2]) for s in range(NS)], 1); Mf = M.astype(float); nc = Mf.sum(0); nt = n - nc; KL, KS, KI = L @ Mf, S @ Mf, I @ Mf
    def summ(j, ok): w = ~M; rk = (L[j].T * w).sum(0) / nt; return {"risk": float(rk.mean()), "viol": float((rk > a_).mean()), "interv": float(((I[j].T * w).sum(0) / nt).mean()), "score": float(((S[j].T * w).sum(0) / nt).mean()), "valid": float(np.mean(ok))}
    for a_ in (0.02, 0.03):
        ok = binom.cdf(KL[o], nc[None], a_) <= DELTA; m = np.where(ok.all(0), len(o), ok.argmin(0)); j = np.full(NS, o[0]); out = {}
        for s in range(NS):
            if m[s]: v = o[: m[s]]; j[s] = v[np.lexsort((KI[v, s], -np.round(KS[v, s] / nc[s], 9)))[0]]
        out["probe_ltt"] = summ(j, m > 0)                                          # binomial test of 3.13, as the other risk-score baselines
        for w in ("score", "interventions"):
            z = [D.calibrate(L[:, M[:, s]], S[:, M[:, s]], I[:, M[:, s]], o, un, l[M[:, s]], a_, prefer=w) for s in range(NS)]; out[f"probe_deff_{w}"] = summ(np.array([x[0] for x in z]), [x[1].valid for x in z])
        res["alpha"][str(a_)] = out; print(a_, {k: {m_: round(100 * v_, 2) for m_, v_ in v.items()} for k, v in out.items()}, flush=True)
    json.dump(res, open(f"{ROOT}/results/p3/latent_{P}.json", "w"), indent=1); print("LATENT_OK", P)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
