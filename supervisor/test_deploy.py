"""Replay test of deploy.py: the module must give the decisions of the experiments. Usage: python test_deploy.py <planner> [scenes, default 600]
 (1) for sampled calibration/test scenes: same risk, same intervention, same executed plan (label and driving score) as the stored tables, for every fallback and both values of g
 (2) for all 200 splits: calibrate() reproduces results/p3/cluster_<planner>.json"""
import sys, json, glob, pickle, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pipeline as PL, dev_revision as DV, run_rq13 as R13, deploy as D
ROOT = __file__.rsplit("/", 2)[0]
def main(P, N=600):
    c = pickle.load(open(f"{ROOT}/results/cache/clean_{P}.pkl", "rb")); T, tr, feats, r = c["T"], c["tr"], c["feats"], c["r"][0]; T = T.assign(cat_F4_lowrisk=c["f4c"][0], score_F4_lowrisk=c["f4s"][0]); ct = ~tr
    # (2) calibration
    gt = np.concatenate([[-np.inf], np.quantile(r[tr], np.linspace(0, 1, 101)[1:-1]), [np.inf]]); lam, L, S, I = R13.lam_matrices(T, r, T.f_rt_chosen_cat.values, gt, R13.FB); o = np.argsort(L[:, tr].mean(1), kind="stable")
    L, S, I = L[:, ct], S[:, ct], I[:, ct]; lg = T.log_name.values.astype(str)[ct]; logs = np.array(sorted(set(lg))); ref = json.load(open(f"{ROOT}/results/p3/cluster_{P}.json"))
    for a in (0.02, 0.03):
        v, rk = [], []
        for s in range(200):
            m = np.isin(lg, np.random.default_rng(s).permutation(logs)[: len(logs) // 2]); j, cert = D.calibrate(L[:, m], S[:, m], I[:, m], o, len(lam) // 2 - 1, lg[m], a); v.append(cert.valid); rk.append(L[j][~m].mean())
        q = ref[str(a)]["deff_binomial"]; print(P, f"calibration alpha={a}: valid {np.mean(v):.3f} (stored {q['valid']:.3f}), risk {np.mean(rk):.6f} (stored {q['risk']:.6f})"); assert abs(np.mean(v) - q["valid"]) < 1e-12 and abs(np.mean(rk) - q["risk"]) < 1e-9
    rule = D.Rule(*lam[j])
    # (1) decisions
    d = PL.load_clean(); W = PL.wide_both(d, P).loc[T.index]; _, C = PL.planner_table(d, P); C = C[C.token.isin(set(T.index[tr]))]
    y = T.cat_chosen.values.astype(int); rm = R13.HGB().fit(T[feats].fillna(-1).values[tr], y[tr]); cm = PL.fit_candidate_model(C, set(T.index[tr])); sup = D.Supervisor(rm, cm, feats, rule, cert)
    npzs = sorted(glob.glob(f"{ROOT}/results/p14b/q*/gtrs_q*.npz")) + sorted(glob.glob(f"{ROOT}/results/p13a/dd_q*.npz")); ch, ca = DV.traj_arrays(npzs, P, list(T.index))
    names = ["pdm_closed", f"{P}_chosen"] + [f"{P}_cand_{k:02d}" for k in range(ca.shape[1])] + [f"{P}_brake_chosen_path", "brake_pdm_path"]; tab = {k: W[[f"rt_{k}|{n}" for n in names]].values for k in D.CHECK_KEYS}
    lab = lambda i, s: tuple(W.iloc[i][f"lab_{k}|" + (s if s in ("pdm_closed", "brake_pdm_path") else f"{P}_{s}")] for k in ("cat", "pdm_score")); own = [k for k in feats if k.startswith("f_own")]
    ix = np.random.default_rng(0).choice(np.where(ct)[0], N, replace=False); hot = np.where(ct & (T.f_rt_chosen_cat.values == 1))[0]; ix = np.unique(np.concatenate([ix, np.random.default_rng(1).choice(hot, min(200, len(hot)), replace=False)])); n = bad = 0; tm = []
    for i in ix:
        conf = {k: T[k].iat[i] for k in own}; t0 = time.perf_counter(); a = sup.assess(ch[i], ca[i], conf, T.v0.iat[i], ch[i], lambda p: {k: v[i] for k, v in tab.items()}); tm.append(time.perf_counter() - t0); assert abs(a.risk - r[i]) < 1e-9, (i, a.risk, r[i])
        for g in (0, 1):
            for m in R13.FB:
                for t in (-np.inf, gt[50], np.inf):
                    z = sup.apply(a, ch[i], D.Rule(g, m, t)); iv = r[i] >= t or (g == 1 and T.f_rt_chosen_cat.values[i] == 1); w = m if iv else "chosen"; got = lab(i, z.source); n += 1; bad += not (z.intervened == iv and got[0] == T[f"cat_{w}"].values[i] and abs(got[1] - T[f"score_{w}"].values[i]) < 1e-6)
    print(P, f"decisions: {len(ix)} scenes, {n} decisions, {bad} different; module without the check {1e3 * np.median(tm):.1f} ms (median)"); assert bad == 0
    e = sup.decide(ch[i], ca[i], conf, T.v0.iat[i], ch[i], lambda p: {k: v[i] for k, v in tab.items()}); print("example:", e)
if __name__ == "__main__": main(sys.argv[1], *map(int, sys.argv[2:]))
