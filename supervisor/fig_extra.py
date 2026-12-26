"""Data for two figures (exploratory, 2026-12-23; the supervisor of 3.13/3.14 is not changed).
 size      : how many calibration drives are needed. G calibration drives drawn at random (200 repetitions), the other drives are the test set; alpha = 3 %, correlation-aware test, both selections
 situation : catastrophic rate without and with the supervisor and intervention rate by driving command and ego speed, mean over the test halves of the 200 splits of RQ2, alpha = 3 %
Output: results/p3/fig_extra.json"""
import sys, json, pickle
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import run_rq13 as R13, deploy as D
ROOT = __file__.rsplit("/", 2)[0]; NS, A = 200, 0.03; SIZES = [10, 15, 20, 30, 40, 47, 60, 75]; out = {}
for P in ("dd", "dp", "gtrs_dense", "hydra_mdp", "gtrs_aug"):
    c = pickle.load(open(f"{ROOT}/results/cache/clean_{P}.pkl", "rb")); T, tr, r = c["T"], c["tr"], c["r"][0]; ct = ~tr; T = T.assign(cat_F4_lowrisk=c["f4c"][0], score_F4_lowrisk=c["f4s"][0])
    gt = np.concatenate([[-np.inf], np.quantile(r[tr], np.linspace(0, 1, 101)[1:-1]), [np.inf]]); lam, L, S, I = R13.lam_matrices(T, r, T.f_rt_chosen_cat.values, gt, R13.FB); o = np.argsort(L[:, tr].mean(1), kind="stable")
    L, S, I = L[:, ct], S[:, ct], I[:, ct]; lg = T.log_name.values.astype(str)[ct]; logs = np.array(sorted(set(lg))); u = len(lam) // 2 - 1; out[P] = {"size": {}, "situation": {}}
    for G in SIZES:
        q = {w: [] for w in ("interventions", "score")}; ns = []
        for s in range(NS):
            cal = np.isin(lg, np.random.default_rng(s).permutation(logs)[:G]); ns.append(cal.sum())
            for w in q: j, z = D.calibrate(L[:, cal], S[:, cal], I[:, cal], o, u, lg[cal], A, prefer=w); q[w].append((z.valid, L[j][~cal].mean(), I[j][~cal].mean()))
        out[P]["size"][G] = {"scenes": float(np.mean(ns)), **{w: {"valid": float(np.mean([x[0] for x in v])), "risk": float(np.mean([x[1] for x in v])), "viol": float(np.mean([x[1] > A for x in v])), "interv": float(np.mean([x[2] for x in v]))} for w, v in q.items()}}
        print(P, G, {w: {k: round(100 * z, 2) for k, z in out[P]["size"][G][w].items()} for w in q}, flush=True)
    g = np.array([f"{a}|{b}" for a, b in zip(c["cmd"][ct], np.digitize(T.v0.values[ct], [5.0, 12.0]))]); acc = {w: np.zeros((2, len(lg))) for w in ("interventions", "score")}; nt = np.zeros(len(lg))
    for s in range(NS):
        cal = np.isin(lg, np.random.default_rng(s).permutation(logs)[: len(logs) // 2]); nt += ~cal
        for w in acc: j, _ = D.calibrate(L[:, cal], S[:, cal], I[:, cal], o, u, lg[cal], A, prefer=w); acc[w] += np.stack([L[j], I[j]]) * ~cal
    for h in sorted(set(g)): m = g == h; out[P]["situation"][h] = {"n": int(m.sum()), "none": float(L[u][m].mean()), **{w: {"risk": float((v[0][m] / nt[m]).mean()), "interv": float((v[1][m] / nt[m]).mean())} for w, v in acc.items()}}
json.dump(out, open(f"{ROOT}/results/p3/fig_extra.json", "w"), indent=1); print("FIGX_OK")
