"""Pre-specified baselines of 3.5 that were still missing (clean data, the 200 splits of RQ2, alpha = 2 % and 3 %).
 monitor_*: output-only failure monitor (auditing protocol 2609.30557; braking policy as in RiskMonitor 2503.07425, but WITHOUT internal tokens, which we do not have).
     Inputs: plan geometry, candidate dispersion, planner confidence, ego motion, command. No run-time check, no map, no other objects.
     monitor_brake: intervene if the monitor's risk >= t, fallback = braking along the chosen path (F2); t = the threshold with the best calibration score among those with calibration risk <= alpha (no test).
     monitor_ltt  : the monitor's risk replaces r(x) in our rule family, calibrated as in 3.13.
 online_*: online conformal threshold in the style of OCS (2612.10763) on the drives of the test half in chronological order. The threshold is a quantile q of the training-pool risk of our risk model;
     q <- q + eta (alpha - loss). Fallback = code F7. It needs the true outcome after every scene, which the other methods do not use.
     online_selective: feedback only for executed chosen plans, fallback failures ignored (abstention view).   online_executed: feedback on the executed plan, fallback included.
     eta is chosen on the training pool only (lowest |violation excess|, then fewest interventions).
Usage: python run_baselines2.py <planner>  -> results/p3/baselines2_<P>.json"""
import sys, json, glob, pickle
import numpy as np
from scipy.stats import binom
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import run_rq13 as R13, dev_revision as DV, features as FE
ROOT = __file__.rsplit("/", 2)[0]; NS, DELTA, ALPHAS, ETAS = 200, 0.1, [0.02, 0.03], [0.005, 0.01, 0.02, 0.05, 0.1]


def online_stream(u, lp, lf, sp, sf, active, eta, a, mode, q0=0.95):
    """Online conformal threshold. Rows are scenes in chronological order, columns are streams (splits). u: risk quantile; lp/lf: loss of the chosen plan / fallback; sp/sf: scores."""
    q = np.full(active.shape[1], q0); LO, IO, SO = (np.zeros(active.shape) for _ in range(3))
    for t in range(len(u)):
        iv = u[t] >= q; l = np.where(iv, lf[t], lp[t]); LO[t], IO[t], SO[t] = l, iv, np.where(iv, sf[t], sp[t])
        fb = active[t] & (~iv if mode == "selective" else True); q = np.where(fb, np.clip(q + eta * (a - l), 0, 1.0001), q)
    return LO, IO, SO


def main(P):
    c = pickle.load(open(f"{ROOT}/results/cache/clean_{P}.pkl", "rb")); T, tr = c["T"], c["tr"]; ct = ~tr; lgA = T.log_name.values.astype(str); y = T.cat_chosen.values.astype(int)
    ddn = sorted(glob.glob(f"{ROOT}/results/p13a/dd_q*.npz")); npzs = sorted(glob.glob(f"{ROOT}/results/p14b/q*/gtrs_q*.npz")) + ddn
    ch, ca = DV.traj_arrays(npzs, P, list(T.index)); ego = {}; seq = {}
    for f in ddn:
        z = {k: v for k, v in np.load(f).items() if k in ("token", "ego_vel", "ego_acc", "cmd")}
        for i, t in enumerate(z["token"].astype(str)): ego[t] = (z["ego_vel"][i], z["ego_acc"][i], z["cmd"][i]); seq[t] = len(seq)
    E = [np.stack([ego[t][k] for t in T.index]) for k in range(3)]
    F = {**{f"plan_{k}": v for k, v in FE.plan_geometry(ch).items()}, **FE.candidate_set(ca, ch), **FE.ego(*E), **{k: T[k].fillna(-1).values for k in c["feats"] if k.startswith("f_own")}}
    X, names = FE.to_matrix(F); mon = np.zeros(len(T)); itr = np.where(tr)[0]
    for a_, b_ in GroupKFold(5).split(X[tr], y[tr], lgA[tr]): mon[itr[b_]] = R13.HGB().fit(X[itr[a_]], y[itr[a_]]).predict_proba(X[itr[b_]])[:, 1]
    mon[ct] = R13.HGB().fit(X[tr], y[tr]).predict_proba(X[ct])[:, 1]
    lg = lgA[ct]; logs = np.array(sorted(set(lg))); n = int(ct.sum()); M = np.stack([np.isin(lg, np.random.default_rng(s).permutation(logs)[: len(logs) // 2]) for s in range(NS)], 1)
    Mf = M.astype(float); nc = Mf.sum(0); nt = n - nc; s_ = np.arange(NS); flag = T.f_rt_chosen_cat.values
    res = {"n_features": len(names), "monitor": {"auroc": float(roc_auc_score(y[ct], mon[ct])), "aupr": float(average_precision_score(y[ct], mon[ct])), "auroc_train_oof": float(roc_auc_score(y[tr], mon[tr]))}}
    def summ(Lx, Ix, Sx, a, ok=None):
        w = ~M; rk = (Lx * w).sum(0) / nt
        return {"risk": float(rk.mean()), "viol": float((rk > a).mean()), "interv": float(((Ix * w).sum(0) / nt).mean()), "score": float(((Sx * w).sum(0) / nt).mean()), "valid": None if ok is None else float(ok.mean())}
    T2 = T.assign(cat_F4_lowrisk=c["f4c"][0], score_F4_lowrisk=c["f4s"][0]); gt = np.concatenate([[-np.inf], np.quantile(mon[tr], np.linspace(0, 1, 101)[1:-1]), [np.inf]])
    lam, L, S, I = R13.lam_matrices(T2, mon, flag, gt, R13.FB); o = np.argsort(L[:, tr].mean(1), kind="stable"); L, S, I = (x[:, ct].astype(float) for x in (L, S, I)); KL, KS, KI = L @ Mf, S @ Mf, I @ Mf
    br = np.array([i for i, (g, m, t) in enumerate(lam) if g == 0 and m == "F2_brake_chosen"])
    # online streams: chronological drives (drive names start with the date), scenes in loader order
    r0 = c["r"][0]; q_all = np.searchsorted(np.sort(r0[tr]), r0, side="right") / tr.sum(); lf, sf = T.cat_F7_rtsafe.values.astype(float), T.score_F7_rtsafe.values.astype(float); lp, sp = T.cat_chosen.values.astype(float), T.score_chosen.values.astype(float)
    pos = np.array([seq[t] for t in T.index])
    def online(ix, active, eta, a, mode): return online_stream(q_all[ix], lp[ix], lf[ix], sp[ix], sf[ix], active, eta, a, mode)
    ixT = itr[np.lexsort((pos[itr], lgA[itr]))]; tl = np.array(sorted(set(lgA[tr]))); act = np.stack([np.isin(lgA[ixT], np.random.default_rng(5000 + s).permutation(tl)[: len(tl) // 2]) for s in range(NS)], 1)
    ic = np.where(ct)[0]; so = np.lexsort((pos[ic], lgA[ic])); inv = np.argsort(so); res["alpha"] = {}
    for a in ALPHAS:
        out = {}
        ok = binom.cdf(KL[o], nc[None], a) <= DELTA; m = np.where(ok.all(0), len(o), ok.argmin(0)); j = np.full(NS, o[0])
        for s in range(NS):
            if m[s]: v = o[: m[s]]; j[s] = v[np.lexsort((KI[v, s], -np.round(KS[v, s] / nc[s], 9)))[0]]
        out["monitor_ltt"] = summ(L[j].T, I[j].T, S[j].T, a, m > 0)
        cr = KL[br] / nc; sc = np.where(cr <= a, KS[br] / nc, -np.inf); j = np.where(np.isfinite(sc).any(0), br[sc.argmax(0)], br[cr.argmin(0)]); out["monitor_brake"] = summ(L[j].T, I[j].T, S[j].T, a, np.isfinite(sc).any(0))
        for mode in ("selective", "executed"):
            best = None
            for eta in ETAS:                                                        # training pool only; start at the 95th percentile
                LO, IO, _ = online(ixT, act, eta, a, mode); na = act.sum(0); v = float((((LO * act).sum(0) / na) > a).mean()); iv = float(((IO * act).sum(0) / na).mean()); key = (max(v - DELTA, 0), iv)
                if best is None or key < best[0]: best = (key, eta)
            LO, IO, SO = online(ic[so], ~M[so], best[1], a, mode); out[f"online_{mode}"] = {**summ(LO[inv], IO[inv], SO[inv], a), "eta": best[1], "train_viol_excess": best[0][0]}
        res["alpha"][str(a)] = out
    json.dump(res, open(f"{ROOT}/results/p3/baselines2_{P}.json", "w"), indent=1)
    print(P, res["monitor"], {a: {k: "%.2f/%.3f/%.1f/%.3f" % (100 * v["risk"], v["viol"], 100 * v["interv"], v["score"]) for k, v in d.items()} for a, d in res["alpha"].items()}, {a: {k: v["eta"] for k, v in d.items() if "eta" in v} for a, d in res["alpha"].items()}, flush=True)


if __name__ == "__main__": main(sys.argv[1])
