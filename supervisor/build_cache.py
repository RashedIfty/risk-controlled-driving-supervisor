"""Cache the clean-navtest planner tables of the revised supervisor (3.13) and the model replicates.
Replicate 0 = the models of run_rq13.py. Replicates 1..5 = models refitted on log-level bootstrap resamples of the training pool
(HistGradientBoosting without subsampling is deterministic, so changing its seed would not measure training variability).
Output: results/cache/clean_<P>.pkl  (T with labels/fallbacks/features; r[rep], F4 cat/score[rep], own, dispersion, command)."""
import sys, json, glob, pickle
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pipeline as PL, run_rq as RR, dev_revision as DV, run_rq13 as R13
ROOT = __file__.rsplit("/", 2)[0]; N_REP = 5


def rows_of_logs(idx, logs, rng):
    """Bootstrap resample of whole logs: returns row indices (with repeats)."""
    by = {}
    for i in idx: by.setdefault(logs[i], []).append(i)
    keys = np.array(sorted(by)); pick = rng.choice(keys, len(keys), replace=True)
    return np.concatenate([by[k] for k in pick])


def main():
    part = json.load(open(f"{ROOT}/results/splits/log_partition.json")); trl = set(part["train_logs"])
    d = PL.load_clean()
    ddn = sorted(glob.glob(f"{ROOT}/results/p13a/dd_q*.npz")); npzs = sorted(glob.glob(f"{ROOT}/results/p14b/q*/gtrs_q*.npz")) + ddn
    cmd = {}
    for f in ddn:
        z = np.load(f)
        for t, c in zip(z["token"].astype(str), z["cmd"].argmax(1)): cmd[t] = int(c)
    for P in PL.PLANNERS:
        T, C = PL.planner_table(d, P); T = T.join(RR.planner_features(npzs, P), how="left")
        logs = T.log_name.values.astype(str); tr = np.array([l in trl for l in logs]); itr = np.where(tr)[0]; ite = np.where(~tr)[0]
        feats = [c for c in T.columns if c.startswith("f_")]; X = T[feats].fillna(-1).values; y = T.cat_chosen.values.astype(int)
        pos = {t: i for i, t in enumerate(T.index)}; C = C[C.token.isin(pos)]
        cp = C.token.map(pos).values; CX = C[PL.CAND_FEATS].values; cy, cs, rk = C["cat"].values, C["score"].values, C["rank"].values
        n, K = len(T), int(rk.max()) + 1; row_of = np.full((n, K), -1); row_of[cp, rk] = np.arange(len(C)); assert (row_of >= 0).all()
        r = np.zeros((N_REP + 1, n)); f4c = np.zeros((N_REP + 1, n)); f4s = np.zeros((N_REP + 1, n))
        for b in range(N_REP + 1):
            rng = np.random.default_rng(7000 + b)
            def fit_put(a_, out):
                a_ = a_ if b == 0 else rows_of_logs(a_, logs, rng)
                r[b, out] = R13.HGB().fit(X[a_], y[a_]).predict_proba(X[out])[:, 1]
                if b == 0: ci = np.where(np.isin(cp, a_))[0]                      # same row order as run_rq13.py
                else: ci = row_of[a_].ravel()
                m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0).fit(CX[ci], cy[ci])
                p = m.predict_proba(CX[row_of[out].ravel()])[:, 1].reshape(len(out), K); k = p.argmin(1); rr = row_of[out, k]
                f4c[b, out] = cy[rr]; f4s[b, out] = cs[rr]
            for a_, b_ in GroupKFold(5).split(X[tr], y[tr], logs[tr]): fit_put(itr[a_], itr[b_])
            fit_put(itr, ite)
        ch, ca = DV.traj_arrays(npzs, P, list(T.index)); T = T.copy()
        T["cat_F6_rtclose"], T["score_F6_rtclose"], T["cat_F7_rtsafe"], T["score_F7_rtsafe"] = DV.safe_fallbacks(d, P, T, (ch, ca))
        end = ca[:, :, -1, :2]; disp = np.linalg.norm(end - end.mean(1, keepdims=True), axis=2).mean(1)
        pickle.dump({"T": T, "tr": tr, "r": r, "f4c": f4c, "f4s": f4s, "own": np.asarray(RR.own_risk(T), float), "disp": disp,
                     "cmd": np.array([cmd.get(t, 3) for t in T.index]), "feats": feats}, open(f"{ROOT}/results/cache/clean_{P}.pkl", "wb"))
        print(P, n, int(tr.sum()), "base caltest", round(y[~tr].mean(), 4), "F4 caltest", np.round(f4c[:, ~tr].mean(1), 4), flush=True)


if __name__ == "__main__": main()
