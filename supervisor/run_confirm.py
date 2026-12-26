"""Confirmation on new drives (ANALYSIS_PLAN.md 3.17).
 python run_confirm.py freeze            models of the training pool, one calibration per planner on all 95 calibration/test drives of navtest -> results/p3/confirm_rules.json and results/cache/confirm_<P>.pkl
 python run_confirm.py eval <new_root>   applies the stored rules to the new drives (nothing is fitted or chosen)                           -> results/p3/confirm.json
new_root holds scores/part_*.csv.gz (labels and corrected check in the same files) and npz/*.npz (planner outputs)."""
import sys, json, glob, pickle
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pipeline as PL, run_rq13 as R13, deploy as D
from run_rq3 import build
ROOT = __file__.rsplit("/", 2)[0]; SEL = [(a, w) for a in (0.03, 0.02) for w in ("interventions", "score")]; KEY = lambda a, w: f"{a}|{w}"


def grid(T, tr): return np.concatenate([[-np.inf], np.quantile(T.r.values[tr], np.linspace(0, 1, 101)[1:-1]), [np.inf]])


def freeze():
    part = json.load(open(f"{ROOT}/results/splits/log_partition.json")); trl = set(part["train_logs"]); d = PL.load_clean(); out = {}
    npz = sorted(glob.glob(f"{ROOT}/results/p14b/q*/gtrs_q*.npz")) + sorted(glob.glob(f"{ROOT}/results/p13a/dd_q*.npz"))
    for P in PL.PLANNERS:
        T, rm, cm, feats = build(d, npz, P, train_logs=trl); lg = T.log_name.values.astype(str); tr = np.isin(lg, sorted(trl)); ct = ~tr; gt = grid(T, tr)
        ref = pickle.load(open(f"{ROOT}/results/cache/clean_{P}.pkl", "rb")); assert (ref["T"].index == T.index).all() and np.abs(ref["r"][0] - T.r.values).max() < 1e-12 and (ref["f4c"][0] == T.cat_F4_lowrisk.values).all(), P   # same models as in RQ2
        lam, L, S, I = R13.lam_matrices(T, T.r.values, T.f_rt_chosen_cat.values, gt, R13.FB); o = np.argsort(L[:, tr].mean(1), kind="stable"); out[P] = {"base": float(L[len(lam) // 2 - 1][ct].mean())}
        for a, w in SEL:
            j, c = D.calibrate(L[:, ct], S[:, ct], I[:, ct], o, len(lam) // 2 - 1, lg[ct], a, prefer=w); g, m, t = lam[j]
            out[P][KEY(a, w)] = {"rule": int(j), "g": int(g), "fallback": m, "t": float(t) if np.isfinite(t) else str(t), "valid": c.valid, "design_effect": c.design_effect, "n": c.n_scenes, "drives": c.n_drives,
                                 "calibration_risk": float(L[j][ct].mean()), "calibration_interventions": float(I[j][ct].mean())}
            print(P, a, w, out[P][KEY(a, w)], flush=True)
        pickle.dump({"rm": rm, "cm": cm, "feats": feats, "gt": gt}, open(f"{ROOT}/results/cache/confirm_{P}.pkl", "wb"))
    json.dump(out, open(f"{ROOT}/results/p3/confirm_rules.json", "w"), indent=1); print("FREEZE_OK")


def evaluate(root):
    rules = json.load(open(f"{ROOT}/results/p3/confirm_rules.json")); parts = sorted(glob.glob(f"{root}/scores/part_*.csv.gz")); npz = sorted(glob.glob(f"{root}/npz/*.npz")); out = {}; d = PL.load_scores(parts, parts)
    used = json.load(open(f"{ROOT}/results/splits/log_partition.json")); assert not set(d.log_name.dropna().astype(str)) & (set(used["train_logs"]) | set(used["caltest_logs"])), "a navtest drive is among the new drives"
    for P in PL.PLANNERS:
        m = pickle.load(open(f"{ROOT}/results/cache/confirm_{P}.pkl", "rb")); T, _, _, _ = build(d, npz, P, risk_model=m["rm"], cand_model=m["cm"], feats=m["feats"]); lg = T.log_name.values.astype(str); u, inv = np.unique(lg, return_inverse=True); nl = np.bincount(inv)
        lam, L, S, I = R13.lam_matrices(T, T.r.values, T.f_rt_chosen_cat.values, m["gt"], R13.FB); B = np.random.default_rng(7).multinomial(len(u), np.ones(len(u)) / len(u), size=2000)
        f = T.f_rt_chosen_cat.values == 1; y = T.cat_chosen.values.astype(float); sc = T.score_chosen.values.astype(float); out[P] = {"n": len(T), "drives": len(u)}
        X = {KEY(a, w): (L[rules[P][KEY(a, w)]["rule"]], I[rules[P][KEY(a, w)]["rule"]], S[rules[P][KEY(a, w)]["rule"]]) for a, w in SEL}
        X["none"] = (y, np.zeros(len(y)), sc); X["rt_rule_F7"] = (np.where(f, T.cat_F7_rtsafe, y), f, np.where(f, T.score_F7_rtsafe, sc))
        for k, (l, i, s) in X.items():
            l = np.asarray(l, float); ci = np.quantile((B @ np.bincount(inv, weights=l)) / (B @ nl), [.025, .975]); out[P][k] = {"events": int(l.sum()), "risk": float(l.mean()), "ci95_drives": [float(c) for c in ci], "interventions": float(np.mean(i)), "score": float(np.mean(s))}
            print(P, k, out[P][k], flush=True)
        a = 0.03; out[P]["primary_confirmed"] = bool(out[P][KEY(a, "interventions")]["risk"] <= a)
    json.dump(out, open(f"{ROOT}/results/p3/confirm.json", "w"), indent=1); print("CONFIRM_OK")


if __name__ == "__main__": freeze() if sys.argv[1] == "freeze" else evaluate(sys.argv[2])
