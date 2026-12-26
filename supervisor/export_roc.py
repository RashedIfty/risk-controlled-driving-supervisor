"""ROC curves of the risk scores on the calibration and test pool (figure of the manuscript; no new analysis).
Scores: ours (risk model, replicate 0 of build_cache.py), own (planner's confidence), dispersion; the run-time flag is one operating point.
The AUROC of every curve is compared with results/p3/extra_<P>.json.   Output: results/p3/roc.json"""
import json, pickle
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score
ROOT = __file__.rsplit("/", 2)[0]; GRID = np.round(np.concatenate([np.linspace(0, .1, 41), np.linspace(.1, 1, 91)[1:]]), 6); out = {}
for P in ("dd", "dp", "gtrs_dense", "hydra_mdp", "gtrs_aug"):
    c = pickle.load(open(f"{ROOT}/results/cache/clean_{P}.pkl", "rb")); ct = ~c["tr"]; y = c["T"].cat_chosen.values[ct].astype(int); f = c["T"].f_rt_chosen_cat.values[ct].astype(int)
    ref = json.load(open(f"{ROOT}/results/p3/extra_{P}.json"))["ranking"]; out[P] = {"n": len(y), "events": int(y.sum()), "fpr": GRID.tolist(), "flag": {"fpr": float(f[y == 0].mean()), "tpr": float(f[y == 1].mean())}}
    for name, key, s in (("ours", "ours", c["r"][0][ct]), ("own", "own_score", c["own"][ct]), ("dispersion", "dispersion", c["disp"][ct])):
        a = float(roc_auc_score(y, s)); x, t, _ = roc_curve(y, s, drop_intermediate=False)
        # highest true positive rate reached at a false positive rate of at most g, with linear interpolation between the curve points
        out[P][name] = {"auroc": a, "tpr": np.interp(GRID, x, t).tolist()}
        rk = ref.get(key) or ref.get("own"); print(P, name, round(a, 6), "stored", None if rk is None else round(rk["auroc"], 6), flush=True)
        if rk is not None: assert abs(a - rk["auroc"]) < 1e-9, (P, name)
json.dump(out, open(f"{ROOT}/results/p3/roc.json", "w")); print("ROC_OK")
