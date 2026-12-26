"""Model selection on the TRAINING POOL ONLY (Section 3.12): 5-fold log-grouped CV, AUPR, HistGradientBoosting vs MLP,
per planner, with all f_* features (planner outputs + run-time check). Writes results/p24/model_selection.json."""
import sys, json, glob
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pipeline as PL, run_rq as RR

ROOT = __file__.rsplit("/", 2)[0]
part = json.load(open(f"{ROOT}/results/splits/log_partition.json")); train_logs = set(part["train_logs"])
d = PL.load_clean()
npzs = sorted(glob.glob(f"{ROOT}/results/p14b/q*/gtrs_q*.npz")) + sorted(glob.glob(f"{ROOT}/results/p13a/dd_q*.npz"))
models = {"hgb": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0),
          "mlp": lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=400, early_stopping=True, random_state=0))}
out = {}
for P in PL.PLANNERS:
    T, C = PL.planner_table(d, P); T = T.join(RR.planner_features(npzs, P), how="left")
    T = T[T.log_name.isin(train_logs)]
    feats = [c for c in T.columns if c.startswith("f_")]; X = T[feats].fillna(-1).values; y = T.cat_chosen.values.astype(int); g = T.log_name.values
    oof = {m: np.zeros(len(y)) for m in models}
    for tr, te in GroupKFold(5).split(X, y, g):
        for m, mk in models.items(): oof[m][te] = mk().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    rt = T.f_rt_chosen_cat.values
    out[P] = {"n": int(len(y)), "n_cat": int(y.sum()), "base_rate": float(y.mean()), "n_features": len(feats),
              **{m: {"aupr": float(average_precision_score(y, oof[m])), "auroc": float(roc_auc_score(y, oof[m]))} for m in models},
              "rt_check_only": {"aupr": float(average_precision_score(y, rt)), "auroc": float(roc_auc_score(y, rt))},
              "selected": max(models, key=lambda m: average_precision_score(y, oof[m]))}
    print(P, json.dumps(out[P]))
json.dump(out, open(f"{ROOT}/results/p24/model_selection.json", "w"), indent=1)
