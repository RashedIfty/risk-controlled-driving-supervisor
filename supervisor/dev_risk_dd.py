"""Development of the DiffusionDrive risk model on the TRAINING POOL ONLY (41 logs; Section 3.12).
5-fold log-grouped cross-validation; compares the learned risk model with the planner's own confidence."""
import glob, json, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import features as F

ROOT = __file__.rsplit("/", 2)[0]
part = json.load(open(f"{ROOT}/results/splits/log_partition.json")); train_logs = set(part["train_logs"])
sc = pd.concat([pd.read_csv(f, usecols=["token", "plan", "mode", "log_name", "no_at_fault_collisions", "drivable_area_compliance"])
                for f in sorted(glob.glob(f"{ROOT}/results/p13a/scores_q*.csv.gz"))])
lab = sc[(sc["mode"] == "batch_nr") & (sc.plan == "dd_chosen")].set_index("token")
lab["cat"] = ((lab.no_at_fault_collisions == 0) | (lab.drivable_area_compliance == 0)).astype(int)
Xs, ys, gs = [], [], []
for f in sorted(glob.glob(f"{ROOT}/results/p13a/dd_q*.npz")):
    z = np.load(f); tok = z["token"].astype(str)
    keep = np.array([t in lab.index and lab.loc[t, "log_name"] in train_logs for t in tok])
    sub = {k: z[k][keep] for k in z.files}
    X, names = F.to_matrix(F.diffusiondrive(sub)); Xs.append(X)
    ys.append(lab.loc[tok[keep], "cat"].values); gs.append(lab.loc[tok[keep], "log_name"].values)
X = np.concatenate(Xs); y = np.concatenate(ys); g = np.concatenate(gs)
print(f"training pool: {len(y)} scenes, {len(set(g))} logs, {y.sum()} catastrophic ({y.mean():.2%}), {X.shape[1]} features")
models = {"hgb": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0),
          "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))}
oof = {m: np.zeros(len(y)) for m in models}
for tr, te in GroupKFold(5).split(X, y, g):
    for m, mk in models.items():
        oof[m][te] = mk().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
own = 1 - X[:, names.index("own_top_prob")]
res = {"n": int(len(y)), "n_cat": int(y.sum()), "n_logs": int(len(set(g))), "features": names,
       "own_confidence": {"auroc": roc_auc_score(y, own), "aupr": average_precision_score(y, own)}}
for m in models:
    res[m] = {"auroc": roc_auc_score(y, oof[m]), "aupr": average_precision_score(y, oof[m])}
hgb = models["hgb"]().fit(X, y)
from sklearn.inspection import permutation_importance
pi = permutation_importance(hgb, X, y, scoring="average_precision", n_repeats=5, random_state=0)
res["top_features_perm_aupr"] = sorted(zip(names, pi.importances_mean.round(4)), key=lambda t: -t[1])[:10]
print(json.dumps(res, indent=1, default=float))
json.dump(res, open(f"{ROOT}/results/p24/dev_risk_dd_trainpool.json", "w"), indent=1, default=float)
