"""RQ4 (pre-specified H4): cross-planner transfer of the risk model. Leave-one-planner-out over the four non-DP planners.
Planner-agnostic features only (run-time check features + ego speed; planner-specific 'own' scores are excluded because
their meaning differs between planners). Train on the training pool of the other three planners, evaluate AUROC/AUPR on the
held-out planner's calibration+test pool; compare with the in-planner model (same features, its own training pool).
Also: revised LTT (3.13) at alpha = 2% with the transferred risk score (order from the held-out planner's training pool).
Output: results/p3/rq4_transfer.json"""
import os, sys, json, glob
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pipeline as PL, run_rq13 as R13, dev_revision as DV

ROOT = __file__.rsplit("/", 2)[0]
HGB = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)
FIVE = os.environ.get("FIVE") == "1"; PLS = ["dd", "gtrs_dense", "hydra_mdp", "gtrs_aug"] + (["dp"] if FIVE else [])      # FIVE: exploratory version with GTRS-DP, output rq4_transfer5.json


def main():
    part = json.load(open(f"{ROOT}/results/splits/log_partition.json")); trl, ctl = set(part["train_logs"]), set(part["caltest_logs"])
    d = PL.load_clean()
    npzs = sorted(glob.glob(f"{ROOT}/results/p14b/q*/gtrs_q*.npz")) + sorted(glob.glob(f"{ROOT}/results/p13a/dd_q*.npz"))
    tabs = {}
    for P in PLS:
        T, _ = PL.planner_table(d, P); tabs[P] = T
    feats = sorted(c for c in tabs["dd"].columns if c.startswith("f_rt_") or c == "f_v0")
    res = {"features": feats}
    for P in PLS:
        tgt = tabs[P]; tr = tgt.log_name.isin(trl).values; ct = tgt.log_name.isin(ctl).values
        Xt, yt = tgt[feats].fillna(-1).values, tgt.cat_chosen.values.astype(int)
        src = pd.concat([tabs[Q][tabs[Q].log_name.isin(trl)] for Q in PLS if Q != P])
        m_tr = HGB().fit(src[feats].fillna(-1).values, src.cat_chosen.values.astype(int))
        m_in = HGB().fit(Xt[tr], yt[tr])
        r_tr, r_in = m_tr.predict_proba(Xt)[:, 1], m_in.predict_proba(Xt)[:, 1]
        res[P] = {"n_caltest": int(ct.sum()), "base": float(yt[ct].mean()),
                  "auroc_transfer": float(roc_auc_score(yt[ct], r_tr[ct])), "auroc_inplanner": float(roc_auc_score(yt[ct], r_in[ct])),
                  "aupr_transfer": float(average_precision_score(yt[ct], r_tr[ct])), "aupr_inplanner": float(average_precision_score(yt[ct], r_in[ct]))}
        res[P]["auroc_loss"] = res[P]["auroc_inplanner"] - res[P]["auroc_transfer"]; res[P]["H4_met"] = bool(res[P]["auroc_loss"] <= 0.05)
        print(P, json.dumps(res[P]), flush=True)
    json.dump(res, open(f"{ROOT}/results/p3/rq4_transfer{5 if FIVE else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
