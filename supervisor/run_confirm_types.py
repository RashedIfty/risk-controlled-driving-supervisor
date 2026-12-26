"""Collisions and departures separately on the new drives (3.18, exploratory). The frozen rules and models of 3.17 are only applied; nothing is selected here. Usage: python run_confirm_types.py <root>. Output: results/p3/confirm_types.json"""
import sys, json, glob, pickle
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pipeline as PL, run_rq13 as R13, run_confirm as RC
ROOT = RC.ROOT; COL = {"collision": "no_at_fault_collisions", "departure": "drivable_area_compliance"}
if __name__ == "__main__":
    root = sys.argv[1]; rules = json.load(open(f"{ROOT}/results/p3/confirm_rules.json")); old = json.load(open(f"{ROOT}/results/p3/confirm.json")); parts = sorted(glob.glob(f"{root}/scores/part_*.csv.gz")); npz = sorted(glob.glob(f"{root}/npz/*.npz")); d = PL.load_scores(parts, parts); out = {}; lab = (d["mode"] == "batch_nr").values
    for P in PL.PLANNERS:
        m = pickle.load(open(f"{ROOT}/results/cache/confirm_{P}.pkl", "rb")); E = {}; out[P] = {}
        for n, k in COL.items():
            e = d.copy(); e["cat"] = np.where(lab, (e[k] == 0).values.astype(int), e["cat"].values); T = RC.build(e, npz, P, risk_model=m["rm"], cand_model=m["cm"], feats=m["feats"])[0]; f = T.f_rt_chosen_cat.values == 1; L = R13.lam_matrices(T, T.r.values, T.f_rt_chosen_cat.values, m["gt"], R13.FB)[1]; y = T.cat_chosen.values.astype(float)
            E[n] = {"none": y, "rt_rule_F7": np.where(f, T.cat_F7_rtsafe, y), **{RC.KEY(a, w): L[rules[P][RC.KEY(a, w)]["rule"]].astype(float) for a, w in RC.SEL}}
        for k in E["collision"]:
            u = np.maximum(E["collision"][k], E["departure"][k]); assert int(u.sum()) == old[P][k]["events"], (P, k); out[P][k] = {n: {"events": int(E[n][k].sum()), "risk": float(E[n][k].mean())} for n in COL}
        print(P, out[P], flush=True)
    json.dump(out, open(f"{ROOT}/results/p3/confirm_types.json", "w"), indent=1); print("CTYPES_OK")
