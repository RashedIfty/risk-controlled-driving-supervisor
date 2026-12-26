"""Descriptive analysis for RQ1 (exploratory): type of the catastrophic plans and joint failures of planners and rule-based plans.
Uses only labels (non-reactive scoring) of the calibration and test scenes, so it does not depend on the run-time check. Output: results/p3/failure_types.json"""
import glob, json, pathlib
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parent.parent
PL = ["dd", "dp", "gtrs_dense", "hydra_mdp", "gtrs_aug"]; SH = ["pdm_closed", "brake_pdm_path"]
cols = ["token", "plan", "mode", "log_name", "no_at_fault_collisions", "drivable_area_compliance"]; want = {f"{p}_chosen": p for p in PL} | {s: s for s in SH}
d = pd.concat([(lambda x: x[(x["mode"] == "batch_nr") & x["plan"].isin(want)])(pd.read_csv(f, usecols=cols)) for f in sorted(glob.glob(str(ROOT/"results/p14b/q*/gtrs_scores_q*_parts/part_*.csv.gz")) or glob.glob(str(ROOT/"results/p14b/q*/**/part_*.csv.gz"), recursive=True))])
tr = json.load(open(ROOT/"results/splits/log_partition.json")); key = [k for k in tr if "train" in k and isinstance(tr[k], list)][0]
d = d[~d.log_name.isin(tr[key])]; assert not d.duplicated(["token", "plan"]).any()
col = (d.assign(v=d.no_at_fault_collisions == 0).pivot(index="token", columns="plan", values="v").rename(columns=want)); area = (d.assign(v=d.drivable_area_compliance == 0).pivot(index="token", columns="plan", values="v").rename(columns=want))
n = len(col); assert n == 8422 and not col.isna().any().any() and not area.isna().any().any(), n
col, area = col.astype(bool), area.astype(bool); cat = col | area; O = PL + SH
res = {"n_scenes": n, "types": {p: {"collision_only": int((col[p] & ~area[p]).sum()), "area_only": int((area[p] & ~col[p]).sum()), "both": int((col[p] & area[p]).sum())} for p in O},
       "joint": {a: {b: int((cat[a] & cat[b]).sum()) for b in O} for a in O}, "all_five_fail": int(cat[PL].all(axis=1).sum()), "any_of_five_fails": int(cat[PL].any(axis=1).sum())}
json.dump(res, open(ROOT/"results/p3/failure_types.json", "w"), indent=1); print(json.dumps(res["types"])); print(pd.DataFrame(res["joint"]).T); print({p: round(100*cat[p].mean(), 2) for p in O}, res["all_five_fail"], res["any_of_five_fails"])
