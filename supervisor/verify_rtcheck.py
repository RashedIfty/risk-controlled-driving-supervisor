"""Checks of the corrected run-time check (one batch per planner, no human trajectory) before use. Output: results/p26/verify.json"""
import glob, json, pathlib
import numpy as np, pandas as pd
R = pathlib.Path(__file__).resolve().parent.parent/"results"; K = ["no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance", "time_to_collision_within_bound", "ego_progress", "pdm_score"]; PL = ["dd", "dp", "gtrs_dense", "hydra_mdp", "gtrs_aug"]
n = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(R/"p26/q*/rt_q*_parts/part_*.csv.gz")))], ignore_index=True)
lp = json.load(open(R/"splits/log_partition.json")); ct = set(lp["caltest_logs"]); o = {"rows": len(n), "errors": int((n.plan == "ERROR").sum()), "duplicates": int(n.duplicated(["planner", "mode", "token", "plan"]).sum()), "human_rows": int((n.plan == "human").sum()), "missing_values": int(n[K].isna().sum().sum())}
g = n.groupby(["planner", "mode"]); o["scenes"] = {f"{a}/{b}": int(v) for (a, b), v in g.token.nunique().items()}; o["plans_per_scene"] = sorted(set(n.groupby(["planner", "mode", "token"]).size()))
q = []
for f in sorted(glob.glob(str(R/"p14b/q*/gtrs_scores_q*_parts/part_*.csv.gz"))):
    x = pd.read_csv(f, usecols=["token", "plan", "mode"] + K); q.append(x[(x["mode"] == "rt_cv") & (x.plan != "human")].drop(columns="mode"))
q = pd.concat(q, ignore_index=True); m = n[n["mode"] == "rt_cv"].merge(q, on=["token", "plan"], suffixes=("", "_first"), how="left", validate="many_to_one")
o["compared"] = len(m); o["unmatched"] = int(m.pdm_score_first.isna().sum()); o["different_rows"] = {k: int((~np.isclose(m[k], m[k + "_first"], atol=1e-6)).sum()) for k in K}; o["mean_abs_diff"] = {k: float((m[k] - m[k + "_first"]).abs().mean()) for k in K}
c = n[[a == f"{b}_chosen" for a, b in zip(n.plan, n.planner)]].copy(); c["flag"] = (c.no_at_fault_collisions == 0) | (c.drivable_area_compliance == 0); w = c.pivot(index=["planner", "token"], columns="mode", values="flag")
o["detected_vs_all_flag_agreement"] = float((w.rt_cv == w.rt_cv_perc).mean()); o["flag_rate"] = {p: {k: round(100 * float(w.loc[p][k].mean()), 2) for k in w} for p in PL}
b = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(R/"p26/q*/bench_q*.csv")))]); o["bench_columns"] = list(b.columns); o["bench_rows"] = len(b)
json.dump(o, open(R/"p26/verify.json", "w"), indent=1, default=int); print(json.dumps(o, indent=1, default=int)); print(b.describe(percentiles=[.5, .95]).round(3).to_string())
