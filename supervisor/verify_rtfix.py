"""Checks of the run-time check without the traffic light rule (p28) and comparison of the fast with the exact check. Output: results/p26/verify_fix.json"""
import glob, json, pathlib
import numpy as np, pandas as pd
R = pathlib.Path(__file__).resolve().parent.parent/"results/p26"; K = ["planner", "mode", "token", "plan"]; F = ["no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance", "time_to_collision_within_bound"]
rd = lambda pat: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(R/pat)))], ignore_index=True)
n = rd("fix/q*/rtfix_q*_parts/part_*.csv.gz"); need = set(sum(json.load(open(R/"tl_tokens.json")).values(), [])); o = {}
o["fix"] = {"rows": len(n), "scenes": n.token.nunique(), "scenes_expected": set(n.token) == need, "errors": int((n.plan == "ERROR").sum()), "duplicates": int(n.duplicated(K).sum()), "human_rows": int((n.plan == "human").sum()), "missing": int(n[F + ["pdm_score", "ego_progress"]].isna().sum().sum()), "plans_per_batch": sorted(map(int, set(n.groupby(K[:3]).size())))}
a = rd("q*/rt_q*_parts/part_*.csv.gz"); a = a[a.token.isin(need)]; m = n.merge(a, on=K, suffixes=("", "_old"), validate="one_to_one"); assert len(m) == len(n) == len(a)
tl = [c for c in n.columns if "traffic_light" in c]; o["traffic_light_columns"] = {c: sorted(map(float, n[c].dropna().unique())) for c in tl}
o["different_rows"] = {k: int((~np.isclose(m[k], m[k + "_old"], atol=1e-6)).sum()) for k in F + ["ego_progress", "pdm_score"]}
if tl:
    red = m[tl[0] + "_old"] == 0; b = red.groupby([m.planner, m["mode"], m.token]).transform("any"); d = ~np.isclose(m.pdm_score, m.pdm_score_old, atol=1e-6)
    o["batches_without_red_light_violation"] = {"rows": int((~b).sum()), "different_scores": int((d & ~b).sum())}; o["rows_red_light_violation_before"] = int(red.sum())
q = rd("fix/q*/compare_q*_equality.csv"); o["fast_vs_exact"] = {"values": int(q.n.sum()), "different": int(q.n_different.sum()), "by_metric": {k: int(v) for k, v in q.groupby("metric").n_different.sum().items()}, "max_diff": float(q.max_diff.max())}
t = rd("fix/q*/compare_q[0-9].csv"); t["total"] = t.t_prep + t.t_sim + t.t_check
o["time"] = {f"{k}/{c}": {"n": len(g), "median": g.total.median(), "p95": g.total.quantile(.95), "max": g.total.max(), "share_within_0.5s": float((g.total <= .5).mean()), "median_prep": g.t_prep.median(), "median_sim": g.t_sim.median(), "median_check": g.t_check.median(), "p95_check": g.t_check.quantile(.95)} for (k, c), g in t.groupby(["kind", "mode"])}
o["time_by_account_fast_all_objects"] = {pathlib.Path(f).stem: float((lambda g: (g.t_prep + g.t_sim + g.t_check).median())(pd.read_csv(f).query("kind == 'fast' and mode == 'rt_cv'"))) for f in sorted(glob.glob(str(R/"fix/q*/compare_q[0-9].csv")))}
json.dump(o, open(R/"verify_fix.json", "w"), indent=1); print(json.dumps(o, indent=1))
