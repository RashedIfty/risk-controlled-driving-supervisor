"""Test of the scores of the check with wrong inputs (3.18): complete, no error, no duplicate; the reference without errors must equal the stored check. Prints no outcome.
Usage: python verify_pert.py <folder with *_parts> [--partial]"""
import sys, glob, json
import pandas as pd, numpy as np
ROOT = __file__.rsplit("/", 2)[0]; D = sys.argv[1]; part = "--partial" in sys.argv; K = ["planner", "token", "plan"]; V = ["no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "driving_direction_compliance", "ego_progress", "history_comfort", "pdm_score"]
rd = lambda fs, f=lambda x: x: pd.concat([f(pd.read_csv(p, low_memory=False)) for p in fs], ignore_index=True); d = rd(sorted(glob.glob(f"{D}/**/part_*.csv.gz", recursive=True)))
n = d[d["mode"] != "rt_ref"].token.nunique(); err = int((d.plan == "ERROR").sum()); print("rows", len(d), "scenes", n, "errors", err); [print(x) for x in d.get("err", pd.Series(dtype=str)).dropna().head(2)]
d = d[d.plan != "ERROR"]; g = d.groupby("mode", observed=True); print("modes", g.token.nunique().to_dict(), "plans per batch", d.groupby(["mode", "planner", "token"]).size().unique(), "planning models", d.planner.nunique(), "missing", int(d[V].isna().sum().sum()), "duplicates", int(d.duplicated(K + ["mode"]).sum()))
r = d[d["mode"] == "rt_ref"]; tk = set(r.token); keep = lambda x: x[x.token.isin(tk) & (x["mode"] == "rt_cv")][K + V]
s = rd(sorted(glob.glob(f"{ROOT}/results/p26/q*/rt_q*_parts/part_*.csv.gz")), keep); f = rd(sorted(glob.glob(f"{ROOT}/results/p26/fix/q*/rtfix_q*_parts/part_*.csv.gz")), keep); s = pd.concat([s[~s.token.isin(set(f.token))], f]); m = r[K + V].merge(s, on=K, suffixes=("", "_s"), validate="1:1"); assert len(m) == len(r)
df = {v: int((np.abs(m[v] - m[v + "_s"]) > 1e-6).sum()) for v in V}; print("reference rows", len(m), "different from the stored check", df)
c = lambda x: ((x.no_at_fault_collisions == 0) | (x.drivable_area_compliance == 0)).astype(int); w = d.assign(c=c(d)).pivot_table(index=K, columns="mode", values="c", observed=True).dropna(); print("share of plans whose flag changes (reference scenes)", {k: round(float((w[k] != w.rt_ref).mean()), 4) for k in w if k != "rt_ref"})
ok = err == 0 and sum(df.values()) == 0 and not d[V].isna().any().any() and not d.duplicated(K + ["mode"]).any() and (part or (n == 12146 and all(x == 12146 for k, x in g.token.nunique().items() if k != "rt_ref"))); print("PERT_OK" if ok else "PROBLEM")
