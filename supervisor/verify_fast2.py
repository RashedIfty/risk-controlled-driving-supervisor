"""Array version of the run-time check (FastRT2) against the exact check: equality of all values and time per decision (one process, one thread). Output: results/p26/verify_fast2.json"""
import glob, json, sys, numpy as np, pandas as pd
R = __file__.rsplit("/", 2)[0]; W = sys.argv[1] if len(sys.argv) > 1 else "fast2"      # fast2 (without map preparation) or fastmap (with map preparation)
e = pd.concat([pd.read_csv(f).assign(q=f[-14]) for f in sorted(glob.glob(f"{R}/results/p26/{W}/q*/compare2_q?_equality.csv"))]); t = pd.concat([pd.read_csv(f).assign(acc=f.split("/")[-2]) for f in sorted(glob.glob(f"{R}/results/p26/{W}/q*/compare2_q?.csv"))])
out = {"values_compared": int(e.n.sum()), "different": int(e.n_different.sum()), "max_diff": float(e.max_diff.max()), "max_state_diff": float(e.state_diff.max()), "scenes": int(e.token.nunique())}
print(out); print(e.groupby("metric")[["n", "n_different", "max_diff"]].agg({"n": "sum", "n_different": "sum", "max_diff": "max"}))
t["total"] = t[["t_match", "t_prep", "t_sim", "t_check"]].sum(axis=1); parts = [c for c in t if c.startswith("p_")]; out["time"] = {}
for (m, k), g in t.groupby(["mode", "kind"]): x = g.total; out["time"][f"{m}|{k}"] = {"decisions": len(g), "median": float(x.median()), "p95": float(x.quantile(.95)), "p99": float(x.quantile(.99)), "max": float(x.max()), "share_within_0.5s": float((x <= .5).mean()), **{c: float(g[c].median()) for c in ["t_match", "t_prep", "t_sim", "t_check"] + (parts if k == "fast2" else [])}}
out["by_account"] = {a: {"median": float(g.total.median()), "p95": float(g.total.quantile(.95)), "max": float(g.total.max())} for a, g in t[(t.kind == "fast2") & (t["mode"] == "rt_cv")].groupby("acc")}
if "t_map" in t: g = t[t.kind == "fast2"].t_map; out["map_preparation"] = {"median": float(g.median()), "p95": float(g.quantile(.95)), "max": float(g.max())}
json.dump(out, open(f"{R}/results/p26/verify_{W}.json", "w"), indent=1); print(json.dumps({k: {a: round(b, 4) for a, b in v.items()} for k, v in out["time"].items()}, indent=0)); print(out["by_account"])
