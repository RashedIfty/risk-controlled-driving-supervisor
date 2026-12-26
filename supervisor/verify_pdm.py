"""Time per decision including the PDM-Closed plan (p40) and the check (p39) on the same scenes. Rule fixed in ANALYSIS_PLAN.md on 2026-12-24 before the measurement:
first computation of each scene, map of the surroundings + proposals and selection + check + 21 ms within 0.5 s in at least 99 % of the decisions; the first scene of each city is excluded. Output: results/p26/verify_pdm.json"""
import glob, json, pandas as pd
R = __file__.rsplit("/", 2)[0]; q = lambda x: {"median": x.median(), "p95": x.quantile(.95), "p99": x.quantile(.99), "max": x.max(), "share_within_0.5s": (x <= .5).mean()}
p = pd.concat([pd.read_csv(f, names=["token", "city", "run", "init", "route", "map", "plan"]).assign(acc=f.split("/")[-2]) for f in sorted(glob.glob(f"{R}/results/p26/pdm/q*/pdm_time_q?.csv"))]); p["pdm"] = p["map"] + p["plan"]; assert p.acc.nunique() == 4 and p.token.nunique() == 1000
c = p[p.run == "cold"].copy(); c["first"] = ~c.duplicated(["acc", "city"]); w = p[p.run == "warm"]
t = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/results/p26/gc/q*/compare3_q?.csv"))]); t["check"] = t[["t_match", "t_prep", "t_sim", "t_check", "t_gc", "t_map"]].sum(axis=1); out = {"first_scenes_excluded": int(c["first"].sum())}
for n, d in (("cold", c[~c["first"]]), ("warm", w)): out[n] = {k: q(d[k]) for k in ("init", "route", "map", "plan", "pdm")}
for m in ("rt_cv", "rt_cv_perc"):
    for n, d in (("cold", c[~c["first"]]), ("warm", w)):
        x = t[(t["mode"] == m) & (t.kind == "fast2gc")].merge(d[["token", "pdm"]], on="token"); x = x.assign(total=x.pdm + x.check + .021); out[f"total|{m}|{n}"] = {"decisions": len(x), **q(x.total), "by_account": x.merge(p[["token", "acc"]].drop_duplicates(), on="token").groupby("acc").total.apply(lambda y: round(float((y <= .5).mean()), 3)).to_dict()}
out["target_met"] = bool(out["total|rt_cv|cold"]["share_within_0.5s"] >= .99); json.dump(out, open(f"{R}/results/p26/verify_pdm.json", "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=lambda v: round(float(v), 4)))
