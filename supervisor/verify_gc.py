"""Last speed test (p39): equality of all values, garbage-collection pauses and time per decision. Rule fixed before the run: at least 99 % of the decisions with all objects within 0.5 s,
version "fast2gc", including the collection after the decision. Output: results/p26/verify_gc.json"""
import glob, json, pandas as pd
R = __file__.rsplit("/", 2)[0]; F = sorted(glob.glob(f"{R}/results/p26/gc/q*/compare3_q?.csv")); e = pd.concat([pd.read_csv(f.replace(".csv", "_equality.csv")) for f in F]); t = pd.concat([pd.read_csv(f).assign(acc=f.split("/")[-2]) for f in F])
old = {x for f in glob.glob(f"{R}/results/p26/fast*/q*/compare2_q?.csv") for x in pd.read_csv(f, usecols=["token"]).token}; assert len(F) == 4 and not old & set(t.token), "missing account or repeated scenes"
t["total"] = t[["t_match", "t_prep", "t_sim", "t_check", "t_gc"]].sum(axis=1); out = {"scenes": int(t.token.nunique()), "values_compared": int(e.n.sum()), "different": int(e.n_different.sum()), "max_state_diff": float(e.state_diff.max()), "time": {}}
for (m, k), g in t.groupby(["mode", "kind"]):
    x = g.total; s = x > .5
    out["time"][f"{m}|{k}"] = {"decisions": len(g), "median": x.median(), "p95": x.quantile(.95), "p99": x.quantile(.99), "max": x.max(), "share_within_0.5s": (x <= .5).mean(), "slow": int(s.sum()), "slow_with_pause_over_0.1s": int((g.t_pause[s] > .1).sum()),
        "share_within_without_pause": ((x - g.t_pause) <= .5).mean(), "max_pause": g.t_pause.max(), "t_gc_median": g.t_gc.median(), "t_gc_max": g.t_gc.max(), "map_median": g.t_map.median(), "map_max": g.t_map.max(), "by_account": g.groupby("acc").total.apply(lambda y: round(float((y <= .5).mean()), 4)).to_dict()}
out["target_met"] = bool(out["time"]["rt_cv|fast2gc"]["share_within_0.5s"] >= .99); json.dump(out, open(f"{R}/results/p26/verify_gc.json", "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
