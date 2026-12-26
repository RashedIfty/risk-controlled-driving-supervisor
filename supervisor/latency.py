"""Supervisor latency. (a) run-time check: recorded t_rt / t_batch of the Kaggle scoring runs (1 CPU process, all planners' plans in one batch: an upper
bound for one planner); (b) risk model and F4 candidate model, single-scene prediction on this machine. Output results/p3/latency.json"""
import sys, glob, json, time, pickle, platform
import numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0]); import run_rq13 as R13
ROOT = __file__.rsplit("/", 2)[0]
d = pd.concat([pd.read_csv(f, usecols=["token", "mode", "t_batch", "t_rt"]) for f in sorted(glob.glob(f"{ROOT}/results/p14b/q*/*_parts/part_*.csv.gz"))[::6]])
n = d[d["mode"] == "rt_cv"].groupby("token").size(); t = d.drop_duplicates("token").set_index("token"); q = lambda x: {"p50": float(np.quantile(x, .5)), "p95": float(np.quantile(x, .95)), "p99": float(np.quantile(x, .99))}
c = pickle.load(open(f"{ROOT}/results/cache/clean_dd.pkl", "rb")); X = c["T"][c["feats"]].fillna(-1).values; y = c["T"].cat_chosen.values.astype(int)
m = R13.HGB().fit(X[c["tr"]], y[c["tr"]]); ts = []
for i in range(300): t0 = time.perf_counter(); m.predict_proba(X[i:i + 1]); ts.append(time.perf_counter() - t0)
r = {"n_scenes": int(len(t)), "plans_per_batch_median": float(n.median()), "rt_check_s": q(t.t_rt.dropna()), "simulate_plus_label_scoring_s": q(t.t_batch.dropna()), "risk_model_s": q(np.array(ts[20:])), "machine_b": platform.machine()}
json.dump(r, open(f"{ROOT}/results/p3/latency.json", "w"), indent=1); print(json.dumps(r))
