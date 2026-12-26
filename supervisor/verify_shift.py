"""Completeness of the degraded-input scores (no outcome is printed): errors, duplicates and missing values per folder, overlap between folders, and drives and scenes of the calibration/test pool per condition."""
import glob, json, os, pathlib, sys
import pandas as pd
R = pathlib.Path(__file__).resolve().parent.parent/"results"; ct = set(json.load(open(R/"splits/log_partition.json"))["caltest_logs"]); seen, cov, bad = {}, {}, 0
for d in sorted((R/"p23").glob("k*")):
    for v in sorted((d/"shift_scores").glob("*_parts")):
        c = v.name[:-6]; fs = sorted(v.glob("part_*.csv.gz")); h = pd.read_csv(fs[0], nrows=0).columns; use = [x for x in ("token", "plan", "mode", "planner", "log_name", "pdm_score") if x in h]
        x = pd.concat([pd.read_csv(f, usecols=use) for f in fs], ignore_index=True); k = [q for q in ("token", "plan", "mode", "planner") if q in use]
        e, du, mi = int((x.plan == "ERROR").sum()), int(x.duplicated(k).sum()), int(x.pdm_score.isna().sum()); x = x[x.log_name.isin(ct)]
        for p in ("dd", "dp", "gtrs_dense", "hydra_mdp"):
            t = set(x.token[(x["mode"] == "batch_nr") & (x.plan == f"{p}_chosen")]); o = t & set(seen.setdefault((c, p), {}))
            if o: bad += 1; print("OVERLAP", c, p, d.name, sorted({seen[c, p][q] for q in o}), len(o))
            seen[c, p].update({q: d.name for q in t}); cov.setdefault((c, p), set()).update(x.log_name[x.token.isin(t)])
        if e or du or mi: bad += 1; print("BAD", d.name, c, "errors", e, "duplicates", du, "missing", mi)
for k in sorted(seen): print(*k, "scenes", len(seen[k]), "drives", len(cov[k]))
assert seen and all(seen[k] for k in seen if k[0] != "clean"), "no scenes found"
print("VERIFY_OK" if not bad else f"{bad} problems")
