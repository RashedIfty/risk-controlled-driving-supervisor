"""Main experiment pipeline (Sections 3.12 and the 2026-12-22 run-time-check deviation).

Builds, per planner, a scene table with:
  labels  : cat (NC==0 or DAC==0, batched non-reactive) and score (batched pdm_score, same normalisation for all
            executable plans of a scene) for the chosen plan and every fallback F1..F5
  features: output-only planner features + run-time check (rt_cv) features of the chosen plan and the candidates
F4 (lowest predicted-risk candidate) needs a candidate-level risk model, trained on the training pool only.
F5 (best candidate passing the run-time check) needs no learning.
"""
from __future__ import annotations

import glob, json, os
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = __file__.rsplit("/", 2)[0]
PLANNERS = ["dd", "dp", "gtrs_dense", "hydra_mdp", "gtrs_aug"]
RT_COLS = ["no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "ego_progress",
           "driving_direction_compliance", "pdm_score"]


def load_scores(paths, rt_paths=None, rt_mode="rt_cv", fix_paths=()):
    """rt_paths: score files of the corrected run-time check (one batch per planner, column 'planner'; log 2026-12-23). Their rows replace the rt_cv rows of the first check.
    fix_paths: files whose scenes replace the same scenes of rt_paths (check without the traffic light rule). rt_mode: 'rt_cv' (all current objects) or 'rt_cv_perc' (detected objects only). Without rt_paths the first check is used."""
    if rt_paths is not None:
        assert len(rt_paths), "no files of the corrected check"
        lab = load_scores(paths); lab = lab[lab["mode"] == "batch_nr"].astype({"plan": str, "mode": str}).assign(planner="")
        c = ["token", "plan", "mode", "planner", "log_name", "v0"] + RT_COLS; read = lambda ps: pd.concat([x[x["mode"] == rt_mode] for x in (pd.read_csv(p, usecols=c) for p in ps)], ignore_index=True); rt = read(rt_paths)
        if len(fix_paths):
            fx = read(fix_paths); n0 = len(rt); assert set(fx.token) <= set(rt.token) and not (fx.plan == "ERROR").any(); rt = pd.concat([rt[~rt.token.isin(set(fx.token))], fx], ignore_index=True); assert len(rt) == n0, "a replaced scene is incomplete"
        assert not (rt.plan == "ERROR").any() and not rt.duplicated(["planner", "token", "plan"]).any(); rt["mode"] = "rt_cv"
        for k in RT_COLS: rt[k] = rt[k].astype("float32")
        rt["cat"] = ((rt.no_at_fault_collisions == 0) | (rt.drivable_area_compliance == 0)).astype(int); d = pd.concat([lab, rt[lab.columns]], ignore_index=True)
        for k in ("plan", "mode", "planner"): d[k] = d[k].astype("category")
        return d
    cols = ["token", "plan", "mode", "log_name", "v0"] + RT_COLS
    d = pd.concat([pd.read_csv(p, usecols=lambda c: c in cols, dtype={"mode": "category", "plan": "category"}) for p in paths], ignore_index=True)
    d = d[d["mode"].isin(["batch_nr", "rt_cv"])].copy()          # pairwise/reactive rows are not needed for the supervisor tables
    for c in RT_COLS: d[c] = d[c].astype("float32")
    d = d[d.plan != "ERROR"]
    d["cat"] = ((d.no_at_fault_collisions == 0) | (d.drivable_area_compliance == 0)).astype(int)
    return d


def load_clean():
    """Scores of all navtest scenes with the corrected run-time check (default). Environment variables: RT_CHECK=first uses the first check (log 2026-12-23, D-6);
    RT_MODE=rt_cv_perc uses the check that sees only the detected objects (D-3)."""
    lab = sorted(glob.glob(f"{ROOT}/results/p14b/q*/gtrs_scores_q*_parts/part_*.csv.gz"))
    if os.environ.get("RT_CHECK", "corrected") == "first": return load_scores(lab)
    if os.environ.get("RT_MODE", "").startswith("rt_p_"): return load_scores(lab, sorted(glob.glob(f"{ROOT}/results/p44/q*/pert_q*_parts/part_*.csv.gz")), os.environ["RT_MODE"])      # check with wrong inputs (3.18)
    fix = sorted(glob.glob(f"{ROOT}/results/p26/fix/q*/rtfix_q*_parts/part_*.csv.gz")); need = set(sum(json.load(open(f"{ROOT}/results/p26/tl_tokens.json")).values(), []))
    have = set().union(*(set(pd.read_csv(f, usecols=["token"]).token) for f in fix)) if fix else set(); assert have == need, f"check without the traffic light rule is missing for {len(need - have)} scenes"
    return load_scores(lab, sorted(glob.glob(f"{ROOT}/results/p26/q*/rt_q*_parts/part_*.csv.gz")), os.environ.get("RT_MODE", "rt_cv"), fix)


def wide(d, mode, prefix):
    x = d[d["mode"] == mode].pivot_table(index="token", columns="plan", values=["cat", "pdm_score"] + RT_COLS[:-1], observed=True)
    x.columns = [f"{prefix}{a}|{b}" for a, b in x.columns]
    return x


_WCACHE = {}


SHARED_PLANS = ("pdm_closed", "human", "brake_pdm_path")


def wide_both(d, P):
    """Wide label and run-time tables for planner P only (its own plans + shared references), cached per planner."""
    key = (id(d), P)
    if key not in _WCACHE:
        _WCACHE.clear()
        plans = d["plan"].astype(str)
        keep = plans.str.startswith(P + "_") | plans.isin(SHARED_PLANS)
        if "planner" in d: keep &= d["planner"].isin(["", P])                  # corrected check: only the batch of this planner
        sub = d[keep].copy()
        if P == "dp":      # 'dp_' must not match other planners; all names are '<planner>_...' so prefix is exact
            pass
        sub["plan"] = sub["plan"].astype(str)
        _WCACHE[key] = wide(sub, "batch_nr", "lab_").join(wide(sub, "rt_cv", "rt_"), how="inner")
    return _WCACHE[key]


def planner_table(d, P, K=20):
    """One row per scene for planner P: labels of chosen + fallbacks, and run-time check features."""
    WB = wide_both(d, P); lab = WB; rt = WB
    cands = [f"{P}_cand_{k:02d}" for k in range(K)]
    need = [f"lab_cat|{P}_chosen", f"rt_cat|{P}_chosen"]
    T = WB.dropna(subset=[c for c in need if c in WB.columns])
    out = pd.DataFrame(index=T.index)
    out["log_name"] = d.drop_duplicates("token").set_index("token").loc[out.index, "log_name"]
    out["v0"] = d.drop_duplicates("token").set_index("token").loc[out.index, "v0"]
    # labels
    out["cat_chosen"] = T[f"lab_cat|{P}_chosen"]; out["score_chosen"] = T[f"lab_pdm_score|{P}_chosen"]
    fb = {"F1_pdm": "pdm_closed", "F2_brake_chosen": f"{P}_brake_chosen_path", "F3_brake_pdm": "brake_pdm_path"}
    for name, plan in fb.items():
        if f"lab_cat|{plan}" in T:
            out[f"cat_{name}"] = T[f"lab_cat|{plan}"]; out[f"score_{name}"] = T[f"lab_pdm_score|{plan}"]
    # F5: best candidate (top-K, PDM-Closed, braking plans) passing the run-time check; else braking along the chosen path
    pool = cands + ["pdm_closed", f"{P}_brake_chosen_path", "brake_pdm_path"]
    pool = [p for p in pool if f"rt_cat|{p}" in T]
    rt_ok = np.stack([(T[f"rt_cat|{p}"] == 0).values for p in pool], 1)
    rt_sc = np.stack([T[f"rt_pdm_score|{p}"].values for p in pool], 1)
    pick = np.where(rt_ok.any(1), np.argmax(np.where(rt_ok, rt_sc, -np.inf), 1), pool.index(f"{P}_brake_chosen_path"))
    lab_cat = np.stack([T[f"lab_cat|{p}"].values for p in pool], 1); lab_sc = np.stack([T[f"lab_pdm_score|{p}"].values for p in pool], 1)
    out["cat_F5_rtbest"] = lab_cat[np.arange(len(T)), pick]; out["score_F5_rtbest"] = lab_sc[np.arange(len(T)), pick]
    # run-time check features of the chosen plan and of the candidate set
    for c in ["cat", "pdm_score", "no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "ego_progress", "driving_direction_compliance"]:
        out[f"f_rt_chosen_{c}"] = T[f"rt_{c}|{P}_chosen"]
    cc = [p for p in cands if f"rt_cat|{p}" in T]
    if cc:
        rc = np.stack([T[f"rt_cat|{p}"].values for p in cc], 1); rs = np.stack([T[f"rt_pdm_score|{p}"].values for p in cc], 1)
        out["f_rt_cand_frac_fail"] = rc.mean(1); out["f_rt_cand_best_score"] = rs.max(1); out["f_rt_cand_mean_score"] = rs.mean(1)
        out["f_rt_gap_best_minus_chosen"] = rs.max(1) - out["f_rt_chosen_pdm_score"].values
    out["f_rt_pdm_cat"] = T["rt_cat|pdm_closed"]; out["f_rt_pdm_score"] = T["rt_pdm_score|pdm_closed"]
    out["f_v0"] = out["v0"]
    # candidate-level table for F4 (label + run-time features + rank)
    rows = []
    for k, p in enumerate(cc):
        rows.append(pd.DataFrame({"token": T.index, "rank": k, "cat": T[f"lab_cat|{p}"].values, "score": T[f"lab_pdm_score|{p}"].values,
                                  **{f"rt_{c}": T[f"rt_{c}|{p}"].values for c in ["cat", "pdm_score", "no_at_fault_collisions",
                                     "drivable_area_compliance", "time_to_collision_within_bound", "ego_progress"]}}))
    cand_tab = pd.concat(rows, ignore_index=True) if rows else None
    return out, cand_tab


CAND_FEATS = ["rank", "rt_cat", "rt_pdm_score", "rt_no_at_fault_collisions", "rt_drivable_area_compliance",
              "rt_time_to_collision_within_bound", "rt_ego_progress"]


def fit_candidate_model(cand_tab, train_tokens, seed=0):
    tr = cand_tab[cand_tab.token.isin(train_tokens)]
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=seed).fit(tr[CAND_FEATS].values, tr.cat.values)


def add_F4(table, cand_tab, model):
    """F4 = candidate with the lowest predicted risk among the planner's top-K candidates."""
    p = model.predict_proba(cand_tab[CAND_FEATS].values)[:, 1]
    c = cand_tab.assign(pr=p).sort_values(["token", "pr"]).drop_duplicates("token").set_index("token")
    table = table.copy()
    table["cat_F4_lowrisk"] = c.loc[table.index, "cat"].values; table["score_F4_lowrisk"] = c.loc[table.index, "score"].values
    return table
