"""Two facts about the definitions of the paper (added 2026-12-27 after the third internal review; descriptive, no model or rule is changed).
1. At-fault contacts with static objects: NAVSIM gives the value 0.5 (not 0) for no_at_fault_collisions, and the label "catastrophic" does not include them. This script measures how often they occur without another failure.
2. Interventions that keep the plan: the closest unflagged candidate can be the chosen plan itself. This script measures the share of these interventions for the rules that are calibrated on all 95 drives (results/p3/confirm_rules.json).
Needs results/cache/clean_<P>.pkl (build_cache.py). Usage: python run_definitions.py <planner>. Output: results/p3/definitions_<P>.json"""
import sys, json, glob, pickle
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pipeline as PL, dev_revision as DV
ROOT = __file__.rsplit("/", 2)[0]; K = 20


def main(P):
    d = PL.load_clean(); c = pickle.load(open(f"{ROOT}/results/cache/clean_{P}.pkl", "rb")); T, tr = c["T"], c["tr"]; ct = ~tr; r = c["r"][0]; W = PL.wide_both(d, P).loc[T.index]
    def static(plan): return ((W[f"lab_no_at_fault_collisions|{plan}"] == 0.5) & (W[f"lab_drivable_area_compliance|{plan}"] == 1)).values
    npzs = sorted(glob.glob(f"{ROOT}/results/p14b/q*/gtrs_q*.npz")) + sorted(glob.glob(f"{ROOT}/results/p13a/dd_q*.npz")); ch, ca = DV.traj_arrays(npzs, P, list(T.index))
    ok = np.stack([(W[f"rt_cat|{P}_cand_{k:02d}"] == 0).values for k in range(K)], 1); dist = np.where(ok, np.linalg.norm(ca[:, :, -1, :2] - ch[:, None, -1, :2], axis=2), np.inf); j = dist.argmin(1); ix = np.arange(len(T))
    same = np.abs(ca - ch[:, None]).max((2, 3)) < 1e-3; f5 = ok.any(1) & same[ix, j]; f6 = f5 & (W["rt_cat|pdm_closed"] == 1).values; keep = {"F6_rtclose": f5, "F7_rtsafe": f6}; fl = T.f_rt_chosen_cat.values == 1
    res = {"n": int(ct.sum()), "static_contact": {q: {"scenes": int(static(p)[ct].sum()), "rate": float(static(p)[ct].mean())} for q, p in (("chosen", f"{P}_chosen"), ("pdm_closed", "pdm_closed"))},
           "chosen_among_candidates": float(same.any(1)[ct].mean()), "kept": {}}
    assert not (f5 & fl).any(), "a flagged chosen plan cannot be the closest unflagged candidate"
    for k, q in json.load(open(f"{ROOT}/results/p3/confirm_rules.json"))[P].items():
        if not isinstance(q, dict): continue
        iv = (r >= q["t"]) | (fl if q["g"] == 1 else False); assert abs(iv[ct].mean() - q["calibration_interventions"]) < 1e-9
        res["kept"][k] = {"fallback": q["fallback"], "interventions": float(iv[ct].mean()), "same_plan": float((iv & keep.get(q["fallback"], np.zeros(len(T), bool)))[ct].mean())}
    json.dump(res, open(f"{ROOT}/results/p3/definitions_{P}.json", "w"), indent=1); print("DEF_OK", P, json.dumps(res))


if __name__ == "__main__": main(sys.argv[1])
