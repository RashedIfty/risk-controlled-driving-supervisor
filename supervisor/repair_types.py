"""Which failures of the planning models does the supervisor correct? (exploratory, 2026-12-23; labels only, no rule is changed)
For the 3.14 test at alpha = 2 and 3 %, both selections, and for the uncalibrated run-time rule (F7), mean over the test halves of the 200 splits:
 failures of the chosen plan by type (leaves the drivable area; at-fault collision only), share corrected (intervention and executed plan not catastrophic),
 failures added (chosen plan fine, executed plan catastrophic), interventions on plans that were not catastrophic, share of failures of each type that the run-time check flags.   Output: results/p3/repair_types.json"""
import sys, json, pickle
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pipeline as PL, run_rq13 as R13, deploy as D
ROOT = __file__.rsplit("/", 2)[0]; NS = 200; d = PL.load_clean(); out = {}
for P in PL.PLANNERS:
    c = pickle.load(open(f"{ROOT}/results/cache/clean_{P}.pkl", "rb")); T, tr, r = c["T"], c["tr"], c["r"][0]; ct = ~tr; T = T.assign(cat_F4_lowrisk=c["f4c"][0], score_F4_lowrisk=c["f4s"][0]); fl = T.f_rt_chosen_cat.values
    gt = np.concatenate([[-np.inf], np.quantile(r[tr], np.linspace(0, 1, 101)[1:-1]), [np.inf]]); lam, L, S, I = R13.lam_matrices(T, r, fl, gt, R13.FB); o = np.argsort(L[:, tr].mean(1), kind="stable"); L, S, I = L[:, ct], S[:, ct], I[:, ct]
    W = PL.wide_both(d, P).loc[T.index]; off = (W[f"lab_drivable_area_compliance|{P}_chosen"].values == 0)[ct]; nc = (W[f"lab_no_at_fault_collisions|{P}_chosen"].values == 0)[ct]; y = off | nc; assert (y == (T.cat_chosen.values[ct] == 1)).all()
    ty = {"off_road": off, "collision_only": nc & ~off}; lg = T.log_name.values.astype(str)[ct]; logs = np.array(sorted(set(lg))); f7 = [i for i, (g, m, t) in enumerate(lam) if g == 1 and m == "F7_rtsafe" and t == np.inf][0]
    acc = {}
    for s in range(NS):
        cal = np.isin(lg, np.random.default_rng(s).permutation(logs)[: len(logs) // 2]); te = ~cal; J = {"rt_rule_F7": f7}
        for a in (0.02, 0.03):
            for w in ("interventions", "score"): J[f"{a}|{w}"] = D.calibrate(L[:, cal], S[:, cal], I[:, cal], o, len(lam) // 2 - 1, lg[cal], a, prefer=w)[0]
        for k, j in J.items():
            iv, ex = I[j][te], L[j][te] == 1; q = {"risk": ex.mean(), "interventions": iv.mean(), "unnecessary": (iv & ~y[te]).mean(), "added_failures": (~y[te] & ex).mean()}
            for n, m in ty.items(): m = m[te]; q[f"rate_{n}"] = m.mean(); q[f"corrected_{n}"] = (m & iv & ~ex).sum() / max(m.sum(), 1)
            acc.setdefault(k, []).append(q)
    out[P] = {k: {n: float(np.mean([x[n] for x in v])) for n in v[0]} for k, v in acc.items()}; out[P]["flagged_share"] = {n: float((fl[ct][m] == 1).mean()) for n, m in ty.items()}
    print(P, "flagged", out[P]["flagged_share"]); [print("  ", k.ljust(20), {n: round(100 * z, 2) for n, z in v.items()}, flush=True) for k, v in out[P].items() if k != "flagged_share"]
json.dump(out, open(f"{ROOT}/results/p3/repair_types.json", "w"), indent=1); print("REPAIR_OK")
