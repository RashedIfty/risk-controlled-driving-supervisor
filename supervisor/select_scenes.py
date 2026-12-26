"""Real scenes for the figure with decisions of the supervisor (D-5). The selection rule was fixed before any scene was seen:
DiffusionDrive; correlation-aware test (3.14), alpha = 3 %, fewest interventions, split 0; only scenes of the test drives. Four outcome types:
 A  chosen plan leaves the drivable area, supervisor intervenes, executed plan is not catastrophic
 B  chosen plan has an at-fault collision (and stays in the drivable area), supervisor intervenes, executed plan is not catastrophic
 C  chosen plan is not catastrophic, supervisor intervenes (unnecessary intervention)
 D  chosen plan is catastrophic, supervisor does not intervene (missed failure)
Amendment after the first run (types B and C were empty under this rule): an empty type is filled with the same procedure under the highest-score selection, and the file names the rule of every scene.
Of every type, the scene whose ego speed is closest to the median speed of the type is shown (ties: first token).   Output: results/p3/scenes.json"""
import sys, json, glob, pickle
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pipeline as PL, dev_revision as DV, run_rq13 as R13, deploy as D
ROOT = __file__.rsplit("/", 2)[0]; P, ALPHA = "dd", 0.03
c = pickle.load(open(f"{ROOT}/results/cache/clean_{P}.pkl", "rb")); T, tr, feats, r = c["T"], c["tr"], c["feats"], c["r"][0]; ct = ~tr
T = T.assign(cat_F4_lowrisk=c["f4c"][0], score_F4_lowrisk=c["f4s"][0]); flag = T.f_rt_chosen_cat.values
gt = np.concatenate([[-np.inf], np.quantile(r[tr], np.linspace(0, 1, 101)[1:-1]), [np.inf]]); lam, L, S, I = R13.lam_matrices(T, r, flag, gt, R13.FB); o = np.argsort(L[:, tr].mean(1), kind="stable")
lg = T.log_name.values.astype(str); logs = np.array(sorted(set(lg[ct]))); cal = ct & np.isin(lg, np.random.default_rng(0).permutation(logs)[: len(logs) // 2]); te = ct & ~cal
RULES = {w: D.calibrate(L[:, cal], S[:, cal], I[:, cal], o, len(lam) // 2 - 1, lg[cal], ALPHA, prefer=w) for w in ("interventions", "score")}; print({w: (lam[j], c_.text()) for w, (j, c_) in RULES.items()})
d = PL.load_clean(); W = PL.wide_both(d, P).loc[T.index]; _, C = PL.planner_table(d, P); C = C[C.token.isin(set(T.index[tr]))]
lab = lambda k: W[f"lab_{k}|{P}_chosen"].values
nc, dac, cat = lab("no_at_fault_collisions") == 0, lab("drivable_area_compliance") == 0, T.cat_chosen.values == 1; v0 = T.v0.values
assert (cat == (nc | dac)).all()
def types(j): ex, iv = L[j] == 1, I[j] == 1; return {"A": te & dac & iv & ~ex, "B": te & nc & ~dac & iv & ~ex, "C": te & ~cat & iv, "D": te & cat & ~iv}
mods = (R13.HGB().fit(T[feats].fillna(-1).values[tr], T.cat_chosen.values[tr].astype(int)), PL.fit_candidate_model(C, set(T.index[tr])), feats)
npzs = sorted(glob.glob(f"{ROOT}/results/p14b/q*/gtrs_q*.npz")) + sorted(glob.glob(f"{ROOT}/results/p13a/dd_q*.npz")); ch, ca = DV.traj_arrays(npzs, P, list(T.index))
names = ["pdm_closed", f"{P}_chosen"] + [f"{P}_cand_{k:02d}" for k in range(ca.shape[1])] + [f"{P}_brake_chosen_path", "brake_pdm_path"]; tab = {k: W[[f"rt_{k}|{n}" for n in names]].values for k in D.CHECK_KEYS}
out = {"rules": {w: list(map(str, lam[j])) for w, (j, _) in RULES.items()}, "n_test": int(te.sum()), "type_sizes": {w: {n: int(m.sum()) for n, m in types(j).items()} for w, (j, _) in RULES.items()}, "scenes": {}}; print(out["type_sizes"])
for n in "ABCD":
    w = "interventions" if types(RULES["interventions"][0])[n].any() else "score"; j, cert = RULES[w]; q = np.flatnonzero(types(j)[n]); sup = D.Supervisor(*mods, D.Rule(*lam[j]), cert); ex, iv = L[j] == 1, I[j] == 1
    if not len(q): continue
    med = float(np.median(v0[q])); i = min(q, key=lambda k: (round(abs(v0[k] - med), 6), T.index[k])); conf = {k: T[k].iat[i] for k in feats if k.startswith("f_own")}
    z = sup.decide(ch[i], ca[i], conf, v0[i], ch[i], lambda p: {k: v[i] for k, v in tab.items()}); assert z.intervened == bool(iv[i]) and abs(z.risk - r[i]) < 1e-9
    out["scenes"][n] = {"selection": w, "n_type": len(q), "median_speed": med, "token": str(T.index[i]), "log": lg[i], "v0": float(v0[i]), "risk": z.risk, "intervened": z.intervened, "source": z.source, "reasons": list(z.reasons),
                        "label_chosen": {"collision": bool(nc[i]), "off_road": bool(dac[i])}, "executed_catastrophic": bool(ex[i]), "check_chosen": {k: float(tab[k][i, 1]) for k in ("no_at_fault_collisions", "drivable_area_compliance")}, "chosen": ch[i].tolist(), "candidates": ca[i].tolist()}
    print(n, w, len(q), out["scenes"][n]["token"], lg[i], "speed", round(v0[i], 2), "risk", round(z.risk, 3), z.source, z.reasons, "executed catastrophic", bool(ex[i]))
json.dump(out, open(f"{ROOT}/results/p3/scenes.json", "w")); print("SCENES_OK")
