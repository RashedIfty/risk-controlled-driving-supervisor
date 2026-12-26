"""Scene for the figure with degraded camera images. The selection rule was fixed on 2026-12-24 before any scene was seen:
DiffusionDrive; scenes of the calibration and test drives for which the plans of all four camera conditions are stored; the chosen plan is not catastrophic with the original
images, and it leaves the drivable area without the front camera. Of these, the scene whose ego speed is closest to the median speed (ties: first token) is shown.
Output: results/p3/degraded_scene.json with the chosen plan and its label for every condition."""
import glob, io, json, subprocess, sys
import numpy as np, pandas as pd
ROOT = __file__.rsplit("/", 2)[0]; COND = ["cam_dark", "cam_fog", "cam_blur", "cam_drop_f0"]; COLS = ["no_at_fault_collisions", "drivable_area_compliance"]
part = json.load(open(f"{ROOT}/results/splits/log_partition.json")); train = set(part["train_logs"])
def rows(files):                                                                    # only the label rows of the chosen plan
    def one(f):
        p = subprocess.run(f'gzcat "{f}" | awk \'NR==1 || /,dd_chosen,batch_nr,/\'', shell=True, capture_output=True, text=True); d = pd.read_csv(io.StringIO(p.stdout)); return d
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as e: return pd.concat(e.map(one, files))
def plans(files):
    out = {}
    for f in files:
        z = np.load(f, allow_pickle=True); t, x, v = z["token"], z["traj"], z["ego_vel"]; out.update({str(a): (x[i], float(np.hypot(*v[i, -1]))) for i, a in enumerate(t)})
    return out
lab, tr = {}, {}
for c in COND: tr[c] = plans(sorted(glob.glob(f"{ROOT}/results/p23/*/ddshift/{c}/dd_c*.npz")))
tr["clean"] = plans(sorted(glob.glob(f"{ROOT}/results/p13a/dd_q*.npz")))
for c in COND: lab[c] = rows(sorted(glob.glob(f"{ROOT}/results/p23/*/shift_scores/{c}_parts/*.csv.gz"))).drop_duplicates("token").set_index("token")[COLS]
C = rows(sorted(glob.glob(f"{ROOT}/results/p13a/scores_q*.csv.gz"))); print({c: len(x) for c, x in lab.items()}, len(C))
lab["clean"] = C.drop_duplicates("token").set_index("token")[COLS]; logs = C.drop_duplicates("token").set_index("token")["log_name"]
ok = [t for t in lab["clean"].index if all(t in lab[c].index and t in tr[c] for c in COND) and logs[t] not in train]
hit = [t for t in ok if (lab["clean"].loc[t] > 0).all() and lab["cam_drop_f0"].loc[t, COLS[1]] == 0]; v = {t: tr["clean"][t][1] for t in hit}; med = float(np.median(list(v.values()))); t = min(hit, key=lambda k: (round(abs(v[k] - med), 6), k))
out = {"token": t, "log": logs[t], "n_scenes": len(ok), "n_type": len(hit), "median_speed": med, "v0": v[t], "plans": {c: tr[c][t][0].tolist() for c in ["clean"] + COND}, "labels": {c: {k: float(lab[c].loc[t, k]) for k in COLS} for c in ["clean"] + COND}}
json.dump(out, open(f"{ROOT}/results/p3/degraded_scene.json", "w"), indent=1); print({k: x for k, x in out.items() if k != "plans"})
