"""Stage A of the confirmation set (ANALYSIS_PLAN.md 3.17), CPU only: metadata of the new drives (plus one navtest reference drive per account), metric cache for every scene with a route,
constant-velocity and human scores, NAVSIM scene filter. Output: scene scores, selected tokens and the metric cache of the selected scenes. No planner is run."""
import ast, json, pathlib
R = pathlib.Path(__file__).resolve().parent; ROOT = R.parent.parent; U = {1: "kaggle-user-1", 2: "kaggle-user-2", 3: "kaggle-user-3", 4: "kaggle-user-4"}
SCORER = """
import json, os, numpy as np, pandas as pd, hydra, multiprocessing as mp
from pathlib import Path
from hydra.utils import instantiate
from omegaconf import DictConfig
from navsim.common.dataloader import MetricCacheLoader
from navsim.common.dataclasses import Trajectory
from navsim.evaluate.pdm_score import transform_trajectory, get_trajectory_as_array
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
G = {}
def one(tok):
    try:
        mc = G["loader"].get_from_token(tok); sim, sc, nr = G["sim"], G["sc"], G["nr"]; samp = sim.proposal_sampling; ts = TrajectorySampling(time_horizon=4, interval_length=0.5); d = mc.ego_state.dynamic_car_state.rear_axle_velocity_2d; v = float(np.hypot(d.x, d.y))
        ref = get_trajectory_as_array(mc.trajectory, samp, mc.ego_state.time_point); cv = Trajectory(np.array([[(k + 1) * 0.5 * v, 0.0, 0.0] for k in range(8)], np.float32), ts); out = {"token": tok, "log_name": mc.log_name, "v0": v}
        for name, tr in (("cv", cv), ("human", mc.human_trajectory)):                       # each plan is paired with PDM-Closed, as in the official score
            st = sim.simulate_proposals(np.stack([ref, get_trajectory_as_array(transform_trajectory(tr, mc.ego_state), samp, mc.ego_state.time_point)]), mc.ego_state)
            q = sc.score_proposals(st, mc.observation, mc.centerline, mc.route_lane_ids, mc.drivable_area_map, mc.map_parameters, nr.simulate_environment(st[1], mc), mc.past_human_trajectory)
            r = q[1].iloc[0]; nc, dac, ttc, ep, c = (float(r[k]) for k in ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "ego_progress", "history_comfort"))
            out.update({f"{name}_nc": nc, f"{name}_dac": dac, f"{name}_pdms": nc * dac * (5 * ttc + 5 * ep + 2 * c) / 12, f"{name}_v2": float(r["pdm_score"])})
        return out
    except Exception as e: return {"token": tok, "error": repr(e)[:300]}
@hydra.main(config_path="config/pdm_scoring", config_name="default_run_pdm_score", version_base=None)
def main(cfg: DictConfig):
    G["sim"] = instantiate(cfg.simulator); G["sc"] = instantiate(cfg.scorer); G["nr"] = instantiate(cfg.traffic_agents_policy.non_reactive, G["sim"].proposal_sampling); G["loader"] = MetricCacheLoader(Path(cfg.metric_cache_path)); toks = sorted(G["loader"].tokens)
    with mp.get_context("fork").Pool(4, maxtasksperchild=50) as p: rows = list(p.imap_unordered(one, toks, chunksize=4))
    d = pd.DataFrame(rows).sort_values("token"); err = int(d["error"].notna().sum()) if "error" in d else 0; d["keep"] = (d.cv_pdms <= 0.8) & (d.human_pdms >= 0.8); d.to_csv(os.environ["OUT"], index=False)
    print("RESULT_JSON " + json.dumps({"scenes": len(d), "errors": err, "kept": int(d.keep.sum())}))
main()
"""
def build(q):
    A = json.load(open(ROOT/"results/p30/new_drives.json")); new, ref = A["new"][str(q)], A["reference"][str(q)]; s = (R/"metric_cache_quarter.py").read_text()
    def r(a, b, n=1):
        nonlocal s
        assert s.count(a) == n, (s.count(a), a); s = s.replace(a, b)
    i, j = s.index("Q = int("), s.index("W = "); s = s[:i] + f"Q = {q}\nNEW = json.loads({json.dumps(json.dumps(new))})\nREF = {ref!r}\n" + s[j:]
    r("mc_log.txt", "p31_log.txt"); r("mc_results.json", "p31_results.json")
    # metadata: only the wanted drives are written to disk
    i = s.index('f"curl -sL -o meta.tgz'); j = s.index("try:\n", i); s = s[:i] + '"mkdir -p navsim_logs/test")\n' + '''
GET = """
import json, os, subprocess, sys, tarfile
want = json.load(open(sys.argv[1])); out = sys.argv[2]
for sp in ("test", "trainval"):
    left = set(want[sp]); p = subprocess.Popen(["curl", "-sL", "%s/openscene-v1.1/openscene_metadata_" + sp + ".tgz"], stdout=subprocess.PIPE)
    if left:
        for m in tarfile.open(fileobj=p.stdout, mode="r|gz"):
            n = os.path.basename(m.name)[:-4]
            if m.name.endswith(".pkl") and n in left: open(os.path.join(out, n + ".pkl"), "wb").write(tar_read(m)); left.discard(n)
            if not left: break
    p.kill(); assert not left, left
print("drives", len(os.listdir(out)))
""" % HF
GET = GET.replace("for m in tarfile.open(fileobj=p.stdout, mode=\\"r|gz\\"):", "tf = tarfile.open(fileobj=p.stdout, mode=\\"r|gz\\")\\n        for m in tf:").replace("tar_read(m)", "tf.extractfile(m).read()")
open(f"{ROOT}/get.py", "w").write(GET); json.dump({sp: [x["drive"] for x in NEW if x["split"] == sp] + ([REF] if sp == "test" else []) for sp in ("test", "trainval")}, open(f"{ROOT}/want.json", "w"))
run("S2b_metadata", f"python3 {ROOT}/get.py {ROOT}/want.json {DS}/navsim_logs/test")
''' + s[j:]
    i, j = s.index("    chunks = json.load("), s.index("    cfg = f"); s = s[:i] + '    want = [x["drive"] for x in NEW] + [REF]\n' + s[j:]
    i, j = s.index("    out, key, n = [], None, 0\n"), s.index('    open(f"{cfg}/scene_filter/navtest_q{Q}.yaml"')
    s = s[:i] + '''    out = ["_target_: navsim.common.dataclasses.SceneFilter", "_convert_: 'all'", "num_history_frames: 4", "num_future_frames: 10", "frame_interval: 1", "has_route: true", "max_scenes: null", "log_names:"] + [f"  - '{l}'" for l in want] + ["tokens: null"]; n = len(want)\n''' + s[j:]
    s = s.replace("navtest_q{Q}", "new_q{Q}").replace("metric_cache_q{Q}", "metric_cache_new_q{Q}")
    k = s.index('run("S5_pack"'); s = s[:k] + "SCORER = r'''" + SCORER + "'''\n" + '''open(f"{DEV}/navsim/planning/script/run_p31_filter.py", "w").write(SCORER); ENV["OMP_NUM_THREADS"] = "1"; ENV["OUT"] = f"{W}/filter_q{Q}.csv"
ok, out = run("S5_filter", f"cd {DEV} && python navsim/planning/script/run_p31_filter.py train_test_split=new_q{Q} metric_cache_path={MC} experiment_name=p31")
R["filter"] = [json.loads(l[12:]) for l in out.splitlines() if l.startswith("RESULT_JSON ")]; save()
PACK = """
import csv, glob, os, shutil, sys
mc, dst, f, ref = sys.argv[1:5]; keep = {r["token"] for r in csv.DictReader(open(f)) if r["keep"] == "True" and r["log_name"] != ref}; n = 0
for p in glob.glob(mc + "/**/metric_cache.pkl", recursive=True):
    if os.path.basename(os.path.dirname(p)) in keep: q = os.path.join(dst, os.path.relpath(p, mc)); os.makedirs(os.path.dirname(q), exist_ok=True); shutil.move(p, q); n += 1
os.makedirs(dst + "/metadata", exist_ok=True)                                        # the loader reads the list of files from this folder; absolute paths stay valid because the archive is unpacked at the same place
for m in glob.glob(mc + "/metadata/*.csv"):
    x = open(m).read().splitlines(); y = [x[0]] + [l for l in x[1:] if l.strip() and l.strip().split("/")[-2] in keep]; open(os.path.join(dst, "metadata", os.path.basename(m)), "w").write(chr(10).join(y) + chr(10)); assert len(y) == n + 1 or not n, (len(y), n)
print("selected", len(keep), "moved", n); assert n == len(keep) > 0
"""
open(f"{ROOT}/pack.py", "w").write(PACK)
run("S6_pack", f"python3 {ROOT}/pack.py {MC} {EXP}/sel/metric_cache_new_q{Q} {W}/filter_q{Q}.csv '{REF}' && cd {EXP}/sel && tar -cf {W}/metric_cache_new_q{Q}.tar metric_cache_new_q{Q} && ls -la {W}")
''' + s[s.index('R["done"] = True'):]
    ast.parse(s); ast.parse(SCORER); return s
if __name__ == "__main__":
    for q, u in U.items():
        t = f"eswa-p31-newdrives-q{q}"; d = R.parent/f"accounts/k{q}/p31_newdrives"; d.mkdir(exist_ok=True); (d/"p31_newdrives.py").write_text(build(q))
        json.dump({"id": f"{u}/{t}", "title": t, "code_file": "p31_newdrives.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}, open(d/"kernel-metadata.json", "w"), indent=1); print(d)
