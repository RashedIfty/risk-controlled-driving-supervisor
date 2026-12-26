# P1-4b (CPU): labels for the GTRS-family planners on one quarter of navtest, with the same v2 scorer as P1-3a.
# Inputs (kernel sources on the same account): eswa-p13b-gtrs-q{Q} (and eswa-p13b-pilot on K4) -> gtrs/<planner>_c<i>.npz;
#                                              eswa-mc-q{Q} -> metric_cache_q{Q}.tar
# Per scene, one batched non-reactive call scores, for each planner P in {dp, gtrs_dense, hydra_mdp, gtrs_aug}:
#   P_chosen, P_cand_00..19, P_brake_chosen_path  (+ pdm_closed and human as references)
# Pairwise non-reactive (official-style) for P_chosen and P_brake_chosen_path; reactive pairwise for P_chosen on every
# 10th scene. PDM-Closed and braking along the PDM path are already scored in P1-3a for the same scenes.
# Outputs: /kaggle/working/gtrs_scores_q{Q}.csv.gz, gtrs_q{Q}.npz (merged candidate sets), p14b_results.json
import json, os, subprocess, time, glob
Q = 0
PILOT = False
if PILOT: os.environ["ONLY_WITH_GTRS"] = "1"
W = "/kaggle/working"; ROOT = "/tmp/nw"
DS = f"{ROOT}/dataset"; EXP = f"{ROOT}/exp"; DEV2 = f"{ROOT}/navsim"; V2 = f"{ROOT}/venv_v2"
for d in (DS, EXP): os.makedirs(d, exist_ok=True)
LOG = open(f"{W}/p14b_log.txt", "w"); R = {"quarter": Q, "steps": {}}
ENV2 = dict(os.environ, NUPLAN_MAP_VERSION="nuplan-maps-v1.0", NUPLAN_MAPS_ROOT=f"{DS}/maps", NAVSIM_EXP_ROOT=EXP,
            OPENSCENE_DATA_ROOT=DS, NAVSIM_DEVKIT_ROOT=DEV2, PATH=f"{V2}/bin:" + os.environ["PATH"])
def save(): json.dump(R, open(f"{W}/p14b_results.json", "w"), indent=1)
def run(name, cmd, env=ENV2, timeout=11 * 3600):
    t0 = time.time(); LOG.write(f"\n===== {name}\n$ {cmd}\n"); LOG.flush()
    try:
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, env=env, timeout=timeout)
        out, rc = (p.stdout or "") + (p.stderr or ""), p.returncode
    except subprocess.TimeoutExpired as e:
        out, rc = f"TIMEOUT {e}", -9
    LOG.write(out[-20000:]); LOG.flush()
    R["steps"][name] = {"ok": rc == 0, "rc": rc, "sec": round(time.time() - t0, 1), "tail": out[-1500:]}
    save(); return rc == 0, out

run("S1_env", f"pip install -q uv && uv python install 3.9 && uv venv {V2} --python 3.9 && "
              f"git clone --depth 1 https://github.com/autonomousvision/navsim.git {DEV2} && (cd {DEV2} && git rev-parse HEAD) && "
              f"uv pip install --python {V2}/bin/python -e {DEV2} 2>&1 | tail -2")
run("S2_maps", f"cd {DS} && curl -sL -o maps.zip https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip "
               f"&& unzip -q maps.zip && rm maps.zip && mv nuplan-maps-v1.0 maps")
tars = glob.glob(f"/kaggle/input/**/metric_cache_q{Q}.tar", recursive=True); R["metric_cache_tar"] = tars
run("S3_restore_cache", f"tar -xf '{tars[0]}' -C {EXP}" if tars else "false")
npzs = sorted(glob.glob("/kaggle/input/**/gtrs/*_c*.npz", recursive=True)) + sorted(glob.glob("/kaggle/input/**/dd/c*.npz", recursive=True))
R["n_npz"] = len(npzs); R["npz"] = [x.split("/kaggle/input/")[-1] for x in npzs]
save()

SCORER = r'''
import os, sys, json, glob, time, numpy as np, pandas as pd, hydra, multiprocessing as mp
from pathlib import Path
from collections import defaultdict
from hydra.utils import instantiate
from omegaconf import DictConfig
from navsim.common.dataloader import MetricCacheLoader
from navsim.common.dataclasses import Trajectory
from navsim.evaluate.pdm_score import transform_trajectory, get_trajectory_as_array, pdm_score_from_interpolated_trajectory
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
G = {}; TS = TrajectorySampling(time_horizon=4, interval_length=0.5)
PLANNERS = ["dd", "dp", "gtrs_dense", "hydra_mdp", "gtrs_aug"]
from typing import List
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from navsim.traffic_agents_policies.abstract_traffic_agents_policy import AbstractTrafficAgentsPolicy

class CVAllAgents(AbstractTrafficAgentsPolicy):
    """Run-time check traffic: every current object is extrapolated at constant velocity (static objects stay).
    All object types are 'simulated', so the base class merges NO recorded future tracks."""
    def __init__(self, future_trajectory_sampling): self.future_trajectory_sampling = future_trajectory_sampling
    def get_list_of_simulated_object_types(self) -> List[TrackedObjectType]: return list(TrackedObjectType)
    def simulate_traffic_agents(self, simulated_ego_states, metric_cache):
        ego_box = metric_cache.ego_state.car_footprint.oriented_box.geometry
        cur = [o for o in metric_cache.current_tracked_objects[0].tracked_objects.tracked_objects
               if not o.box.geometry.intersects(ego_box)]
        out = []
        for step in range(1, self.future_trajectory_sampling.num_poses + 1):
            dt = step * self.future_trajectory_sampling.interval_length; objs = []
            for o in cur:
                if isinstance(o, Agent):
                    box = OrientedBox.from_new_pose(box=o.box, pose=StateSE2(x=o.center.x + o.velocity.x * dt, y=o.center.y + o.velocity.y * dt, heading=o.center.heading))
                    objs.append(Agent(tracked_object_type=o.tracked_object_type, oriented_box=box, velocity=o.velocity, metadata=o.metadata, angular_velocity=o.angular_velocity))
                else:
                    objs.append(o)
            out.append(DetectionsTracks(tracked_objects=TrackedObjects(tracked_objects=objs)))
        return out

def brake_along(poses, v0, a=4.0):
    pts = np.vstack([[0.0, 0.0], poses[:, :2]]); hd = np.concatenate([[0.0], np.unwrap(poses[:, 2])])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); L = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.arange(1, 9) * 0.5; v0 = max(float(v0), 0.0)
    tstop = v0 / a; s = np.where(t < tstop, v0 * t - 0.5 * a * t ** 2, v0 ** 2 / (2 * a)); s = np.maximum(s, 0.0)
    out = []
    for si in s:
        if L[-1] < 1e-6: out.append([si, 0.0, 0.0]); continue
        if si >= L[-1]:
            d = pts[-1] - pts[-2] if seg[-1] > 1e-6 else np.array([np.cos(hd[-1]), np.sin(hd[-1])])
            d = d / max(np.linalg.norm(d), 1e-6); p = pts[-1] + d * (si - L[-1]); out.append([p[0], p[1], hd[-1]]); continue
        k = int(np.searchsorted(L, si, side="right") - 1); r = (si - L[k]) / max(seg[k], 1e-9)
        p = pts[k] + r * (pts[k + 1] - pts[k]); out.append([p[0], p[1], hd[k] + r * (hd[k + 1] - hd[k])])
    return np.array(out)

def rel_poses_of_global(traj, mc):
    st = get_trajectory_as_array(traj, TS, mc.ego_state.time_point)[1:, :3]
    x0, y0, h0 = mc.ego_state.rear_axle.x, mc.ego_state.rear_axle.y, mc.ego_state.rear_axle.heading
    c, s_ = np.cos(-h0), np.sin(-h0); dx, dy = st[:, 0] - x0, st[:, 1] - y0
    return np.stack([c * dx - s_ * dy, s_ * dx + c * dy, np.unwrap(st[:, 2] - h0)], 1)

def row_of(df):
    r = df.iloc[0].to_dict(); return {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer, bool)) else None) for k, v in r.items() if np.isscalar(v)}

def score_token(args):
    tok, per, idx = args
    sim, scorer, nr, rx, loader = G["sim"], G["scorer"], G["nr"], G["rx"], G["loader"]
    try:
        mc = loader.get_from_token(tok); samp = sim.proposal_sampling
        v0 = float(mc.ego_state.dynamic_car_state.rear_axle_velocity_2d.x)
        plans = {"pdm_closed": None, "human": mc.human_trajectory,
                 "brake_pdm_path": Trajectory(brake_along(rel_poses_of_global(mc.trajectory, mc), v0), TS)}
        for P, (chosen, cands) in per.items():
            plans[f"{P}_chosen"] = Trajectory(chosen, TS)
            for k in range(cands.shape[0]): plans[f"{P}_cand_{k:02d}"] = Trajectory(cands[k], TS)
            plans[f"{P}_brake_chosen_path"] = Trajectory(brake_along(chosen, v0), TS)
        names = list(plans)
        arr = [get_trajectory_as_array(mc.trajectory, samp, mc.ego_state.time_point)]
        arr += [get_trajectory_as_array(transform_trajectory(plans[n], mc.ego_state), samp, mc.ego_state.time_point) for n in names[1:]]
        t0 = time.time(); simst = sim.simulate_proposals(np.stack(arr), mc.ego_state)
        res = scorer.score_proposals(simst, mc.observation, mc.centerline, mc.route_lane_ids, mc.drivable_area_map,
                                     mc.map_parameters, nr.simulate_environment(simst[1], mc), mc.past_human_trajectory)
        rows = [{"token": tok, "plan": n, "mode": "batch_nr", **row_of(res[j])} for j, n in enumerate(names)]
        t_batch = time.time() - t0
        for P in per:
            for n in [f"{P}_chosen", f"{P}_brake_chosen_path"]:
                df, _ = pdm_score_from_interpolated_trajectory(mc, transform_trajectory(plans[n], mc.ego_state), samp, sim, scorer, nr)
                rows.append({"token": tok, "plan": n, "mode": "pair_nr", **row_of(df)})
            if idx % 10 == 0:
                df, _ = pdm_score_from_interpolated_trajectory(mc, transform_trajectory(plans[f"{P}_chosen"], mc.ego_state), samp, sim, scorer, rx)
                rows.append({"token": tok, "plan": f"{P}_chosen", "mode": "pair_rx", **row_of(df)})
        t1 = time.time()
        res_rt = scorer.score_proposals(simst, mc.observation, mc.centerline, mc.route_lane_ids, mc.drivable_area_map,
                                        mc.map_parameters, G["cv"].simulate_environment(simst[1], mc), mc.past_human_trajectory)
        rows += [{"token": tok, "plan": n, "mode": "rt_cv", **row_of(res_rt[j])} for j, n in enumerate(names)]
        t_rt = time.time() - t1
        for r in rows: r["t_batch"] = t_batch; r["t_rt"] = t_rt; r["log_name"] = mc.log_name; r["v0"] = v0
        return rows
    except Exception as e:
        return [{"token": tok, "plan": "ERROR", "mode": repr(e)[:300]}]

@hydra.main(config_path="config/pdm_scoring", config_name="default_run_pdm_score", version_base=None)
def main(cfg: DictConfig):
    G["sim"] = instantiate(cfg.simulator); G["scorer"] = instantiate(cfg.scorer)
    G["nr"] = instantiate(cfg.traffic_agents_policy.non_reactive, G["sim"].proposal_sampling)
    G["rx"] = instantiate(cfg.traffic_agents_policy.reactive, G["sim"].proposal_sampling)
    G["cv"] = CVAllAgents(G["sim"].proposal_sampling)
    G["loader"] = MetricCacheLoader(Path(cfg.metric_cache_path)); have = set(G["loader"].tokens)
    per_tok = defaultdict(dict); merged = defaultdict(lambda: defaultdict(list))
    for f in json.loads(os.environ["NPZ_LIST"]):
        base = os.path.basename(f)
        P = "dd" if f.endswith(tuple(f"/dd/c{i}.npz" for i in range(32))) else base.rsplit("_c", 1)[0]
        if P not in PLANNERS: continue
        z = np.load(f); d = {k: z[k] for k in z.files}; z.close()        # decompress every array ONCE
        if d["token"].size == 0: continue
        ck = "all_traj" if P == "dd" else "cand_traj"
        keep = [k for k in d if k not in ("agent_states", "agent_labels")]
        for i, t in enumerate(d["token"]):
            t = str(t); per_tok[t][P] = (d["traj"][i].copy(), d[ck][i].copy())   # copies: no view keeps a full array alive
            for k in keep: merged[P][k].append(np.array(d[k][i]))
        del d
    items = sorted(per_tok.items())
    if os.environ.get("ONLY_WITH_GTRS") == "1":          # pilot: keep only scenes that also have GTRS-family outputs
        items = [(t, per) for t, per in items if len(per) > 1]
    jobs = [(t, per, i) for i, (t, per) in enumerate(items) if t in have]
    t0 = time.time(); buf, part, n_rows, n_err, peak = [], 0, 0, 0, 0
    out_dir = os.environ["OUT_CSV"].replace(".csv.gz", "_parts"); os.makedirs(out_dir, exist_ok=True)
    import resource
    def flush():
        nonlocal buf, part
        if buf:
            pd.DataFrame(buf).to_csv(f"{out_dir}/part_{part:04d}.csv.gz", index=False, compression="gzip"); part += 1; buf = []
    with mp.get_context("fork").Pool(3, maxtasksperchild=10) as pool:
        for k, rs in enumerate(pool.imap_unordered(score_token, jobs, chunksize=1)):
            buf += rs; n_rows += len(rs); n_err += sum(r["plan"] == "ERROR" for r in rs)
            if len(buf) >= 50000: flush()
            if k % 200 == 0:
                peak = max(peak, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024)
                print(f"progress {k}/{len(jobs)} rows {n_rows} child_peak_rss_mb {peak}", flush=True)
    flush()
    rows = [{"plan": "ERROR"}] * n_err
    np.savez_compressed(os.environ["OUT_NPZ"], **{f"{P}__{k}": np.array(v) for P in merged for k, v in merged[P].items()})
    cov = {P: sum(1 for t in per_tok if P in per_tok[t]) for P in PLANNERS}
    print("RESULT_JSON " + json.dumps({"n_jobs": len(jobs), "n_rows": n_rows, "n_parts": part, "sec": time.time() - t0, "coverage": cov,
                                       "n_errors": n_err, "child_peak_rss_mb": peak, "n_cache_tokens": len(have)}))
if __name__ == "__main__":
    main()
'''
open(f"{DEV2}/navsim/planning/script/run_p14b_score.py", "w").write(SCORER)
ok, out = run("S4_score", f"cd {DEV2} && python navsim/planning/script/run_p14b_score.py metric_cache_path={EXP}/metric_cache_q{Q} experiment_name=p14b_q{Q}",
              env=dict(ENV2, ONLY_WITH_GTRS=os.environ.get("ONLY_WITH_GTRS", "0"), NPZ_LIST=json.dumps(npzs), OUT_CSV=f"{W}/gtrs_scores_q{Q}.csv.gz", OUT_NPZ=f"{W}/gtrs_q{Q}.npz"))
for line in out.splitlines():
    if line.startswith("RESULT_JSON "): R["S4_result"] = json.loads(line[12:])
R["done"] = True; save(); LOG.close()
