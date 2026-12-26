# P2-3b (CPU): RQ3 shift sets for one chunk. DiffusionDrive under clean + 6 variants (CPU), metric cache for the chunk,
# and scoring of all available planner outputs per variant: labels (batch_nr), privileged run-time check (rt_cv) and
# perceived run-time check (rt_cv_perc: only current objects detected by DiffusionDrive, prob > 0.5 within 2 m).
# Assumption (stated as a limitation): PDM-Closed, the braking fallbacks and the run-time check use the true ego state.
import json, os, subprocess, time, glob, re, shutil
CHUNK = -1
W = "/kaggle/working"; ROOT = "/tmp/nw"
DS0 = f"{ROOT}/dataset"; EXP = f"{ROOT}/exp"; ASSET = f"{ROOT}/assets"
DEVD, VD = f"{ROOT}/DiffusionDrive", f"{ROOT}/venv_dd"; DEV2, V2 = f"{ROOT}/navsim", f"{ROOT}/venv_v2"
HF = "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main"
VARIANTS = ["clean", "cam_dark", "cam_fog", "cam_blur", "cam_drop_f0", "ego_speed_bias", "ego_speed_stuck"]
for d in (DS0, EXP, ASSET, f"{W}/ddshift", f"{W}/shift_scores"): os.makedirs(d, exist_ok=True)
LOG = open(f"{W}/p23_log.txt", "w"); R = {"chunk": CHUNK, "steps": {}, "dd": {}, "score": {}}
BASE = dict(os.environ, NUPLAN_MAP_VERSION="nuplan-maps-v1.0", NAVSIM_EXP_ROOT=EXP)
def env_for(dev, venv, root): return dict(BASE, NUPLAN_MAPS_ROOT=f"{root}/maps", OPENSCENE_DATA_ROOT=root, NAVSIM_DEVKIT_ROOT=dev, PATH=f"{venv}/bin:" + os.environ["PATH"])
def save(): json.dump(R, open(f"{W}/p23_results.json", "w"), indent=1)
def run(name, cmd, env=None, timeout=11 * 3600):
    t0 = time.time(); LOG.write(f"\n===== {name}\n$ {cmd}\n"); LOG.flush()
    try:
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, env=env or BASE, timeout=timeout)
        out, rc = (p.stdout or "") + (p.stderr or ""), p.returncode
    except subprocess.TimeoutExpired as e:
        out, rc = f"TIMEOUT {e}", -9
    LOG.write(out[-20000:]); LOG.flush()
    R["steps"][name] = {"ok": rc == 0, "rc": rc, "sec": round(time.time() - t0, 1), "tail": out[-1500:]}
    save(); return rc == 0, out

run("S1_envs", f"pip install -q uv && uv python install 3.9 && "
               f"uv venv {VD} --python 3.9 && git clone --depth 1 https://github.com/hustvl/DiffusionDrive.git {DEVD} && "
               f"uv pip install --python {VD}/bin/python -e {DEVD} 2>&1 | tail -2 && "
               f"uv pip install --python {VD}/bin/python 'diffusers==0.25.1' 'huggingface_hub==0.25.2' einops 2>&1 | tail -2 && "
               f"uv pip install --python {VD}/bin/python opencv-python-headless==4.9.0.80 2>&1 | tail -1 && "
               f"uv venv {V2} --python 3.9 && git clone --depth 1 https://github.com/autonomousvision/navsim.git {DEV2} && "
               f"uv pip install --python {V2}/bin/python -e {DEV2} 2>&1 | tail -2")
run("S2_data", f"cd {DS0} && curl -sL -o maps.zip https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip "
               f"&& unzip -q maps.zip && rm maps.zip && mv nuplan-maps-v1.0 maps && "
               f"curl -sL -o meta.tgz {HF}/openscene-v1.1/openscene_metadata_test.tgz && tar -xzf meta.tgz && rm meta.tgz && "
               f"mkdir -p navsim_logs sensor_blobs/test && (mv openscene-v1.1/meta_datas/test navsim_logs/test 2>/dev/null || mv openscene-v1.1/meta_datas navsim_logs/test) && "
               f"curl -sL -o chunkmap.json {HF}/openscene-v1.1/openscene_sensor_test_0-31.json && "
               f"for k in camera lidar; do curl -sL -o c.tgz {HF}/openscene-v1.1/openscene_sensor_test_$k/openscene_sensor_test_${{k}}_{CHUNK}.tgz && "
               f"tar -xzf c.tgz && rm c.tgz && cp -rl openscene-v1.1/sensor_blobs/test/* sensor_blobs/test/ && rm -rf openscene-v1.1/sensor_blobs; done")
CKPT = f"{ASSET}/dd.pth"
run("S3_assets", f"cd {ASSET} && curl -sL -o {CKPT} https://huggingface.co/hustvl/DiffusionDrive/resolve/main/diffusiondrive_navsim_88p1_PDMS && "
                 f"curl -sL -o resnet34.bin https://huggingface.co/timm/resnet34.a1_in1k/resolve/main/pytorch_model.bin && "
                 f"curl -sL -o anchors.npy https://github.com/hustvl/DiffusionDrive/releases/download/DiffusionDrive_88p1_PDMS_Eval_file/kmeans_navsim_traj_20.npy")
c = open(f"{DEVD}/navsim/agents/diffusiondrive/transfuser_config.py").read()
c = re.sub(r'bkb_path: str = ".*?"', f'bkb_path: str = "{ASSET}/resnet34.bin"', c); c = re.sub(r'plan_anchor_path: str = ".*?"', f'plan_anchor_path: str = "{ASSET}/anchors.npy"', c)
open(f"{DEVD}/navsim/agents/diffusiondrive/transfuser_config.py", "w").write(c)
mp = f"{DEVD}/navsim/agents/diffusiondrive/transfuser_model_v2.py"; m = open(mp).read(); old = 'return {"trajectory": best_reg}'
assert m.count(old) == 1; open(mp, "w").write(m.replace(old, 'return {"trajectory": best_reg, "all_trajectories": poses_reg, "all_scores": poses_cls}'))
logs = set(json.load(open(f"{DS0}/chunkmap.json"))[f"openscene_sensor_test_{CHUNK}"])
def write_filter(devroot, name):
    cfg = f"{devroot}/navsim/planning/script/config/common/train_test_split"; out, key = [], None
    for ln in open(f"{cfg}/scene_filter/navtest.yaml").read().splitlines():
        s = ln.strip()
        if s.endswith(":") and not s.startswith("-"): key = s[:-1]
        if s.startswith("- '") and key == "log_names" and s[3:-1] not in logs: continue
        out.append(ln)
    open(f"{cfg}/scene_filter/{name}.yaml", "w").write("\n".join(out) + "\n")
    open(f"{cfg}/{name}.yaml", "w").write(f"defaults:\n  - scene_filter: {name}\n\ndata_split: test\n")
write_filter(DEVD, "navtest_shift"); write_filter(DEV2, "navtest_shift")
MC = f"{EXP}/metric_cache_shift"
run("S4_metric_cache", f"cd {DEV2} && python navsim/planning/script/run_metric_caching.py train_test_split=navtest_shift metric_cache_path={MC}", env=env_for(DEV2, V2, DS0))
DUMP = r'''
import sys, time, json, numpy as np, torch
from pathlib import Path
from omegaconf import OmegaConf
from hydra.utils import instantiate
from navsim.common.dataloader import SceneLoader
DEV, DS, CKPT, FILT, OUT = sys.argv[1:6]
torch.set_num_threads(4)
acfg = OmegaConf.load(f"{DEV}/navsim/planning/script/config/common/agent/diffusiondrive_agent.yaml"); acfg.checkpoint_path = CKPT
agent = instantiate(acfg); agent.initialize(); agent.eval()
sf = instantiate(OmegaConf.load(f"{DEV}/navsim/planning/script/config/common/train_test_split/scene_filter/{FILT}.yaml"))
loader = SceneLoader(sensor_blobs_path=Path(f"{DS}/sensor_blobs/test"), data_path=Path(f"{DS}/navsim_logs/test"),
                     scene_filter=sf, sensor_config=agent.get_sensor_config())
S = {k: [] for k in ["token", "traj", "all_traj", "all_scores", "ego_vel", "ego_acc", "cmd", "agent_states", "agent_labels", "t_feat", "t_fwd"]}
for tok in loader.tokens:
    t0 = time.time(); ai = loader.get_agent_input_from_token(tok); f = {}
    for b in agent.get_feature_builders(): f.update(b.compute_features(ai))
    f = {k: v.unsqueeze(0) for k, v in f.items()}; t1 = time.time()
    torch.manual_seed(int(tok[:8], 16))
    with torch.no_grad(): o = agent.forward(f)
    t2 = time.time(); es = ai.ego_statuses
    S["token"].append(tok); S["traj"].append(o["trajectory"][0].numpy()); S["all_traj"].append(o["all_trajectories"][0].numpy())
    S["all_scores"].append(o["all_scores"][0].numpy())
    S["ego_vel"].append(np.stack([np.asarray(e.ego_velocity, dtype=np.float32) for e in es]))
    S["ego_acc"].append(np.stack([np.asarray(e.ego_acceleration, dtype=np.float32) for e in es]))
    S["cmd"].append(np.asarray(es[-1].driving_command, dtype=np.float32))
    S["agent_states"].append(o["agent_states"][0].numpy() if "agent_states" in o else np.zeros((0, 5), np.float32))
    S["agent_labels"].append(o["agent_labels"][0].numpy() if "agent_labels" in o else np.zeros((0,), np.float32))
    S["t_feat"].append(t1 - t0); S["t_fwd"].append(t2 - t1)
np.savez_compressed(OUT, **{k: (np.array(v) if k == "token" else np.stack(v)) for k, v in S.items()} if S["token"] else {"token": np.array([])})
print("RESULT_JSON " + json.dumps({"n": len(S["token"]), "feat": float(np.mean(S["t_feat"])) if S["t_feat"] else None,
                                   "fwd": float(np.mean(S["t_fwd"])) if S["t_fwd"] else None}))
'''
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
    keep_tokens = None      # if set: only these current objects are simulated (perceived check)
    """Run-time check traffic: every current object is extrapolated at constant velocity (static objects stay).
    All object types are 'simulated', so the base class merges NO recorded future tracks."""
    def __init__(self, future_trajectory_sampling): self.future_trajectory_sampling = future_trajectory_sampling
    def get_list_of_simulated_object_types(self) -> List[TrackedObjectType]: return list(TrackedObjectType)
    def simulate_traffic_agents(self, simulated_ego_states, metric_cache):
        ego_box = metric_cache.ego_state.car_footprint.oriented_box.geometry
        cur = [o for o in metric_cache.current_tracked_objects[0].tracked_objects.tracked_objects
               if not o.box.geometry.intersects(ego_box)]
        if self.keep_tokens is not None:
            cur = [o for o in cur if o.track_token in self.keep_tokens]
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
        G["cv"].keep_tokens = None
        res_rt = scorer.score_proposals(simst, mc.observation, mc.centerline, mc.route_lane_ids, mc.drivable_area_map,
                                        mc.map_parameters, G["cv"].simulate_environment(simst[1], mc), mc.past_human_trajectory)
        rows += [{"token": tok, "plan": n, "mode": "rt_cv", **row_of(res_rt[j])} for j, n in enumerate(names)]
        det = G["dets"].get(tok)
        if det is not None:
            x0, y0, h0 = mc.ego_state.rear_axle.x, mc.ego_state.rear_axle.y, mc.ego_state.rear_axle.heading
            c_, s_ = np.cos(-h0), np.sin(-h0); keep = set()
            for o in mc.current_tracked_objects[0].tracked_objects.tracked_objects:
                dx, dy = o.center.x - x0, o.center.y - y0; ex, ey = c_ * dx - s_ * dy, s_ * dx + c_ * dy
                if len(det) and np.min(np.hypot(det[:, 0] - ex, det[:, 1] - ey)) <= 2.0: keep.add(o.track_token)
            G["cv"].keep_tokens = keep
            res_pc = scorer.score_proposals(simst, mc.observation, mc.centerline, mc.route_lane_ids, mc.drivable_area_map,
                                            mc.map_parameters, G["cv"].simulate_environment(simst[1], mc), mc.past_human_trajectory)
            G["cv"].keep_tokens = None
            rows += [{"token": tok, "plan": n, "mode": "rt_cv_perc", **row_of(res_pc[j])} for j, n in enumerate(names)]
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
    G["dets"] = {}
    for f in json.loads(os.environ["NPZ_LIST"]):
        if f.endswith(tuple(f"/dd/c{i}.npz" for i in range(32))) or "/dd_" in f:
            z = np.load(f)
            if "agent_states" in z.files and z["token"].size:
                A = z["agent_states"]; Lb = z["agent_labels"]; pr = 1 / (1 + np.exp(-Lb))
                for i, t in enumerate(z["token"].astype(str)): G["dets"][t] = A[i][pr[i] > 0.5, :2].copy()
    per_tok = defaultdict(dict); merged = defaultdict(lambda: defaultdict(list))
    for f in json.loads(os.environ["NPZ_LIST"]):
        base = os.path.basename(f)
        P = "dd" if (f.endswith(tuple(f"/dd/c{i}.npz" for i in range(32))) or base.startswith("dd_c")) else base.rsplit("_c", 1)[0]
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
CORRUPT = r'''
import sys, glob, os, zlib, numpy as np, cv2, multiprocessing as mp
variant, root = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(f"{root}/sensor_blobs/test/*/CAM_*/*.jpg"))
k = np.zeros((1, 15), np.float32); k[0, :] = 1 / 15
def one(f):                                   # noise is seeded per file path, so the result does not depend on the process count
    if variant == "cam_drop_f0" and f.split("/")[-2] != "CAM_F0": return 0
    img = cv2.imread(f).astype(np.float32); rng = np.random.default_rng(zlib.crc32(f.encode()))
    if variant == "cam_dark":   img = 255 * (img / 255 * 0.25) ** 1.2 + rng.normal(0, 8, img.shape)
    elif variant == "cam_fog":  img = cv2.GaussianBlur(img, (0, 0), 1.5) * 0.45 + 255 * 0.55 * 0.85
    elif variant == "cam_blur": img = cv2.filter2D(img, -1, k)
    elif variant == "cam_drop_f0": img = np.zeros_like(img)
    if not cv2.imwrite(f, np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90]): raise IOError(f)
    return 1
if __name__ == "__main__":
    cv2.setNumThreads(1)
    with mp.get_context("fork").Pool(os.cpu_count()) as pool: n = sum(pool.imap_unordered(one, files, chunksize=32))
    print(f"corrupted {n}"); print(len(files))
'''
EGOFAULT = r'''
import sys, glob, pickle, numpy as np
variant, src, dst = sys.argv[1], sys.argv[2], sys.argv[3]
for f in glob.glob(f"{src}/*.pkl"):
    frames = pickle.load(open(f, "rb"))
    orig = [np.array(fr["ego_dynamic_state"], dtype=float).copy() for fr in frames]
    for i, fr in enumerate(frames):
        eds = np.array(fr["ego_dynamic_state"], dtype=float)
        if variant == "ego_speed_bias": eds[:2] = orig[i][:2] * 1.3
        elif variant == "ego_speed_stuck": eds[:2] = orig[max(i - 4, 0)][:2]          # 2 Hz logs: 4 frames = 2 s
        fr["ego_dynamic_state"] = eds.tolist() if isinstance(fr["ego_dynamic_state"], list) else eds
    pickle.dump(frames, open(f"{dst}/{f.split('/')[-1]}", "wb"))
print("ok")
'''

open(f"{ROOT}/dump_dd.py", "w").write(DUMP); open(f"{ROOT}/corrupt.py", "w").write(CORRUPT); open(f"{ROOT}/egofault.py", "w").write(EGOFAULT)
open(f"{DEV2}/navsim/planning/script/run_p23_score.py", "w").write(SCORER)
gtrs_in = sorted(glob.glob("/kaggle/input/**/shift/*/*_c*.npz", recursive=True)); R["gtrs_inputs"] = [x.split("/shift/")[-1] for x in gtrs_in]
for v in VARIANTS:
    DV = DS0 if v == "clean" else f"{ROOT}/ds_{v}"
    if v != "clean":
        os.makedirs(f"{DV}/navsim_logs", exist_ok=True); os.system(f"ln -sfn {DS0}/maps {DV}/maps")
        if v.startswith("cam_"):
            run(f"{v}_prep", f"rm -rf {DV}/sensor_blobs && cp -r {DS0}/sensor_blobs {DV}/sensor_blobs && ln -sfn {DS0}/navsim_logs/test {DV}/navsim_logs/test && "
                             f"{VD}/bin/python {ROOT}/corrupt.py {v} {DV}")
        else:
            run(f"{v}_prep", f"ln -sfn {DS0}/sensor_blobs {DV}/sensor_blobs && mkdir -p {DV}/navsim_logs/test && "
                             f"{VD}/bin/python {ROOT}/egofault.py {v} {DS0}/navsim_logs/test {DV}/navsim_logs/test")
    os.makedirs(f"{W}/ddshift/{v}", exist_ok=True)
    ok, out = run(f"{v}_dd", f"cd {DEVD} && python {ROOT}/dump_dd.py {DEVD} {DV} {CKPT} navtest_shift {W}/ddshift/{v}/dd_c{CHUNK}.npz", env=env_for(DEVD, VD, DV))
    for line in out.splitlines():
        if line.startswith("RESULT_JSON "): R["dd"][v] = json.loads(line[12:])
    npz = [f"{W}/ddshift/{v}/dd_c{CHUNK}.npz"] + [g for g in gtrs_in if f"/shift/{v}/" in g]
    ok, out = run(f"{v}_score", f"cd {DEV2} && python navsim/planning/script/run_p23_score.py metric_cache_path={MC} experiment_name=p23_{v}",
                  env=dict(env_for(DEV2, V2, DS0), NPZ_LIST=json.dumps(npz), OUT_CSV=f"{W}/shift_scores/{v}.csv.gz", OUT_NPZ=f"{W}/shift_scores/{v}_cands.npz"))
    for line in out.splitlines():
        if line.startswith("RESULT_JSON "): R["score"][v] = json.loads(line[12:])
    if v.startswith("cam_"): os.system(f"rm -rf {DV}/sensor_blobs")
    save()
R["done"] = True; save(); LOG.close()
