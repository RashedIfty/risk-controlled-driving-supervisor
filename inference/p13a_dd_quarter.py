# P1-3a / P1-4a: DiffusionDrive on one quarter of navtest (CPU only) + labels for all candidates and fallbacks.
# Stage 1 (DiffusionDrive navsim v1.1 fork env): per sensor chunk, download -> inference with all 20 candidates ->
#          delete sensors. Seeds: torch.manual_seed(int(token[:8], 16)) per scene.
# Stage 2 (official navsim v2 env, our own scorer, 4 worker processes):
#   (a) one batched non-reactive call per scene with 25 proposals:
#       pdm_closed, human, dd_chosen, dd_cand_00..19, brake_chosen_path, brake_pdm_path
#       -> catastrophic flags (NC, DAC) and all sub-scores (EP is batch-normalised there)
#   (b) official pairwise [PDM-Closed, plan] non-reactive scores for dd_chosen, pdm_closed, brake_chosen_path,
#       brake_pdm_path (human penalty filter as in the devkit)
#   (c) the same pairwise scores under reactive IDM traffic for dd_chosen and pdm_closed on every 10th scene
# Outputs (/kaggle/working): dd_q{Q}.npz, scores_q{Q}.csv.gz, p13a_results.json, p13a_log.txt
import json, os, subprocess, time, glob

Q = 0
W = "/kaggle/working"; ROOT = "/tmp/nw"
DS = f"{ROOT}/dataset"; EXP = f"{ROOT}/exp"; ASSET = f"{ROOT}/assets"
DEVD, VD = f"{ROOT}/DiffusionDrive", f"{ROOT}/venv_dd"
DEV2, V2 = f"{ROOT}/navsim", f"{ROOT}/venv_v2"
HF = "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main"
for d in (DS, EXP, ASSET, f"{W}/dd"): os.makedirs(d, exist_ok=True)
LOG = open(f"{W}/p13a_log.txt", "w"); R = {"quarter": Q, "steps": {}, "chunks": {}}
BASE = dict(os.environ, NUPLAN_MAP_VERSION="nuplan-maps-v1.0", NUPLAN_MAPS_ROOT=f"{DS}/maps", NAVSIM_EXP_ROOT=EXP,
            OPENSCENE_DATA_ROOT=DS)
ENVD = dict(BASE, NAVSIM_DEVKIT_ROOT=DEVD, PATH=f"{VD}/bin:" + os.environ["PATH"])
ENV2 = dict(BASE, NAVSIM_DEVKIT_ROOT=DEV2, PATH=f"{V2}/bin:" + os.environ["PATH"])

def save(): json.dump(R, open(f"{W}/p13a_results.json", "w"), indent=1)

def run(name, cmd, env, timeout=11 * 3600):
    t0 = time.time(); LOG.write(f"\n===== {name}\n$ {cmd}\n"); LOG.flush()
    try:
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, env=env, timeout=timeout)
        out, rc = (p.stdout or "") + (p.stderr or ""), p.returncode
    except subprocess.TimeoutExpired as e:
        out, rc = f"TIMEOUT {e}", -9
    LOG.write(out[-20000:]); LOG.flush()
    R["steps"][name] = {"ok": rc == 0, "rc": rc, "sec": round(time.time() - t0, 1), "tail": out[-1500:]}
    save(); return rc == 0, out

# ---------------- setup
run("S1_envs", f"pip install -q uv && uv python install 3.9 && "
               f"uv venv {VD} --python 3.9 && git clone --depth 1 https://github.com/hustvl/DiffusionDrive.git {DEVD} && "
               f"(cd {DEVD} && git rev-parse HEAD) && uv pip install --python {VD}/bin/python -e {DEVD} 2>&1 | tail -2 && "
               f"uv pip install --python {VD}/bin/python 'diffusers==0.25.1' 'huggingface_hub==0.25.2' einops 2>&1 | tail -2 && "
               f"uv venv {V2} --python 3.9 && git clone --depth 1 https://github.com/autonomousvision/navsim.git {DEV2} && "
               f"(cd {DEV2} && git rev-parse HEAD) && uv pip install --python {V2}/bin/python -e {DEV2} 2>&1 | tail -2", BASE)
run("S2_data", f"cd {DS} && curl -sL -o maps.zip https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip "
               f"&& unzip -q maps.zip && rm maps.zip && mv nuplan-maps-v1.0 maps && "
               f"curl -sL -o meta.tgz {HF}/openscene-v1.1/openscene_metadata_test.tgz && tar -xzf meta.tgz && rm meta.tgz && "
               f"mkdir -p navsim_logs sensor_blobs/test && (mv openscene-v1.1/meta_datas/test navsim_logs/test 2>/dev/null || mv openscene-v1.1/meta_datas navsim_logs/test) && "
               f"curl -sL -o chunkmap.json {HF}/openscene-v1.1/openscene_sensor_test_0-31.json", BASE)
CKPT = f"{ASSET}/dd.pth"
run("S3_assets", f"cd {ASSET} && curl -sL -o {CKPT} https://huggingface.co/hustvl/DiffusionDrive/resolve/main/diffusiondrive_navsim_88p1_PDMS && "
                 f"curl -sL -o resnet34.bin https://huggingface.co/timm/resnet34.a1_in1k/resolve/main/pytorch_model.bin && "
                 f"curl -sL -o anchors.npy https://github.com/hustvl/DiffusionDrive/releases/download/DiffusionDrive_88p1_PDMS_Eval_file/kmeans_navsim_traj_20.npy", BASE)
tars = glob.glob(f"/kaggle/input/**/metric_cache_q{Q}.tar", recursive=True)
R["metric_cache_tar"] = tars; save()
run("S4_restore_cache", f"tar -xf '{tars[0]}' -C {EXP} && find {EXP}/metric_cache_q{Q} -name '*.pkl*' | wc -l" if tars else "false", BASE)

import re
cfgp = f"{DEVD}/navsim/agents/diffusiondrive/transfuser_config.py"
c = open(cfgp).read()
c = re.sub(r'bkb_path: str = ".*?"', f'bkb_path: str = "{ASSET}/resnet34.bin"', c)
c = re.sub(r'plan_anchor_path: str = ".*?"', f'plan_anchor_path: str = "{ASSET}/anchors.npy"', c)
open(cfgp, "w").write(c)
mp = f"{DEVD}/navsim/agents/diffusiondrive/transfuser_model_v2.py"
m = open(mp).read(); old = 'return {"trajectory": best_reg}'
assert m.count(old) == 1
open(mp, "w").write(m.replace(old, 'return {"trajectory": best_reg, "all_trajectories": poses_reg, "all_scores": poses_cls}'))

def write_filter(devroot, name, keep_logs):
    cfg = f"{devroot}/navsim/planning/script/config/common/train_test_split"
    out, key, n = [], None, 0
    for ln in open(f"{cfg}/scene_filter/navtest.yaml").read().splitlines():
        s = ln.strip()
        if s.endswith(":") and not s.startswith("-"): key = s[:-1]
        if s.startswith("- '") and key == "log_names":
            if s[3:-1] not in keep_logs: continue
            n += 1
        out.append(ln)
    open(f"{cfg}/scene_filter/{name}.yaml", "w").write("\n".join(out) + "\n")
    open(f"{cfg}/{name}.yaml", "w").write(f"defaults:\n  - scene_filter: {name}\n\ndata_split: test\n")
    return n

# ---------------- stage 1: DiffusionDrive inference per chunk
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
open(f"{ROOT}/dump_dd.py", "w").write(DUMP)
chunks = json.load(open(f"{DS}/chunkmap.json"))
for i in range(8 * (Q - 1), 8 * (Q - 1) + 8):
    logs = set(chunks[f"openscene_sensor_test_{i}"])
    n = write_filter(DEVD, f"navtest_c{i}", logs)
    R["chunks"][i] = {"navtest_logs": n}
    if n == 0: save(); continue
    run(f"C{i}_download", f"cd {DS} && rm -rf sensor_blobs/test/* && for k in camera lidar; do "
                          f"curl -sL -o c.tgz {HF}/openscene-v1.1/openscene_sensor_test_$k/openscene_sensor_test_${{k}}_{i}.tgz && "
                          f"tar -xzf c.tgz && rm c.tgz && cp -rl openscene-v1.1/sensor_blobs/test/* sensor_blobs/test/ && "
                          f"rm -rf openscene-v1.1/sensor_blobs; done && ls sensor_blobs/test | wc -l", BASE)
    ok, out = run(f"C{i}_dd", f"cd {DEVD} && python {ROOT}/dump_dd.py {DEVD} {DS} {CKPT} navtest_c{i} {W}/dd/c{i}.npz", ENVD)
    for line in out.splitlines():
        if line.startswith("RESULT_JSON "): R["chunks"][i].update(json.loads(line[12:]))
    run(f"C{i}_cleanup", f"rm -rf {DS}/sensor_blobs/test/*", BASE)
    save()

# ---------------- stage 2: labels with the v2 scorer
SCORER = r'''
import os, sys, json, glob, time, numpy as np, pandas as pd, hydra, multiprocessing as mp
from pathlib import Path
from hydra.utils import instantiate
from omegaconf import DictConfig
from navsim.common.dataloader import MetricCacheLoader
from navsim.common.dataclasses import Trajectory
from navsim.evaluate.pdm_score import transform_trajectory, get_trajectory_as_array, pdm_score_from_interpolated_trajectory
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
G = {}
TS = TrajectorySampling(time_horizon=4, interval_length=0.5)

def rel_poses_of_global(traj, mc):
    st = get_trajectory_as_array(traj, TS, mc.ego_state.time_point)[1:, :3]   # 8 global poses at 0.5 s
    x0, y0, h0 = mc.ego_state.rear_axle.x, mc.ego_state.rear_axle.y, mc.ego_state.rear_axle.heading
    c, s = np.cos(-h0), np.sin(-h0); dx, dy = st[:, 0] - x0, st[:, 1] - y0
    return np.stack([c * dx - s * dy, s * dx + c * dy, np.unwrap(st[:, 2] - h0)], 1)

def brake_along(poses, v0, a=4.0):
    pts = np.vstack([[0.0, 0.0], poses[:, :2]]); hd = np.concatenate([[0.0], np.unwrap(poses[:, 2])])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); L = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.arange(1, 9) * 0.5; v0 = max(float(v0), 0.0)
    tstop = v0 / a; s = np.where(t < tstop, v0 * t - 0.5 * a * t ** 2, v0 ** 2 / (2 * a)); s = np.maximum(s, 0.0)
    out = []
    for si in s:
        if L[-1] < 1e-6:
            out.append([si, 0.0, 0.0]); continue
        if si >= L[-1]:
            d = pts[-1] - pts[-2] if seg[-1] > 1e-6 else np.array([np.cos(hd[-1]), np.sin(hd[-1])])
            d = d / max(np.linalg.norm(d), 1e-6); p = pts[-1] + d * (si - L[-1]); out.append([p[0], p[1], hd[-1]]); continue
        k = int(np.searchsorted(L, si, side="right") - 1); r = (si - L[k]) / max(seg[k], 1e-9)
        p = pts[k] + r * (pts[k + 1] - pts[k]); out.append([p[0], p[1], hd[k] + r * (hd[k + 1] - hd[k])])
    return np.array(out)

def row_of(df):
    r = df.iloc[0].to_dict(); return {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer, bool)) else None)
                                      for k, v in r.items() if np.isscalar(v)}

def score_token(args):
    tok, chosen, cands, idx = args
    sim, scorer, nr, rx, loader = G["sim"], G["scorer"], G["nr"], G["rx"], G["loader"]
    try:
        mc = loader.get_from_token(tok); samp = sim.proposal_sampling
        v0 = float(mc.ego_state.dynamic_car_state.rear_axle_velocity_2d.x)
        pdm_rel = rel_poses_of_global(mc.trajectory, mc)
        plans = {"pdm_closed": None, "human": mc.human_trajectory, "dd_chosen": Trajectory(chosen, TS)}
        for k in range(cands.shape[0]): plans[f"dd_cand_{k:02d}"] = Trajectory(cands[k], TS)
        plans["brake_chosen_path"] = Trajectory(brake_along(chosen, v0), TS)
        plans["brake_pdm_path"] = Trajectory(brake_along(pdm_rel, v0), TS)
        names = list(plans)
        arr = [get_trajectory_as_array(mc.trajectory, samp, mc.ego_state.time_point)]
        arr += [get_trajectory_as_array(transform_trajectory(plans[n], mc.ego_state), samp, mc.ego_state.time_point) for n in names[1:]]
        t0 = time.time(); simst = sim.simulate_proposals(np.stack(arr), mc.ego_state)
        res = scorer.score_proposals(simst, mc.observation, mc.centerline, mc.route_lane_ids, mc.drivable_area_map,
                                     mc.map_parameters, nr.simulate_environment(simst[1], mc), mc.past_human_trajectory)
        rows = [{"token": tok, "plan": n, "mode": "batch_nr", **row_of(res[j])} for j, n in enumerate(names)]
        t_batch = time.time() - t0
        for n in ["dd_chosen", "pdm_closed", "brake_chosen_path", "brake_pdm_path"]:
            itraj = mc.trajectory if n == "pdm_closed" else transform_trajectory(plans[n], mc.ego_state)
            df, _ = pdm_score_from_interpolated_trajectory(mc, itraj, samp, sim, scorer, nr)
            rows.append({"token": tok, "plan": n, "mode": "pair_nr", **row_of(df)})
        if idx % 10 == 0:
            for n in ["dd_chosen", "pdm_closed"]:
                itraj = mc.trajectory if n == "pdm_closed" else transform_trajectory(plans[n], mc.ego_state)
                df, _ = pdm_score_from_interpolated_trajectory(mc, itraj, samp, sim, scorer, rx)
                rows.append({"token": tok, "plan": n, "mode": "pair_rx", **row_of(df)})
        for r in rows: r["t_batch"] = t_batch; r["log_name"] = mc.log_name; r["v0"] = v0
        return rows
    except Exception as e:
        return [{"token": tok, "plan": "ERROR", "mode": repr(e)[:300]}]

@hydra.main(config_path="config/pdm_scoring", config_name="default_run_pdm_score", version_base=None)
def main(cfg: DictConfig):
    G["sim"] = instantiate(cfg.simulator); G["scorer"] = instantiate(cfg.scorer)
    G["nr"] = instantiate(cfg.traffic_agents_policy.non_reactive, G["sim"].proposal_sampling)
    G["rx"] = instantiate(cfg.traffic_agents_policy.reactive, G["sim"].proposal_sampling)
    G["loader"] = MetricCacheLoader(Path(cfg.metric_cache_path)); have = set(G["loader"].tokens)
    jobs = []
    for f in sorted(glob.glob(os.environ["DD_DIR"] + "/c*.npz")):
        d = np.load(f)
        if d["token"].size == 0: continue
        for i, t in enumerate(d["token"]):
            if str(t) in have: jobs.append((str(t), d["traj"][i], d["all_traj"][i], len(jobs)))
    t0 = time.time()
    with mp.get_context("fork").Pool(4) as pool: out = pool.map(score_token, jobs, chunksize=8)
    rows = [r for rs in out for r in rs]
    pd.DataFrame(rows).to_csv(os.environ["OUT_CSV"], index=False, compression="gzip")
    print("RESULT_JSON " + json.dumps({"n_jobs": len(jobs), "n_rows": len(rows), "sec": time.time() - t0,
                                       "n_errors": sum(r["plan"] == "ERROR" for r in rows), "n_cache_tokens": len(have)}))
if __name__ == "__main__":
    main()
'''
open(f"{DEV2}/navsim/planning/script/run_p13a_score.py", "w").write(SCORER)
ok, out = run("S5_score", f"cd {DEV2} && python navsim/planning/script/run_p13a_score.py metric_cache_path={EXP}/metric_cache_q{Q} "
                          f"experiment_name=p13a_q{Q}", dict(ENV2, OUT_CSV=f"{W}/scores_q{Q}.csv.gz", DD_DIR=f"{W}/dd"))
for line in out.splitlines():
    if line.startswith("RESULT_JSON "): R["S5_result"] = json.loads(line[12:])
run("S6_merge_npz", f"cd {W} && {V2}/bin/python -c \"import numpy as np,glob; fs=sorted(glob.glob('dd/c*.npz')); "
                    f"ds=[np.load(f) for f in fs]; ds=[d for d in ds if d['token'].size]; "
                    f"np.savez_compressed('dd_q{Q}.npz', **{{k: np.concatenate([d[k] for d in ds]) for k in ds[0].files if k not in ('agent_states','agent_labels')}}); print(len(fs))\"", BASE)
R["done"] = True; save(); LOG.close()
