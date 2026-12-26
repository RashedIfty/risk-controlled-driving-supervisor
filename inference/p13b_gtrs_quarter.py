# P1-3b: GTRS-family planners (GTRS-DP, GTRS-Dense, Hydra-MDP, GTRS-Aug) on one quarter of navtest (GPU, T4).
# Per sensor chunk: download -> run the four planners with the GTRS fork's GPU script (patched to exit right
# after the prediction dump, so no GPU time is spent on its scoring) -> extract compact candidate sets -> delete.
# Candidate ranking re-computes each planner's own selection score from the dumped log sub-scores
# (formulas from navsim/agents/gtrs_dense/hydra_model.py); the chosen trajectory is stored separately and the
# argmax of the recomputed score is checked against it.
# Outputs (/kaggle/working): gtrs/<planner>_c<i>.npz, p13b_results.json, p13b_log.txt
import json, os, subprocess, time, glob, re

Q = 0
PILOT = False
W = "/kaggle/working"; ROOT = "/tmp/nw"
DS = f"{ROOT}/dataset"; EXP = f"{ROOT}/exp"; DEV = f"{ROOT}/GTRS"; VENV = f"{ROOT}/venv"
HF = "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main"
HFG = "https://huggingface.co/Zzxxxxxxxx/gtrs/resolve/main"
for d in (DS, EXP, f"{DS}/models", f"{ROOT}/ckpt", f"{W}/gtrs"): os.makedirs(d, exist_ok=True)
LOG = open(f"{W}/p13b_log.txt", "w"); R = {"quarter": Q, "pilot": PILOT, "steps": {}, "chunks": {}}
ENV = dict(os.environ, NUPLAN_MAP_VERSION="nuplan-maps-v1.0", NUPLAN_MAPS_ROOT=f"{DS}/maps", NAVSIM_EXP_ROOT=EXP,
           NAVSIM_DEVKIT_ROOT=DEV, OPENSCENE_DATA_ROOT=DS, PROGRESS_MODE="eval", NAVSIM_TRAJPDM_ROOT=f"{DS}/traj_pdm_v2",
           PATH=f"{VENV}/bin:" + os.environ["PATH"])

def save(): json.dump(R, open(f"{W}/p13b_results.json", "w"), indent=1)

def run(name, cmd, timeout=6 * 3600, extra_env=None):
    t0 = time.time(); LOG.write(f"\n===== {name}\n$ {cmd}\n"); LOG.flush()
    try:
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, env=dict(ENV, **(extra_env or {})), timeout=timeout)
        out, rc = (p.stdout or "") + (p.stderr or ""), p.returncode
    except subprocess.TimeoutExpired as e:
        out, rc = f"TIMEOUT {e}", -9
    LOG.write(out[-20000:]); LOG.flush()
    R["steps"][name] = {"ok": rc == 0, "rc": rc, "sec": round(time.time() - t0, 1), "tail": out[-1500:]}
    save(); return rc == 0, out

run("S1_env", f"pip install -q uv && uv python install 3.9 && uv venv {VENV} --python 3.9 && "
              f"git clone --depth 1 https://github.com/NVlabs/GTRS.git {DEV} && cd {DEV} && git rev-parse HEAD && "
              f"uv pip install --python {VENV}/bin/python -e . 2>&1 | tail -2 && "
              f"uv pip install --python {VENV}/bin/python 'diffusers==0.25.1' 'huggingface_hub==0.25.2' 2>&1 | tail -2")
run("S2_data", f"cd {DS} && curl -sL -o maps.zip https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip "
               f"&& unzip -q maps.zip && rm maps.zip && mv nuplan-maps-v1.0 maps && "
               f"curl -sL -o meta.tgz {HF}/openscene-v1.1/openscene_metadata_test.tgz && tar -xzf meta.tgz && rm meta.tgz && "
               f"mkdir -p navsim_logs sensor_blobs/test && (mv openscene-v1.1/meta_datas/test navsim_logs/test 2>/dev/null || mv openscene-v1.1/meta_datas navsim_logs/test) && "
               f"curl -sL -o chunkmap.json {HF}/openscene-v1.1/openscene_sensor_test_0-31.json")
run("S3_assets", f"curl -sL -o {DS}/models/dd3d_det_final.pth {HFG}/dd3d_det_final.pth && cd {ROOT}/ckpt && "
                 f"for f in gtrs_dp.ckpt gtrs_dense_vov.ckpt hydra_mdp_vov.ckpt gtrs_aug_vov.ckpt; do curl -sL -o $f {HFG}/$f; done && ls -la")
tars = glob.glob(f"/kaggle/input/**/metric_cache_q{Q}.tar", recursive=True); R["metric_cache_tar"] = tars
run("S4_restore_cache", f"tar -xf '{tars[0]}' -C {EXP}" if tars else "false")
MC = f"{EXP}/metric_cache_q{Q}"

# exit right after the prediction dump in both GTRS scripts (their navtest scoring crashes and wastes GPU time)
patched = {}
for sc in ["run_pdm_score_gpu_v2.py", "run_pdm_score_gpu_v2_aug.py"]:
    p = f"{DEV}/navsim/planning/script/{sc}"; src = open(p).read(); n = 0; out = []
    for ln in src.splitlines():
        out.append(ln)
        if re.search(r"pickle\.dump\(merged_predictions", ln):
            ind = ln[:len(ln) - len(ln.lstrip())]; out.append(f"{ind}import sys as _s; _s.exit(0)"); n += 1
    open(p, "w").write("\n".join(out) + "\n"); patched[sc] = n
R["patched_exit"] = patched; save()

def write_filter(name, keep_logs):
    cfg = f"{DEV}/navsim/planning/script/config/common/train_test_split"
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

EXTRACT = r'''
import sys, pickle, json, numpy as np
kind, pkl, out, vocab_path = sys.argv[1:5]
dp_pkl = sys.argv[5] if len(sys.argv) > 5 else None
d = pickle.load(open(pkl, "rb")); K = 20
DPP = pickle.load(open(dp_pkl, "rb")) if (dp_pkl and kind == "combined") else {}
SUBS = ["no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "ego_progress",
        "driving_direction_compliance", "lane_keeping", "traffic_light_compliance"]
def ds8(p):            # 40 poses at 0.1 s -> 8 poses at 0.5 s; 8 poses are kept as they are
    p = np.asarray(p); return p[4::5] if p.shape[0] == 40 else p
S = {k: [] for k in ["token", "traj", "cand_traj", "cand_score", "cand_sub", "cand_imi", "top100_score", "imi_entropy", "match_dist"]}
if kind == "dp":
    for tok, v in d.items():
        props = np.asarray(v["proposals"])
        S["token"].append(tok); S["traj"].append(ds8(v["trajectory"].poses)); S["cand_traj"].append(np.stack([ds8(x) for x in props[:K]]))
    np.savez_compressed(out, token=np.array(S["token"]), traj=np.stack(S["traj"]), cand_traj=np.stack(S["cand_traj"]))
    print("RESULT_JSON " + json.dumps({"n": len(S["token"])})); sys.exit()
V = np.load(vocab_path)
for tok, v in d.items():
    imi = np.asarray(v["imi"]); ls = {k: np.asarray(v[k]) for k in SUBS}
    if kind == "hydra":
        w = (0.03, 0.1, 0.1, 0.9, 0.2, 6.0, (7.0, 7.0, 3.0)); voc = [None] * len(V)
    else:
        w = (0.01, 0.1, 0.5, 0.5, 0.5, 3.0, (5.0, 5.0, 2.0))
        props = [ds8(x) for x in np.asarray(DPP[tok]["proposals"])] if tok in DPP else []
        voc = [None] * len(V) + props          # index < len(V): vocabulary; otherwise DP proposal
    n = min(len(imi), len(voc))
    sc = (w[0] * imi + w[1] * ls["traffic_light_compliance"] + w[2] * ls["no_at_fault_collisions"] + w[3] * ls["drivable_area_compliance"]
          + w[4] * ls["driving_direction_compliance"]
          + w[5] * np.log(w[6][0] * np.exp(ls["time_to_collision_within_bound"]) + w[6][1] * np.exp(ls["ego_progress"]) + w[6][2] * np.exp(ls["lane_keeping"])))[:n]
    order = np.argsort(-sc); top = order[:K]
    chosen = np.asarray(v["trajectory"].poses)
    get = lambda i: ds8(V[i]) if i < len(V) else voc[i]
    md = float(np.linalg.norm(get(top[0])[:, :2] - ds8(chosen)[:, :2], axis=1).mean())
    p = np.exp(imi[:n] - imi[:n].max()); p /= p.sum()
    S["token"].append(tok); S["traj"].append(ds8(chosen)); S["cand_traj"].append(np.stack([get(i) for i in top]))
    S["cand_score"].append(sc[top]); S["cand_sub"].append(np.stack([ls[k][top] for k in SUBS], 1)); S["cand_imi"].append(imi[top])
    S["top100_score"].append(sc[order[:100]]); S["imi_entropy"].append(float(-(p * np.log(p + 1e-12)).sum())); S["match_dist"].append(md)
np.savez_compressed(out, **{k: (np.array(v) if k == "token" else np.stack(v) if np.ndim(v[0]) else np.array(v)) for k, v in S.items()})
md = np.array(S["match_dist"])
print("RESULT_JSON " + json.dumps({"n": len(S["token"]), "match_dist_median": float(np.median(md)), "frac_match_lt_0.1m": float((md < 0.1).mean()),
                                   "vocab_plus_props": int(len(voc))}))
'''
open(f"{ROOT}/extract.py", "w").write(EXTRACT)

COMMON = (f"+cache_path=null metric_cache_path={MC} dataloader.params.batch_size=8 dataloader.params.num_workers=4 "
          f"trainer.params.precision=32 +trainer.params.devices=1")
PLANNERS = [
    ("dp", "run_pdm_score_gpu_v2.py", "gtrs_diffusion_policy", "gtrs_dp.ckpt", "none", "", "dp", ""),
    ("gtrs_dense", "run_pdm_score_gpu_v2.py", "gtrs_dense_vov", "gtrs_dense_vov.ckpt", "DP", f"+combined_inference=true agent.config.vocab_path={DEV}/traj_final/8192.npy agent.pdm_gt_path=null", "combined", f"{DEV}/traj_final/8192.npy"),
    ("hydra_mdp", "run_pdm_score_gpu_v2.py", "hydra_mdp_vov", "hydra_mdp_vov.ckpt", "None", f"+combined_inference=false agent.config.vocab_path={DEV}/traj_final/16384.npy agent.pdm_gt_path=null", "hydra", f"{DEV}/traj_final/16384.npy"),
    ("gtrs_aug", "run_pdm_score_gpu_v2_aug.py", "gtrs_aug_vov", "gtrs_aug_vov.ckpt", "DP", "+combined_inference=true agent.config.training=false agent.config.only_ori_input=true agent.config.inference.model=teacher agent.config.lab.use_first_stage_traj_in_infer=true agent.config.ori_vocab_pdm_score_full_path=null", "combined", f"{DEV}/traj_final/8192.npy"),
]
chunks = json.load(open(f"{DS}/chunkmap.json"))
rng = list(range(8 * (Q - 1), 8 * (Q - 1) + 8))
for i in (rng[:1] if PILOT else rng):
    logs = set(chunks[f"openscene_sensor_test_{i}"]); n = write_filter(f"navtest_c{i}", logs); R["chunks"][i] = {"navtest_logs": n}
    if n == 0: save(); continue
    run(f"C{i}_download", f"cd {DS} && rm -rf sensor_blobs/test/* && for k in camera lidar; do "
                          f"curl -sL -o c.tgz {HF}/openscene-v1.1/openscene_sensor_test_$k/openscene_sensor_test_${{k}}_{i}.tgz && "
                          f"tar -xzf c.tgz && rm c.tgz && cp -rl openscene-v1.1/sensor_blobs/test/* sensor_blobs/test/ && rm -rf openscene-v1.1/sensor_blobs; done")
    dp_pkl = f"{EXP}/dp_c{i}.pkl"
    for name, script, agent, ck, dp, extra, kind, vocab in PLANNERS:
        pkl = f"{EXP}/{name}_c{i}.pkl"
        dpv = dp_pkl if dp == "DP" else dp
        ok, out = run(f"C{i}_{name}", f"cd {DEV} && python navsim/planning/script/{script} agent={agent} agent.checkpoint_path={ROOT}/ckpt/{ck} "
                                      f"experiment_name=p13b_{name}_c{i} train_test_split=navtest_c{i} {COMMON} {extra}",
                      extra_env={"DP_PREDS": dpv, "SUBSCORE_PATH": pkl})
        if os.path.exists(pkl):
            ok2, out2 = run(f"C{i}_{name}_extract", f"{VENV}/bin/python {ROOT}/extract.py {kind} {pkl} {W}/gtrs/{name}_c{i}.npz {vocab or 'none'} {dp_pkl}")
            for line in out2.splitlines():
                if line.startswith("RESULT_JSON "): R["chunks"][i][name] = json.loads(line[12:])
            if name != "dp": os.remove(pkl)
        R["chunks"][i][f"{name}_sec"] = R["steps"][f"C{i}_{name}"]["sec"]; save()
    run(f"C{i}_cleanup", f"rm -rf {DS}/sensor_blobs/test/* {EXP}/dp_c{i}.pkl")
R["done"] = True; save(); LOG.close()
