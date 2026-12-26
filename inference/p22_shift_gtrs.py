# P2-2 / P2-3 (GPU): GTRS-family planners under 6 shift variants on one sensor chunk.
# Variants: cam_dark, cam_fog, cam_blur, cam_drop_f0 (camera images corrupted on disk), ego_speed_bias (+30% velocity),
# ego_speed_stuck (velocity = value 2 s earlier). LiDAR is unchanged. The ego faults change only the planner input logs;
# labels are scored later against the unmodified metric cache (true state).
# Outputs (/kaggle/working): shift/<variant>/<planner>_c<chunk>.npz, p22_results.json, p22_log.txt
import json, os, subprocess, time, glob, re, pickle, shutil

CHUNK = -1
W = "/kaggle/working"; ROOT = "/tmp/nw"
DS0 = f"{ROOT}/dataset"; EXP = f"{ROOT}/exp"; DEV = f"{ROOT}/GTRS"; VENV = f"{ROOT}/venv"
HF = "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main"
HFG = "https://huggingface.co/Zzxxxxxxxx/gtrs/resolve/main"
VARIANTS = ["cam_dark", "cam_fog", "cam_blur", "cam_drop_f0", "ego_speed_bias", "ego_speed_stuck"]
ONLY = None   # optional list of variants to run (reruns)
if ONLY: VARIANTS = [v for v in VARIANTS if v in ONLY]
for d in (DS0, EXP, f"{DS0}/models", f"{ROOT}/ckpt", f"{W}/shift"): os.makedirs(d, exist_ok=True)
LOG = open(f"{W}/p22_log.txt", "w"); R = {"chunk": CHUNK, "steps": {}, "variants": {}}
BASE = dict(os.environ, NUPLAN_MAP_VERSION="nuplan-maps-v1.0", NAVSIM_EXP_ROOT=EXP, NAVSIM_DEVKIT_ROOT=DEV, PROGRESS_MODE="eval",
            PATH=f"{VENV}/bin:" + os.environ["PATH"])
def save(): json.dump(R, open(f"{W}/p22_results.json", "w"), indent=1)
def run(name, cmd, env=None, timeout=6 * 3600):
    t0 = time.time(); LOG.write(f"\n===== {name}\n$ {cmd}\n"); LOG.flush()
    try:
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, env=env or BASE, timeout=timeout)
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
run("S2_data", f"cd {DS0} && curl -sL -o maps.zip https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip "
               f"&& unzip -q maps.zip && rm maps.zip && mv nuplan-maps-v1.0 maps && "
               f"curl -sL -o meta.tgz {HF}/openscene-v1.1/openscene_metadata_test.tgz && tar -xzf meta.tgz && rm meta.tgz && "
               f"mkdir -p navsim_logs sensor_blobs/test && (mv openscene-v1.1/meta_datas/test navsim_logs/test 2>/dev/null || mv openscene-v1.1/meta_datas navsim_logs/test) && "
               f"curl -sL -o chunkmap.json {HF}/openscene-v1.1/openscene_sensor_test_0-31.json && "
               f"for k in camera lidar; do curl -sL -o c.tgz {HF}/openscene-v1.1/openscene_sensor_test_$k/openscene_sensor_test_${{k}}_{CHUNK}.tgz && "
               f"tar -xzf c.tgz && rm c.tgz && cp -rl openscene-v1.1/sensor_blobs/test/* sensor_blobs/test/ && rm -rf openscene-v1.1/sensor_blobs; done")
run("S3_assets", f"curl -sL -o {DS0}/models/dd3d_det_final.pth {HFG}/dd3d_det_final.pth && cd {ROOT}/ckpt && "
                 f"for f in gtrs_dp.ckpt gtrs_dense_vov.ckpt hydra_mdp_vov.ckpt gtrs_aug_vov.ckpt; do curl -sL -o $f {HFG}/$f; done")
tars = glob.glob("/kaggle/input/**/metric_cache_q*.tar", recursive=True); R["metric_cache_tar"] = tars
run("S4_restore_cache", f"tar -xf '{tars[0]}' -C {EXP}" if tars else "false")
MC = glob.glob(f"{EXP}/metric_cache_q*")[0] if glob.glob(f"{EXP}/metric_cache_q*") else f"{EXP}/none"
patched = {}
for sc in ["run_pdm_score_gpu_v2.py", "run_pdm_score_gpu_v2_aug.py"]:
    p = f"{DEV}/navsim/planning/script/{sc}"; out = []; n = 0
    for ln in open(p).read().splitlines():
        out.append(ln)
        if re.search(r"pickle\.dump\(merged_predictions", ln):
            out.append(ln[:len(ln) - len(ln.lstrip())] + "import sys as _s; _s.exit(0)"); n += 1
    open(p, "w").write("\n".join(out) + "\n"); patched[sc] = n
R["patched_exit"] = patched
logs = set(json.load(open(f"{DS0}/chunkmap.json"))[f"openscene_sensor_test_{CHUNK}"])
cfg = f"{DEV}/navsim/planning/script/config/common/train_test_split"
out_lines, key = [], None
for ln in open(f"{cfg}/scene_filter/navtest.yaml").read().splitlines():
    s = ln.strip()
    if s.endswith(":") and not s.startswith("-"): key = s[:-1]
    if s.startswith("- '") and key == "log_names" and s[3:-1] not in logs: continue
    out_lines.append(ln)
open(f"{cfg}/scene_filter/navtest_shift.yaml", "w").write("\n".join(out_lines) + "\n")
open(f"{cfg}/navtest_shift.yaml", "w").write("defaults:\n  - scene_filter: navtest_shift\n\ndata_split: test\n")
save()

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
open(f"{ROOT}/corrupt.py", "w").write(CORRUPT); open(f"{ROOT}/egofault.py", "w").write(EGOFAULT)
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
          f"trainer.params.precision=32 +trainer.params.devices=1 train_test_split=navtest_shift")
PLANNERS = [
    ("dp", "run_pdm_score_gpu_v2.py", "gtrs_diffusion_policy", "gtrs_dp.ckpt", "none", "", "dp", "none"),
    ("gtrs_dense", "run_pdm_score_gpu_v2.py", "gtrs_dense_vov", "gtrs_dense_vov.ckpt", "DP", f"+combined_inference=true agent.config.vocab_path={DEV}/traj_final/8192.npy agent.pdm_gt_path=null", "combined", f"{DEV}/traj_final/8192.npy"),
    ("hydra_mdp", "run_pdm_score_gpu_v2.py", "hydra_mdp_vov", "hydra_mdp_vov.ckpt", "None", f"+combined_inference=false agent.config.vocab_path={DEV}/traj_final/16384.npy agent.pdm_gt_path=null", "hydra", f"{DEV}/traj_final/16384.npy"),
]
for v in VARIANTS:
    DV = f"{ROOT}/ds_{v}"; os.makedirs(f"{DV}/navsim_logs", exist_ok=True); os.makedirs(f"{W}/shift/{v}", exist_ok=True)
    os.system(f"ln -sfn {DS0}/maps {DV}/maps; ln -sfn {DS0}/models {DV}/models")
    if v.startswith("cam_"):
        run(f"{v}_prep", f"rm -rf {DV}/sensor_blobs && cp -r {DS0}/sensor_blobs {DV}/sensor_blobs && ln -sfn {DS0}/navsim_logs/test {DV}/navsim_logs/test && "
                         f"python {ROOT}/corrupt.py {v} {DV}", env=dict(os.environ))
    else:
        run(f"{v}_prep", f"ln -sfn {DS0}/sensor_blobs {DV}/sensor_blobs && mkdir -p {DV}/navsim_logs/test && "
                         f"{VENV}/bin/python {ROOT}/egofault.py {v} {DS0}/navsim_logs/test {DV}/navsim_logs/test", env=dict(os.environ))
    env = dict(BASE, NUPLAN_MAPS_ROOT=f"{DV}/maps", OPENSCENE_DATA_ROOT=DV, NAVSIM_TRAJPDM_ROOT=f"{DV}/traj_pdm_v2")
    dp_pkl = f"{EXP}/{v}_dp.pkl"; R["variants"][v] = {}
    for name, script, agent, ck, dp, extra, kind, vocab in PLANNERS:
        pkl = f"{EXP}/{v}_{name}.pkl"
        run(f"{v}_{name}", f"cd {DEV} && python navsim/planning/script/{script} agent={agent} agent.checkpoint_path={ROOT}/ckpt/{ck} "
                           f"experiment_name=p22_{v}_{name} {COMMON} {extra}",
            env=dict(env, DP_PREDS=dp_pkl if dp == "DP" else dp, SUBSCORE_PATH=pkl))
        if os.path.exists(pkl):
            ok2, o2 = run(f"{v}_{name}_extract", f"{VENV}/bin/python {ROOT}/extract.py {kind} {pkl} {W}/shift/{v}/{name}_c{CHUNK}.npz {vocab} {dp_pkl}", env=env)
            for line in o2.splitlines():
                if line.startswith("RESULT_JSON "): R["variants"][v][name] = json.loads(line[12:])
            if name != "dp": os.remove(pkl)
        R["variants"][v][f"{name}_sec"] = R["steps"][f"{v}_{name}"]["sec"]; save()
    if v.startswith("cam_"): run(f"{v}_cleanup", f"rm -rf {DV}/sensor_blobs {dp_pkl}", env=dict(os.environ))
R["done"] = True; save(); LOG.close()
