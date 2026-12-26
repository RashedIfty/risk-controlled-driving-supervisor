"""Builds the two-GPU shift kernel p24 from p22: the corruption, ego-fault and extraction code is copied verbatim, except that the noise seed uses the canonical p22 path."""
import re, json, sys, ast, pathlib
R = pathlib.Path(__file__).resolve().parent
src = (R/"p22_shift_gtrs.py").read_text()
def block(n): m = re.search(rf"{n} = r'''.*?'''", src, re.S); return m.group(0)
C = block("CORRUPT"); a = "zlib.crc32(f.encode())"; assert C.count(a) == 1
C = C.replace(a, 'zlib.crc32(f.replace(root, f"/tmp/nw/ds_{variant}", 1).encode())')      # same noise as in p22 and p23 for every image
head = '''# P2-2 / P2-3 extension (GPU, both T4s): GTRS-family planners under shifts, calibration/test drives only, several sensor chunks per session.
# Two lanes run (chunk, variant) tasks, one per GPU, while a third thread downloads the next chunk.
import json, os, subprocess, time, glob, re, threading, queue
T0 = time.time()
JOBS = []            # [[chunk, [variants]], ...]
CT_LOGS = []         # calibration/test drives (results/splits/log_partition.json)
MAX_DRIVES = None    # pilots only
TIME_LIMIT = 11 * 3600   # no new task starts after this time
W = "/kaggle/working"; ROOT = "/tmp/nw"; DS0 = f"{ROOT}/dataset"; EXP = f"{ROOT}/exp"; DEV = f"{ROOT}/GTRS"; VENV = f"{ROOT}/venv"
HF = "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main"; HFG = "https://huggingface.co/Zzxxxxxxxx/gtrs/resolve/main"
for d in (DS0, EXP, f"{DS0}/models", f"{ROOT}/ckpt", f"{W}/shift"): os.makedirs(d, exist_ok=True)
LOG = open(f"{W}/p24_log.txt", "w"); R = {"jobs": JOBS, "steps": {}, "variants": {}, "skipped": []}; LK = threading.Lock()
BASE = dict(os.environ, NUPLAN_MAP_VERSION="nuplan-maps-v1.0", NAVSIM_EXP_ROOT=EXP, NAVSIM_DEVKIT_ROOT=DEV, PROGRESS_MODE="eval", PATH=f"{VENV}/bin:" + os.environ["PATH"])
def save():
    json.dump(R, open(f"{W}/p24_results.json", "w"), indent=1)
def run(name, cmd, env=None, timeout=3 * 3600):
    t0 = time.time()
    try:
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, env=env or BASE, timeout=timeout); out, rc = (p.stdout or "") + (p.stderr or ""), p.returncode
    except subprocess.TimeoutExpired as e: out, rc = f"TIMEOUT {e}", -9
    with LK:
        LOG.write(f"\\n===== {name}\\n$ {cmd}\\n" + out[-12000:]); LOG.flush()
        R["steps"][name] = {"ok": rc == 0, "rc": rc, "sec": round(time.time() - t0, 1), "start": round(t0 - T0), "tail": out[-1200:]}; save()
    return rc == 0, out
'''
i, j = src.index('run("S1_env"'), src.index("logs = set(json.load"); setup = src[i:j]
k = setup.index("f\"for k in camera lidar"); k2 = setup.index('run("S3_assets"')
setup = setup[:k].rstrip().rstrip() + '\n               "true")\n' + setup[k2:]
setup = setup.replace("gtrs_hydra", "gtrs_hydra").replace(" gtrs_aug_vov.ckpt", "")
body = '''
cfg = f"{DEV}/navsim/planning/script/config/common/train_test_split"; MAP = json.load(open(f"{DS0}/chunkmap.json")); NAV = open(f"{cfg}/scene_filter/navtest.yaml").read().splitlines()
''' + C + "\n" + block("EGOFAULT") + "\n" + 'open(f"{ROOT}/corrupt.py", "w").write(CORRUPT); open(f"{ROOT}/egofault.py", "w").write(EGOFAULT)\n' + block("EXTRACT") + '\nopen(f"{ROOT}/extract.py", "w").write(EXTRACT)\n' + r'''
READY = {c: threading.Event() for c, _ in JOBS}; LOGS = {}; LEFT = {c: len(v) for c, v in JOBS}; DLOK = {}
def fetch():
    for n, (c, _) in enumerate(JOBS):
        while n >= 2 and LEFT[JOBS[n - 2][0]] > 0: time.sleep(5)               # at most two chunks ahead
        in_nav = {ln.strip()[3:-1] for ln in NAV if ln.strip().startswith("- '")}; L = sorted(x for x in MAP[f"openscene_sensor_test_{c}"] if x in CT_LOGS and x in in_nav)[:MAX_DRIVES]
        LOGS[c] = L; key, o = None, []
        for ln in NAV:
            s = ln.strip()
            if s.endswith(":") and not s.startswith("-"): key = s[:-1]
            if s.startswith("- '") and key == "log_names" and s[3:-1] not in L: continue
            o.append(ln)
        open(f"{cfg}/scene_filter/navtest_shift_c{c}.yaml", "w").write("\n".join(o) + "\n"); open(f"{cfg}/navtest_shift_c{c}.yaml", "w").write(f"defaults:\n  - scene_filter: navtest_shift_c{c}\n\ndata_split: test\n")
        D = f"{ROOT}/chunk{c}"; ok = False
        for att in range(3):
            ok, _ = run(f"c{c}_download_{att}", f"set -e; rm -rf {D}; mkdir -p {D}/raw {D}/blobs; cd {D}/raw; for k in camera lidar; do curl -fsSL --retry 5 -o $k.tgz {HF}/openscene-v1.1/openscene_sensor_test_$k/openscene_sensor_test_${{k}}_{c}.tgz; "
                                       f"tar -xzf $k.tgz; rm $k.tgz; for l in {' '.join(L)}; do mkdir -p ../blobs/$l; cp -rl openscene-v1.1/sensor_blobs/test/$l/. ../blobs/$l/; done; rm -rf openscene-v1.1; done; cd ..; rm -rf raw")
            if ok: break
        DLOK[c] = ok; READY[c].set()
PLANNERS = [("dp", "gtrs_diffusion_policy", "gtrs_dp.ckpt", "none", "", "dp", "none"),
            ("gtrs_dense", "gtrs_dense_vov", "gtrs_dense_vov.ckpt", "DP", f"+combined_inference=true agent.config.vocab_path={DEV}/traj_final/8192.npy agent.pdm_gt_path=null", "combined", f"{DEV}/traj_final/8192.npy"),
            ("hydra_mdp", "hydra_mdp_vov", "hydra_mdp_vov.ckpt", "None", f"+combined_inference=false agent.config.vocab_path={DEV}/traj_final/16384.npy agent.pdm_gt_path=null", "hydra", f"{DEV}/traj_final/16384.npy")]
def task(gpu, c, v):
    t = f"c{c}_{v}"; DV = f"{ROOT}/ds_{t}"; os.makedirs(f"{DV}/navsim_logs", exist_ok=True); os.makedirs(f"{DV}/sensor_blobs", exist_ok=True); os.makedirs(f"{W}/shift/{v}", exist_ok=True)
    os.system(f"ln -sfn {DS0}/maps {DV}/maps; ln -sfn {DS0}/models {DV}/models"); B = f"{ROOT}/chunk{c}/blobs"
    if v.startswith("cam_"): ok, _ = run(f"{t}_prep", f"cp -r {B} {DV}/sensor_blobs/test && ln -sfn {DS0}/navsim_logs/test {DV}/navsim_logs/test && python {ROOT}/corrupt.py {v} {DV}", env=dict(os.environ))
    else: ok, _ = run(f"{t}_prep", f"ln -sfn {B} {DV}/sensor_blobs/test && mkdir -p {DV}/navsim_logs/test {DV}/src && for l in {' '.join(LOGS[c])}; do ln -sfn {DS0}/navsim_logs/test/$l.pkl {DV}/src/$l.pkl; done && {VENV}/bin/python {ROOT}/egofault.py {v} {DV}/src {DV}/navsim_logs/test", env=dict(os.environ))
    if not ok: return
    env = dict(BASE, NUPLAN_MAPS_ROOT=f"{DV}/maps", OPENSCENE_DATA_ROOT=DV, NAVSIM_TRAJPDM_ROOT=f"{DV}/traj_pdm_v2", CUDA_VISIBLE_DEVICES=str(gpu), MASTER_PORT=str(29500 + 10 * gpu)); dpp = f"{EXP}/{t}_dp.pkl"; res = {}
    for name, agent, ck, dp, extra, kind, vocab in PLANNERS:
        pkl = f"{EXP}/{t}_{name}.pkl"
        run(f"{t}_{name}", f"cd {DEV} && python navsim/planning/script/run_pdm_score_gpu_v2.py agent={agent} agent.checkpoint_path={ROOT}/ckpt/{ck} experiment_name=p24_{t}_{name} +cache_path=null metric_cache_path={MC} "
                           f"dataloader.params.batch_size=8 dataloader.params.num_workers=2 trainer.params.precision=32 +trainer.params.devices=1 train_test_split=navtest_shift_c{c} {extra}", env=dict(env, DP_PREDS=dpp if dp == "DP" else dp, SUBSCORE_PATH=pkl))
        if os.path.exists(pkl):
            _, o2 = run(f"{t}_{name}_extract", f"{VENV}/bin/python {ROOT}/extract.py {kind} {pkl} {W}/shift/{v}/{name}_c{c}.npz {vocab} {dpp}", env=env)
            for line in o2.splitlines():
                if line.startswith("RESULT_JSON "): res[name] = json.loads(line[12:])
            if name != "dp": os.remove(pkl)
    with LK: R["variants"][t] = res; save()
    os.system(f"rm -rf {DV} {dpp}")
Q = queue.Queue(); [Q.put((c, v)) for c, vs in JOBS for v in vs]
def lane(gpu):
    while True:
        try: c, v = Q.get_nowait()
        except queue.Empty: return
        READY[c].wait()
        if time.time() - T0 > TIME_LIMIT or not DLOK[c]: R["skipped"].append([c, v])
        else:
            try: task(gpu, c, v)
            except Exception as e: R["skipped"].append([c, v, repr(e)])
        with LK: LEFT[c] -= 1
        if LEFT[c] == 0: os.system(f"rm -rf {ROOT}/chunk{c}")
threading.Thread(target=fetch, daemon=True).start(); L2 = [threading.Thread(target=lane, args=(g,)) for g in (0, 1)]; [x.start() for x in L2]; [x.join() for x in L2]
R["done"] = True; R["total_sec"] = round(time.time() - T0); save(); LOG.close()
'''
def build(jobs, max_drives=None, limit=None):
    ct = json.load(open(R.parent.parent/"results/splits/log_partition.json"))["caltest_logs"]
    s = head + setup + body; s = s.replace("JOBS = []  ", "JOBS = " + json.dumps(jobs) + "  ", 1).replace("CT_LOGS = []  ", "CT_LOGS = " + json.dumps(ct) + "  ", 1).replace("MAX_DRIVES = None", f"MAX_DRIVES = {max_drives}", 1)
    if limit: s = s.replace("TIME_LIMIT = 11 * 3600", f"TIME_LIMIT = {limit}", 1)
    ast.parse(s); return s
def write(acc, slug, jobs, **kw):
    U = {1: "kaggle-user-1", 2: "kaggle-user-2", 3: "kaggle-user-3", 4: "kaggle-user-4"}[acc]; d = R.parent/f"accounts/k{acc}/{slug}"; d.mkdir(exist_ok=True); (d/f"{slug}.py").write_text(build(jobs, **kw))
    m = json.load(open(R.parent/"accounts/k4/p22_shift_w2a/kernel-metadata.json")); t = "eswa-" + slug.replace("_", "-"); m.update(id=f"{U}/{t}", title=t, code_file=f"{slug}.py", kernel_sources=[f"{U}/eswa-mc-q{acc}"]); json.dump(m, open(d/"kernel-metadata.json", "w"), indent=1); return d
if __name__ == "__main__": print(write(4, "p24_pilot", [[22, ["cam_dark", "ego_speed_bias"]]], max_drives=1))
