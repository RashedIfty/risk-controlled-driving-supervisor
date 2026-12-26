# P1-2 (started early, CPU only): NAVSIM v2 metric cache for one quarter of navtest.
# Quarter q covers OpenScene test sensor chunks 8(q-1) .. 8(q-1)+7. The navtest token list is kept;
# log_names are restricted to the navtest logs of these chunks. The cache is saved as kernel output
# (/kaggle/working/metric_cache_q{q}.tar) for later kernels on the same account.
import json, os, subprocess, time, re
Q = int(open("/kaggle/input/quarter.txt").read()) if os.path.exists("/kaggle/input/quarter.txt") else int(os.environ.get("QUARTER", "0") or 0)
W = "/kaggle/working"; ROOT = "/tmp/nw"
DS = f"{ROOT}/dataset"; EXP = f"{ROOT}/exp"; DEV = f"{ROOT}/navsim"; VENV = f"{ROOT}/venv"
HF = "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main"
for d in (DS, EXP): os.makedirs(d, exist_ok=True)
LOG = open(f"{W}/mc_log.txt", "w"); R = {"quarter": Q, "steps": {}}
ENV = dict(os.environ, NUPLAN_MAP_VERSION="nuplan-maps-v1.0", NUPLAN_MAPS_ROOT=f"{DS}/maps", NAVSIM_EXP_ROOT=EXP,
           NAVSIM_DEVKIT_ROOT=DEV, OPENSCENE_DATA_ROOT=DS, PATH=f"{VENV}/bin:" + os.environ["PATH"])
def save(): json.dump(R, open(f"{W}/mc_results.json", "w"), indent=1)
def run(name, cmd, timeout=11 * 3600):
    t0 = time.time(); LOG.write(f"\n===== {name}\n$ {cmd}\n"); LOG.flush()
    try:
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, env=ENV, timeout=timeout)
        out, rc = (p.stdout or "") + (p.stderr or ""), p.returncode
    except subprocess.TimeoutExpired as e:
        out, rc = f"TIMEOUT {e}", -9
    LOG.write(out[-30000:]); LOG.flush()
    R["steps"][name] = {"ok": rc == 0, "rc": rc, "sec": round(time.time() - t0, 1), "tail": out[-2000:]}
    save(); return rc == 0, out

run("S1_env", f"pip install -q uv && uv python install 3.9 && uv venv {VENV} --python 3.9 && "
              f"git clone --depth 1 https://github.com/autonomousvision/navsim.git {DEV} && cd {DEV} && git rev-parse HEAD && "
              f"uv pip install --python {VENV}/bin/python -e . 2>&1 | tail -3")
run("S2_data", f"cd {DS} && curl -sL -o maps.zip https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip "
               f"&& unzip -q maps.zip && rm maps.zip && mv nuplan-maps-v1.0 maps && "
               f"curl -sL -o meta.tgz {HF}/openscene-v1.1/openscene_metadata_test.tgz && tar -xzf meta.tgz && rm meta.tgz && "
               f"mkdir -p navsim_logs && (mv openscene-v1.1/meta_datas/test navsim_logs/test 2>/dev/null || mv openscene-v1.1/meta_datas navsim_logs/test) && "
               f"curl -sL -o chunkmap.json {HF}/openscene-v1.1/openscene_sensor_test_0-31.json")
try:
    chunks = json.load(open(f"{DS}/chunkmap.json"))
    want = set(l for i in range(8 * (Q - 1), 8 * (Q - 1) + 8) for l in chunks[f"openscene_sensor_test_{i}"])
    cfg = f"{DEV}/navsim/planning/script/config/common/train_test_split"
    out, key, n = [], None, 0
    for ln in open(f"{cfg}/scene_filter/navtest.yaml").read().splitlines():
        s = ln.strip()
        if s.endswith(":") and not s.startswith("-"): key = s[:-1]
        if s.startswith("- '") and key == "log_names":
            if s[3:-1] not in want: continue
            n += 1
        out.append(ln)
    open(f"{cfg}/scene_filter/navtest_q{Q}.yaml", "w").write("\n".join(out) + "\n")
    open(f"{cfg}/navtest_q{Q}.yaml", "w").write(f"defaults:\n  - scene_filter: navtest_q{Q}\n\ndata_split: test\n")
    R["steps"]["S3_subset"] = {"ok": n > 0, "navtest_logs": n}
except Exception as e:
    R["steps"]["S3_subset"] = {"ok": False, "error": repr(e)}
save()
MC = f"{EXP}/metric_cache_q{Q}"
run("S4_metric_cache", f"cd {DEV} && python navsim/planning/script/run_metric_caching.py train_test_split=navtest_q{Q} metric_cache_path={MC}")
run("S5_pack", f"n=$(find {MC} -name '*.pkl*' | wc -l); echo entries=$n; du -sh {MC}; cd {EXP} && tar -cf {W}/metric_cache_q{Q}.tar metric_cache_q{Q} && ls -la {W}")
R["done"] = True; save(); LOG.close()
