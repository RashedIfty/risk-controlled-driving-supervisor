"""Corrected run-time check for the shift chunks that were scored with the first check (D-6). CPU only, no sensor data: plans and DiffusionDrive detections come from the stored kernel outputs.
Labels are not recomputed. Calibration/test drives only. The scorer is build_p26.scorer(), the rest is taken from the tested p23 kernel."""
import ast, json, pathlib
import build_p26 as G
R = pathlib.Path(__file__).resolve().parent; U = G.U; CAM = ["cam_dark", "cam_fog", "cam_blur", "cam_drop_f0"]; EGO = ["ego_speed_bias", "ego_speed_stuck"]
# account -> chunks and kernels with the stored outputs. Chunk 24: camera variants only, because its ego faults are scored completely by p25_score_c24.
JOBS = {1: ({24: CAM}, ["eswa-p23-shift-score-w1", "eswa-p22-shift-w1"]),
        2: ({14: CAM + EGO, 10: EGO + ["cam_drop_f0"]}, ["eswa-p23-shift-score-w1", "eswa-p22-shift-w1", "eswa-p22-shift-w1ego", "eswa-p23-shift-score-w2a", "eswa-p22-shift-w2a"]),
        3: ({3: CAM, 21: EGO}, ["eswa-p23-shift-score-w1a", "eswa-p23-shift-score-w1b", "eswa-p23-shift-score-w1c", "eswa-p23-shift-score-w1d", "eswa-p22-shift-w1", "eswa-p23-shift-score-w2a", "eswa-p22-shift-w2a"]),
        4: ({22: CAM + EGO, 28: EGO + ["cam_drop_f0", "cam_blur"]}, ["eswa-p23-shift-score-w1", "eswa-p22-shift-w1", "eswa-p22-shift-w1ego", "eswa-p23-shift-score-w2a", "eswa-p22-shift-w2a"])}
LOOP = '''
open(f"{DEV2}/navsim/planning/script/run_p23_score.py", "w").write(SCORER)
allf = sorted(glob.glob("/kaggle/input/**/*.npz", recursive=True)); R["n_npz"] = len(allf)
for v in sorted({v for c in CHUNKS.values() for v in c}):
    npz = []
    for c, vs in CHUNKS.items():
        if v not in vs: continue
        dd = [f for f in allf if f.endswith(f"/ddshift/{v}/dd_c{c}.npz")]; assert len(dd) == 1, (v, c, dd)
        for p in ("dp", "gtrs_dense", "hydra_mdp"):
            g = [f for f in allf if f.endswith(f"/shift/{v}/{p}_c{c}.npz")]; assert len(g) == 1, (v, c, p, g); npz += g
        npz += dd
    ok, out = run(f"{v}_score", f"cd {DEV2} && python navsim/planning/script/run_p23_score.py metric_cache_path={MC} experiment_name=p27_{v}",
                  env=dict(env_for(DEV2, V2, DS0), RT_ONLY="1", NPZ_LIST=json.dumps(npz), OUT_CSV=f"{W}/rt/{v}.csv.gz", OUT_NPZ=f"/tmp/{v}_cands.npz"))
    for line in out.splitlines():
        if line.startswith("RESULT_JSON "): R["score"][v] = json.loads(line[12:])
    save()
R["done"] = True; save(); LOG.close()
'''
def build(a):
    s = (R/"p23_shift_score.py").read_text(); ct = json.load(open(R.parent.parent/"results/splits/log_partition.json"))["caltest_logs"]; ch = JOBS[a][0]
    def cut(x, y, new):                                    # replaces the text from x up to (not including) y
        nonlocal s
        assert s.count(x) == 1, x; i = s.index(x); j = s.index(y, i); s = s[:i] + new + s[j:]
    cut("CHUNK = -1\n", "W = ", f"CHUNKS = {ch!r}\nCT_LOGS = {json.dumps(ct)}\n"); cut("VARIANTS = [", "for d in (DS0", "")
    s = s.replace('{"chunk": CHUNK, ', '{"chunks": str(CHUNKS), ').replace('f"{W}/ddshift", f"{W}/shift_scores"', 'f"{W}/rt"').replace("p23_log.txt", "p27_log.txt").replace("p23_results.json", "p27_results.json")
    cut('f"uv venv {VD} --python 3.9', 'f"uv venv {V2}', "")
    cut('f"curl -sL -o chunkmap.json', "CKPT = ", 'f"curl -sL -o chunkmap.json {HF}/openscene-v1.1/openscene_sensor_test_0-31.json")\n')
    cut("CKPT = ", 'logs = set(', ""); cut('logs = set(', "def write_filter", 'cm = json.load(open(f"{DS0}/chunkmap.json")); logs = {l for c in CHUNKS for l in cm[f"openscene_sensor_test_{c}"]} & set(CT_LOGS); R["logs"] = sorted(logs)\n')
    s = s.replace('write_filter(DEVD, "navtest_shift"); ', ""); cut("DUMP = r'''", "SCORER = r'''", "")
    i = s.index("SCORER = r'''") + len("SCORER = r'''"); j = s.index("'''", i); s = s[:i] + G.scorer() + "'''\n" + LOOP; ast.parse(s); return s
def write(a):
    slug = "p27_rtshift"; t = "eswa-p27-rtshift"; d = R.parent/f"accounts/k{a}/{slug}"; d.mkdir(exist_ok=True); (d/f"{slug}.py").write_text(build(a))
    m = json.load(open(R.parent/"accounts/k2/p23_shift_score_w2a/kernel-metadata.json")); m.update(id=f"{U[a]}/{t}", title=t, code_file=f"{slug}.py", kernel_sources=[f"{U[a]}/{x}" for x in JOBS[a][1]]); json.dump(m, open(d/"kernel-metadata.json", "w"), indent=1); return d
if __name__ == "__main__": print([str(write(a)) for a in JOBS])
