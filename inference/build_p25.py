"""CPU scoring kernel for the extended shift sets: one chunk per kernel. Patches the tested p23_shift_score.py in five places only:
the corrected run-time check of build_p26 (one batch per planner, no human trajectory); chunk and variants; calibration/test drives only; sensor files of other drives removed; planner inputs of this chunk only."""
import ast, json, pathlib
import build_p26 as G
R = pathlib.Path(__file__).resolve().parent; U = {1: "kaggle-user-1", 2: "kaggle-user-2", 3: "kaggle-user-3", 4: "kaggle-user-4"}
def build(chunk, variants):
    s = (R/"p23_shift_score.py").read_text(); ct = json.load(open(R.parent.parent/"results/splits/log_partition.json"))["caltest_logs"]
    def r(a, b):
        nonlocal s
        assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
    r("CHUNK = -1\n", f"CHUNK = {chunk}\n")
    r('VARIANTS = ["clean", "cam_dark", "cam_fog", "cam_blur", "cam_drop_f0", "ego_speed_bias", "ego_speed_stuck"]', "VARIANTS = " + json.dumps(variants))
    r('logs = set(json.load(open(f"{DS0}/chunkmap.json"))[f"openscene_sensor_test_{CHUNK}"])\n',
      'CT_LOGS = ' + json.dumps(ct) + '\nlogs = set(json.load(open(f"{DS0}/chunkmap.json"))[f"openscene_sensor_test_{CHUNK}"]) & set(CT_LOGS); R["logs"] = sorted(logs)\n'
      'for d in os.listdir(f"{DS0}/sensor_blobs/test"):\n    if d not in logs: shutil.rmtree(f"{DS0}/sensor_blobs/test/{d}")\n')
    r('glob.glob("/kaggle/input/**/shift/*/*_c*.npz", recursive=True)', 'glob.glob(f"/kaggle/input/**/shift/*/*_c{CHUNK}.npz", recursive=True)')
    i = s.index("SCORER = r'''") + len("SCORER = r'''"); s = s[:i] + G.scorer() + s[s.index("'''", i):]
    ast.parse(s); return s
def write(acc, chunk, variants, sources, tag=""):
    slug = f"p25_score_c{chunk}{tag}"; t = "eswa-" + slug.replace("_", "-"); d = R.parent/f"accounts/k{acc}/{slug}"; d.mkdir(exist_ok=True); (d/f"{slug}.py").write_text(build(chunk, variants))
    m = json.load(open(R.parent/"accounts/k2/p23_shift_score_w2a/kernel-metadata.json")); m.update(id=f"{U[acc]}/{t}", title=t, code_file=f"{slug}.py", kernel_sources=[f"{U[acc]}/{x}" for x in sources]); json.dump(m, open(d/"kernel-metadata.json", "w"), indent=1); return d
if __name__ == "__main__":
    for c in range(32): build(c, ["cam_dark"])
    print("all 32 chunks build")
