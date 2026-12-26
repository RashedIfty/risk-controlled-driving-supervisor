"""Stage B of the confirmation set (3.17), CPU only: keeps the sensor files that the planners load for the selected scenes (8 cameras x 4 frames, LiDAR of the current frame) and runs DiffusionDrive.
Input: the outputs of eswa-p31-newdrives-q<n>. Output: dd/c<n>.npz, sensors_q<n>.tar (for the GPU job), selected.json. Usage: build_p32.py <every k-th scene>"""
import ast, json, pathlib, re, sys
R = pathlib.Path(__file__).resolve().parent; ROOT = R.parent.parent; U = {1: "kaggle-user-1", 2: "kaggle-user-2", 3: "kaggle-user-3", 4: "kaggle-user-4"}
FETCH = r"""
import json, os, pickle, subprocess, sys, tarfile, threading
DS, W, HF, spec = sys.argv[1], sys.argv[2], sys.argv[3], json.load(open(sys.argv[4])); need = {}
for d in spec["drives"]:
    f = pickle.load(open(f"{DS}/navsim_logs/test/{d['drive']}.pkl", "rb")); ix = {x["token"]: i for i, x in enumerate(f)}; n = need.setdefault(d["chunk"], set())
    for t in spec["tokens"].get(d["drive"], []):
        i = ix[t]; n.update(c["data_path"] for x in f[i - 3: i + 1] for c in x["cams"].values()); n.add(f[i]["lidar_path"])
need = {c: v for c, v in need.items() if v}; print("chunks", len(need), "files", sum(map(len, need.values())), flush=True); miss = []
def get(chunk, kind, want):
    sp, k = chunk.replace("openscene_sensor_", "").rsplit("_", 1); url = f"{HF}/openscene-v1.1/openscene_sensor_{sp}_{kind}/openscene_sensor_{sp}_{kind}_{k}.tgz"; left = set(want)
    for att in range(3):
        try:
            p = subprocess.Popen(["curl", "-fsSL", url], stdout=subprocess.PIPE); tf = tarfile.open(fileobj=p.stdout, mode="r|gz")
            for m in tf:
                q = m.name.split(f"/sensor_blobs/{sp}/", 1)[-1] if m.isfile() else None
                if q in left: o = f"{DS}/sensor_blobs/test/{q}"; os.makedirs(os.path.dirname(o), exist_ok=True); open(o, "wb").write(tf.extractfile(m).read()); left.discard(q)
                if not left: break
            p.kill()
        except Exception as e: print(chunk, kind, "attempt", att, repr(e)[:200], flush=True)
        if not left: break
    print(chunk, kind, "kept", len(want) - len(left), "missing", len(left), flush=True); miss.extend(left)
jobs = [(c, kind, {x for x in v if x.lower().endswith(".pcd") == (kind == "lidar")}) for c, v in need.items() for kind in ("camera", "lidar")]
def lane():
    while jobs:
        try: j = jobs.pop(0)
        except IndexError: return
        get(*j)
T = [threading.Thread(target=lane) for _ in range(4)]; [t.start() for t in T]; [t.join() for t in T]
print("RESULT_JSON " + json.dumps({"files": sum(map(len, need.values())), "missing": len(miss), "examples": miss[:3]})); assert not miss
"""
def build(q, k):
    A = json.load(open(ROOT/"results/p30/new_drives.json")); new, ref = A["new"][str(q)], A["reference"][str(q)]; s = (R/"p13a_dd_quarter.py").read_text(); p31 = (R.parent/f"accounts/k{q}/p31_newdrives/p31_newdrives.py").read_text()
    get = p31[p31.index('GET = """'):p31.index('open(f"{ROOT}/get.py"')]; s = s[:s.index("# ---------------- stage 2")]
    def r(a, b, n=1):
        nonlocal s
        assert s.count(a) == n, (s.count(a), a); s = s.replace(a, b)
    r("Q = 0\n", f"Q = {q}; EVERY = {k}\nNEW = json.loads({json.dumps(json.dumps(new))}); REF = {ref!r}\n"); r("p13a_log.txt", "p32_log.txt", 2); r("p13a_results.json", "p32_results.json", 2)
    i = s.index('               f"uv venv {V2}'); j = s.index("run(\"S2_data\""); s = s[:i].rstrip().removesuffix("&& \"") + '", BASE)\n' + s[j:]              # the v2 environment is not needed
    i = s.index('               f"curl -sL -o meta.tgz'); j = s.index("CKPT = f"); s = s[:i] + '               "mkdir -p navsim_logs/test sensor_blobs/test", BASE)\n' + s[j:]
    i = s.index("tars = glob.glob("); j = s.index("import re\n"); s = s[:i] + '''import csv
flt = glob.glob(f"/kaggle/input/**/filter_q{Q}.csv", recursive=True)[0]; rows = sorted((r["log_name"], r["token"]) for r in csv.DictReader(open(flt)) if r["keep"] == "True" and r["log_name"] != REF)[::EVERY]
drives = [d for d in NEW if any(l == d["drive"] for l, _ in rows)]; SEL = {"drives": drives, "tokens": {d["drive"]: [t for l, t in rows if l == d["drive"]] for d in drives}}; json.dump(SEL, open(f"{W}/selected.json", "w")); R["selected"] = {"scenes": len(rows), "drives": len(drives)}; save()
''' + get + '''open(f"{ROOT}/get.py", "w").write(GET); json.dump({sp: [x["drive"] for x in drives if x["split"] == sp] for sp in ("test", "trainval")}, open(f"{ROOT}/want.json", "w"))
run("S2b_metadata", f"python3 {ROOT}/get.py {ROOT}/want.json {DS}/navsim_logs/test", BASE)
FETCH = r"""''' + FETCH + '''"""
open(f"{ROOT}/fetch.py", "w").write(FETCH); ok, out = run("S4_sensors", f"python3 {ROOT}/fetch.py {DS} {W} {HF} {W}/selected.json", BASE); R["sensors"] = [l for l in out.splitlines() if l.startswith("RESULT_JSON ")]; save()
''' + s[j:]
    i = s.index("def write_filter("); j = s.index("# ---------------- stage 1"); s = s[:i] + '''fl = f"{DEVD}/navsim/planning/script/config/common/train_test_split/scene_filter/new_q{Q}.yaml"
open(fl, "w").write("\\n".join(["_target_: navsim.common.dataclasses.SceneFilter", "_convert_: 'all'", "num_history_frames: 4", "num_future_frames: 10", "frame_interval: 1", "has_route: true", "max_scenes: null", "log_names:"] + [f"  - '{d['drive']}'" for d in drives] + ["tokens:"] + [f"  - '{t}'" for _, t in rows]) + "\\n")
''' + s[j:]
    i = s.index("chunks = json.load("); s = s[:i] + '''run("S5_pack", f"cd {DS} && tar -cf {W}/sensors_q{Q}.tar sensor_blobs/test navsim_logs/test && ls -la {W}", BASE)
ok, out = run("S6_dd", f"cd {DEVD} && python {ROOT}/dump_dd.py {DEVD} {DS} {CKPT} new_q{Q} {W}/dd/c{Q}.npz", ENVD)
R["dd"] = [json.loads(l[12:]) for l in out.splitlines() if l.startswith("RESULT_JSON ")]; R["done"] = True; save(); LOG.close()
'''
    ast.parse(s); ast.parse(FETCH); return s
if __name__ == "__main__":
    k = int(sys.argv[1])
    for q, u in U.items():
        t = f"eswa-p32-newdd-q{q}"; d = R.parent/f"accounts/k{q}/p32_newdd"; d.mkdir(exist_ok=True); (d/"p32_newdd.py").write_text(build(q, k))
        json.dump({"id": f"{u}/{t}", "title": t, "code_file": "p32_newdd.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": [f"{u}/eswa-p31-newdrives-q{q}"], "model_sources": []}, open(d/"kernel-metadata.json", "w"), indent=1); print(d)
