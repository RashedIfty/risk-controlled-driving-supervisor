"""Confirmation set (3.17), last two jobs per account.
 p37 (GPU): the four GTRS-family planners on the selected scenes of the new drives. Built from p13b_gtrs_quarter.py; the sensor files, the metadata and the scene list come from eswa-p32-newdd-q<n>, the metric cache from eswa-p31-newdrives-q<n>.
 p38 (CPU): labels and corrected run-time check for all five planners, scorer of build_p26 (labels in one batch with all planners, as on navtest; check in one batch per planner).
Usage: build_p37.py [test]   (test: p38 on 24 scenes of DiffusionDrive only, before the GPU job exists)"""
import ast, json, pathlib, sys
import build_p26 as G
R = pathlib.Path(__file__).resolve().parent; U = G.U
def rep(s, a, b, n=1): assert s.count(a) == n, (s.count(a), a); return s.replace(a, b)
def gpu(q):
    s = (R/"p13b_gtrs_quarter.py").read_text(); s = rep(s, "Q = 0\n", f"Q = {q}\n"); s = rep(s, "p13b_log.txt", "p37_log.txt", 2); s = rep(s, "p13b_results.json", "p37_results.json", 2)
    i = s.index('               f"curl -sL -o meta.tgz'); j = s.index('run("S3_assets"'); s = s[:i].rstrip().removesuffix('&& "') + '", )\n' + s[j:]
    i = s.index("tars = glob.glob("); j = s.index("# exit right after"); s = s[:i] + '''f1 = lambda n: (glob.glob(f"/kaggle/input/**/{n}", recursive=True) + [None])[0]
SENS, CACHE, SEL = f1(f"sensors_q{Q}.tar"), f1(f"metric_cache_new_q{Q}.tar"), f1("selected.json"); R["inputs"] = [SENS, CACHE, SEL]; save(); assert SENS and CACHE and SEL
ok, out = run("S4_restore", f"tar -xf '{CACHE}' -C {EXP} && tar -xf '{SENS}' -C {DS} && ls {DS} {DS}/navsim_logs/test | head -30 && du -sh {DS}/sensor_blobs {EXP}/metric_cache_new_q{Q}"); assert ok, out[-800:]
MC = f"{EXP}/metric_cache_new_q{Q}"; sel = json.load(open(SEL)); drives = sorted(d for d, t in sel["tokens"].items() if t); toks = [t for d in drives for t in sel["tokens"][d]]; R["selected"] = {"scenes": len(toks), "drives": len(drives)}; save()

''' + s[j:]
    i = s.index("def write_filter("); j = s.index("EXTRACT = r'''"); s = s[:i] + '''cfg = f"{DEV}/navsim/planning/script/config/common/train_test_split"
open(f"{cfg}/scene_filter/new_q{Q}.yaml", "w").write("\\n".join(["_target_: navsim.common.dataclasses.SceneFilter", "_convert_: 'all'", "num_history_frames: 4", "num_future_frames: 10", "frame_interval: 1", "has_route: true", "max_scenes: null", "log_names:"] + [f"  - '{d}'" for d in drives] + ["tokens:"] + [f"  - '{t}'" for t in toks]) + "\\n")
open(f"{cfg}/new_q{Q}.yaml", "w").write(f"defaults:\\n  - scene_filter: new_q{Q}\\n\\ndata_split: test\\n")

''' + s[j:]
    i = s.index('chunks = json.load(open(f"{DS}/chunkmap.json"))'); j = s.index('    dp_pkl = f"{EXP}/dp_c{i}.pkl"'); s = s[:i] + "for i in [Q]:\n    R[\"chunks\"][i] = {}\n" + s[j:]
    s = rep(s, "train_test_split=navtest_c{i}", "train_test_split=new_q{Q}"); s = rep(s, "experiment_name=p13b_{name}_c{i}", "experiment_name=p37_{name}"); s = rep(s, '    run(f"C{i}_cleanup", f"rm -rf {DS}/sensor_blobs/test/* {EXP}/dp_c{i}.pkl")\n', ""); ast.parse(s); return s
def cpu(q, test=False):
    s = G.build(q); s = rep(s, "os.environ['RT_ONLY'] = '1'\n", ""); s = rep(s, "metric_cache_q{Q}.tar", "metric_cache_new_q{Q}.tar", s.count("metric_cache_q{Q}.tar")); s = rep(s, "metric_cache_path={EXP}/metric_cache_q{Q}", "metric_cache_path={EXP}/metric_cache_new_q{Q}", s.count("metric_cache_path={EXP}/metric_cache_q{Q}"))
    k = s.index('_, bout = run("S3b_bench"'); s = s[:k] + s[s.index('ok, out = run("S4_score"'):]; s = s.replace("p26_log.txt", "p38_log.txt").replace("p26_results.json", "p38_results.json").replace("rt_q{Q}", "new_q{Q}").replace("gtrs_q{Q}.npz", "npz_new_q{Q}.npz")
    a = "    jobs = [(t, per, i) for i, (t, per) in enumerate(items) if t in have]\n"; s = rep(s, a, a + ("    jobs = jobs[::max(1, len(jobs) // 24)][:24]\n" if test else "    assert all(len(p) == 5 for _, p, _ in jobs), 'a planner is missing'\n")); ast.parse(s); return s
def write(q, slug, code, src, on_gpu):
    t = f"eswa-{slug.replace('_', '-')}-q{q}"; d = R.parent/f"accounts/k{q}/{slug}"; d.mkdir(exist_ok=True); (d/f"{slug}.py").write_text(code); m = {"id": f"{U[q]}/{t}", "title": t, "code_file": f"{slug}.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": on_gpu, "enable_tpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": [f"{U[q]}/{x}-q{q}" for x in src], "model_sources": []}
    if on_gpu: m["machine_shape"] = json.load(open(R.parent/f"accounts/k{q}/p13b_gtrs_q{q}/kernel-metadata.json")).get("machine_shape", "NvidiaTeslaT4")
    json.dump(m, open(d/"kernel-metadata.json", "w"), indent=1); print(d.name, q)
if __name__ == "__main__":
    A, B, C = "eswa-p31-newdrives", "eswa-p32-newdd", "eswa-p37-newgtrs"
    for q in U:
        write(q, "p37_newgtrs", gpu(q), [A, B], True); write(q, "p38_newscore", cpu(q), [A, B, C], False); write(q, "p38_test", cpu(q, True), [A, B], False)
