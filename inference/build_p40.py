"""build_p40.py: time of the PDM-Closed plan on the 1,000 scenes of the last speed test (p39). CPU, one process, one thread, official NAVSIM code.
Per scene: 'cold' = first computation, 'warm' = immediate repetition. Separate times: route (initialize and route correction, needed once per route), drivable map of the surroundings, proposals and selection."""
import ast, csv, json, pathlib
R = pathlib.Path(__file__).resolve().parent; ROOT = R.parent.parent; U = {1: "kaggle-user-1", 2: "kaggle-user-2", 3: "kaggle-user-3", 4: "kaggle-user-4"}
PATCH = r'''
import os as _os, time as _t
def _timed(self, init, inp):
    import csv as _csv
    for run in ("cold", "warm"):
        a = _t.perf_counter(); self.initialize(init); b = _t.perf_counter(); gc.disable(); ego, _ = inp.history.current_state; self._route_roadblock_correction(ego); c = _t.perf_counter()
        self._drivable_area_map = PDMDrivableMap.from_simulation(self._map_api, ego, self._map_radius); d = _t.perf_counter(); tr = self._get_closed_loop_trajectory(inp); e = _t.perf_counter(); gc.enable()
        with open(_os.environ["PDM_CSV"], "a") as f: _csv.writer(f).writerow([_os.environ["CUR_TOKEN"], self._map_api.map_name, run, b - a, c - b, d - c, e - d])
    self._iteration = 1; return tr
PDMClosedPlanner.timed = _timed
'''
def build(q):
    s = (R/"metric_cache_quarter.py").read_text(); T = sorted({r["token"] for r in csv.DictReader(open(ROOT/f"results/p26/gc/q{q}/compare3_q{q}.csv"))}); assert len(T) == 250
    def r(a, b):
        nonlocal s
        assert s.count(a) == 1, a; s = s.replace(a, b)
    i = s.index("Q = int(open("); j = s.index("\n", i); s = s[:i] + f"Q = {q}; TOK = set({json.dumps(T)})" + s[j:]
    r("        out.append(ln)\n", "        if s.startswith(\"- '\") and key == \"tokens\" and s[3:-1] not in TOK: continue\n        out.append(ln)\n")
    k = s.index("MC = f"); s = s[:k] + f'''P = f"{{DEV}}/navsim/planning"; f = f"{{P}}/simulation/planner/pdm_planner/pdm_closed_planner.py"; open(f, "a").write({PATCH!r})
f = f"{{P}}/metric_caching/metric_cache_processor.py"; x = open(f).read(); a = "self._pdm_closed.initialize(planner_initialization)"; b = "self._pdm_closed.compute_planner_trajectory(planner_input)"; assert x.count(a) == 1 and x.count(b) == 1
x = x.replace(a, "import os; os.environ['CUR_TOKEN'] = scenario.token").replace(b, "self._pdm_closed.timed(planner_initialization, planner_input)"); open(f, "w").write(x)
ENV.update(PDM_CSV=f"{{W}}/pdm_time_q{{Q}}.csv", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
run("S4_time", f"cd {{DEV}} && python navsim/planning/script/run_metric_caching.py train_test_split=navtest_q{{Q}} metric_cache_path={{EXP}}/mc worker=sequential && wc -l {{W}}/pdm_time_q{{Q}}.csv")
run("S5_same", f"cd {{EXP}} && find mc -name '*.pkl*' | wc -l && lscpu | grep 'Model name'")
R["done"] = True; save(); LOG.close()
'''
    ast.parse(s); return s
if __name__ == "__main__":
    for q, u in U.items():
        d = R.parent/f"accounts/k{q}/p40_pdm"; d.mkdir(exist_ok=True); (d/"p40_pdm.py").write_text(build(q))
        json.dump({"id": f"{u}/eswa-p40-pdm", "title": "eswa-p40-pdm", "code_file": "p40_pdm.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}, open(d/"kernel-metadata.json", "w"), indent=1); print(d)
