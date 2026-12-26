"""Corrected run-time check (log 2026-12-23). The first version scored the plans of all planners and the recorded human trajectory in one batch, and NAVSIM normalises the progress
by the best plan of the batch. Here every planner has its own batch: PDM-Closed, chosen plan, 20 candidates, two braking plans. No human trajectory. Rows carry the column 'planner'.
scorer(): the tested p23 scorer with only the run-time part replaced. write(): clean navtest quarter, run-time check only (labels are unchanged and not recomputed)."""
import ast, json, pathlib
R = pathlib.Path(__file__).resolve().parent; U = {1: "kaggle-user-1", 2: "kaggle-user-2", 3: "kaggle-user-3", 4: "kaggle-user-4"}
NEW_RT = '''        keep = detected(tok, mc)
        for P, (chosen, cands) in per.items():                 # one batch per planner, as in a vehicle; the human trajectory is never included
            t1 = time.time()
            nm = ["pdm_closed", f"{P}_chosen"] + [f"{P}_cand_{k:02d}" for k in range(cands.shape[0])] + [f"{P}_brake_chosen_path", "brake_pdm_path"]
            pl = [Trajectory(chosen, TS)] + [Trajectory(c, TS) for c in cands] + [Trajectory(brake_along(chosen, v0), TS), Trajectory(brake_along(rel_poses_of_global(mc.trajectory, mc), v0), TS)]
            ar = [get_trajectory_as_array(mc.trajectory, samp, mc.ego_state.time_point)] + [get_trajectory_as_array(transform_trajectory(p, mc.ego_state), samp, mc.ego_state.time_point) for p in pl]
            t2 = time.time(); st = sim.simulate_proposals(np.stack(ar), mc.ego_state); t3 = time.time()
            for mode, kp in (("rt_cv", None), ("rt_cv_perc", keep)):
                if mode == "rt_cv_perc" and keep is None: continue
                t4 = time.time(); G["cv"].keep_tokens = kp
                q = G["rt"].score_proposals(st, mc.observation, mc.centerline, mc.route_lane_ids, mc.drivable_area_map, mc.map_parameters, G["cv"].simulate_environment(st[1], mc), mc.past_human_trajectory)
                tt = dict(t_prep=t2 - t1, t_sim=t3 - t2, t_check=time.time() - t4, planner=P)
                rows += [{"token": tok, "plan": n, "mode": mode, **row_of(q[j]), **tt} for j, n in enumerate(nm)]
            G["cv"].keep_tokens = None
        for r in rows: r["log_name"] = mc.log_name; r["v0"] = v0
'''
DET = '''
def detected(tok, mc):
    """Track tokens of the current objects within 2 m of a detection (None without detections)."""
    det = G["dets"].get(tok)
    if det is None: return None
    x0, y0, h0 = mc.ego_state.rear_axle.x, mc.ego_state.rear_axle.y, mc.ego_state.rear_axle.heading; c_, s_ = np.cos(-h0), np.sin(-h0); keep = set()
    for o in mc.current_tracked_objects[0].tracked_objects.tracked_objects:
        dx, dy = o.center.x - x0, o.center.y - y0; ex, ey = c_ * dx - s_ * dy, s_ * dx + c_ * dy
        if len(det) and np.min(np.hypot(det[:, 0] - ex, det[:, 1] - ey)) <= 2.0: keep.add(o.track_token)
    return keep

'''
def scorer():
    s = (R/"p23_shift_score.py").read_text(); i = s.index("SCORER = r'''") + len("SCORER = r'''"); s = s[i:s.index("'''", i)]
    a = '        t1 = time.time()\n        G["cv"].keep_tokens = None\n'; b = '        for r in rows: r["t_batch"] = t_batch; r["t_rt"] = t_rt; r["log_name"] = mc.log_name; r["v0"] = v0\n'; assert s.count(a) == 1 and s.count(b) == 1
    s = s[:s.index(a)] + NEW_RT + s[s.index(b) + len(b):]
    def r(x, y):
        nonlocal s
        assert s.count(x) == 1, x; s = s.replace(x, y)
    r("        plans = {\"pdm_closed\": None,", "        rows = []\n        plans = {\"pdm_closed\": None,")
    # RT_ONLY: labels already exist (clean navtest)
    i = s.index("        names = list(plans)\n"); j = s.index("        keep = detected(tok, mc)\n"); lab = s[i:j]
    s = s[:i] + "        if os.environ.get('RT_ONLY') != '1':\n" + "".join("    " + l + "\n" if l else "\n" for l in lab.rstrip("\n").split("\n")) + s[j:]
    r("    jobs = [(t, per, i) for i, (t, per) in enumerate(items) if t in have]\n", "    jobs = [(t, per, i) for i, (t, per) in enumerate(items) if t in have]\n    if os.environ.get('BENCH'):\n        import cProfile, pstats\n        jobs = jobs[:: max(1, len(jobs) // int(os.environ['BENCH']))][: int(os.environ['BENCH'])]; score_token(jobs[0]); pr = cProfile.Profile(); T = []\n        for jb in jobs:\n            for P in list(jb[1]): T += [{k: x[k] for k in ('planner', 'mode', 't_prep', 't_sim', 't_check')} for x in score_token((jb[0], {P: jb[1][P]}, 1)) if x.get('plan') == 'pdm_closed']\n        pd.DataFrame(T).to_csv(os.environ['OUT_CSV'], index=False); pr.enable(); [score_token((jb[0], {P: jb[1][P]}, 1)) for jb in jobs[:15] for P in list(jb[1])]; pr.disable(); pstats.Stats(pr).sort_stats('cumulative').print_stats(45); return\n")
    r("def brake_along(poses, v0, a=4.0):", (R/"rt_scorer.py").read_text() + DET + "def brake_along(poses, v0, a=4.0):")
    r('    G["cv"] = CVAllAgents(G["sim"].proposal_sampling)\n', '    G["cv"] = CVAllAgents(G["sim"].proposal_sampling)\n    for k, c in (("rt", RTScorer), ("fast", FastRT)): G[k] = instantiate(cfg.scorer); G[k].__class__ = c\n')
    r("    if os.environ.get('BENCH'):\n", "    if os.environ.get('ONLY_TOKENS'): only = set(json.load(open(os.environ['ONLY_TOKENS']))); jobs = [x for x in jobs if x[0] in only]\n    if os.environ.get('COMPARE'): compare_fast(jobs[:: max(1, len(jobs) // int(os.environ['COMPARE']))][: int(os.environ['COMPARE'])]); return\n    if os.environ.get('BENCH'):\n")
    ast.parse(s); return s
def build(q, limit=None):
    s = (R/"p14b_gtrs_score.py").read_text(); i = s.index("SCORER = r'''") + len("SCORER = r'''"); j = s.index("'''", i); s = s[:i] + scorer() + s[j:]
    def r(x, y, n=1):
        nonlocal s
        assert s.count(x) == n, (x, s.count(x)); s = s.replace(x, y)
    r("Q = 0\n", f"Q = {q}\nos.environ['RT_ONLY'] = '1'\n")
    if limit: r("save()\n\n\n", f"npzs = [f for f in npzs if any(f.endswith(f'_c{{c}}.npz') or f.endswith(f'/dd/c{{c}}.npz') for c in {limit})]; save()\n\n\n") if s.count("save()\n\n\n") == 1 else r("R[\"n_npz\"] = len(npzs)", f"npzs = [f for f in npzs if any(f.endswith(f'_c{{c}}.npz') or f.endswith(f'/dd/c{{c}}.npz') for c in {limit})]; R[\"n_npz\"] = len(npzs)")
    k0 = s.index("SCORER = r'''"); s = s[:k0] + "assert npzs, 'no planner outputs found for the requested chunks'\n" + s[k0:]
    k = s.index('ok, out = run("S4_score"'); call = s[k:s.index("for line in out.splitlines()", k)]
    s = s[:k] + call.replace('"S4_score"', '"S3b_bench"').replace("experiment_name=p14b_q{Q}", "experiment_name=p26_bench").replace("dict(ENV2,", "dict(ENV2, BENCH='60', OMP_NUM_THREADS='1',").replace("gtrs_scores_q{Q}.csv.gz", "bench_q{Q}.csv").replace("ok, out =", "_, bout =") + 'open(f"{W}/bench_profile.txt", "w").write(bout)\n' + s[k:]
    s = s.replace("p14b_log.txt", "p26_log.txt").replace("p14b_results.json", "p26_results.json").replace("gtrs_scores_q{Q}", "rt_q{Q}"); ast.parse(s); return s
def write(q, slug, **kw):
    t = "eswa-" + slug.replace("_", "-"); d = R.parent/f"accounts/k{q}/{slug}"; d.mkdir(exist_ok=True); (d/f"{slug}.py").write_text(build(q, **kw)); src = next((R.parent/f"accounts/k{q}").glob("p14b_gtrs_score_q*/kernel-metadata.json"))
    m = json.load(open(src)); m.update(id=f"{U[q]}/{t}", title=t, code_file=f"{slug}.py"); json.dump(m, open(d/"kernel-metadata.json", "w"), indent=1); return d
if __name__ == "__main__":
    print(write(4, "p26_pilot", limit=[28])); [print(write(q, f"p26_rtcheck_q{q}")) for q in (1, 2, 3, 4)]
