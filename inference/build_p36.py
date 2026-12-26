"""Latent features of DiffusionDrive on navtest (CPU only), for the second part of H4 and the latent-probe baseline. Built from p13a_dd_quarter.py: same environment, checkpoint, seeds and inputs.
Stored per scene: q_mode = feature of the chosen mode before the last refinement head (256), q_ego = trajectory query of the transformer decoder (256), and the chosen plan (must equal the stored one)."""
import ast, json, pathlib
R = pathlib.Path(__file__).resolve().parent; U = {1: "kaggle-user-1", 2: "kaggle-user-2", 3: "kaggle-user-3", 4: "kaggle-user-4"}
def build(q, limit=None):
    s = (R/"p13a_dd_quarter.py").read_text(); s = s[:s.index("# ---------------- stage 2")]
    def r(a, b, n=1):
        nonlocal s
        assert s.count(a) == n, (s.count(a), a); s = s.replace(a, b)
    r("Q = 0\n", f"Q = {q}\n"); r("p13a_log.txt", "p36_log.txt", 2); r("p13a_results.json", "p36_results.json", 2)
    i = s.index('               f"uv venv {V2}'); j = s.index('run("S2_data"'); s = s[:i].rstrip().removesuffix('&& "') + '", BASE)\n' + s[j:]
    i = s.index("tars = glob.glob("); j = s.index("import re\n"); s = s[:i] + s[j:]
    r('S = {k: [] for k in ["token", "traj", "all_traj", "all_scores", "ego_vel", "ego_acc", "cmd", "agent_states", "agent_labels", "t_feat", "t_fwd"]}\n',
      'S = {k: [] for k in ["token", "traj", "q_mode", "q_ego", "t_fwd"]}; H = {}\n'
      'net = agent._transfuser_model; n = 0\n'
      'for name, mod in net.named_modules():\n'
      '    if type(mod).__name__ == "DiffMotionPlanningRefinementModule": mod.register_forward_pre_hook(lambda m, a, k: H.__setitem__("mode", (a[0] if a else k["traj_feature"]).detach().clone()), with_kwargs=True); n += 1\n'
      'net._trajectory_head.register_forward_pre_hook(lambda m, a, k: H.__setitem__("ego", (a[0] if a else k["ego_query"]).detach().clone()), with_kwargs=True); assert n >= 1, "no refinement module"\n')
    i = s.index('    S["token"].append(tok)'); j = s.index("np.savez_compressed(OUT"); s = s[:i] + '''    b = int(o["all_scores"][0].argmax()); S["token"].append(tok); S["traj"].append(o["trajectory"][0].numpy()); S["q_mode"].append(H["mode"][0].reshape(20, -1)[b].numpy().astype(np.float32)); S["q_ego"].append(H["ego"][0].reshape(-1).numpy().astype(np.float32)); S["t_fwd"].append(t2 - t1)
''' + s[j:]
    i = s.index('print("RESULT_JSON " + json.dumps({"n": len(S["token"]), "feat"'); j = s.index("'''\nopen(f\"{ROOT}/dump_dd.py\""); s = s[:i] + 'print("RESULT_JSON " + json.dumps({"n": len(S["token"]), "dim": [int(np.shape(S[k][0])[0]) for k in ("q_mode", "q_ego")] if S["token"] else None}))\n' + s[j:]
    s += 'R["done"] = True; save(); LOG.close()\n'; ast.parse(s); D = s[s.index("DUMP = r'''") + 11:]; ast.parse(D[:D.index("'''")]); return s
if __name__ == "__main__":
    for q, u in U.items():
        t = f"eswa-p36-latent-q{q}"; d = R.parent/f"accounts/k{q}/p36_latent"; d.mkdir(exist_ok=True); (d/"p36_latent.py").write_text(build(q))
        json.dump({"id": f"{u}/{t}", "title": t, "code_file": "p36_latent.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}, open(d/"kernel-metadata.json", "w"), indent=1); print(d)
