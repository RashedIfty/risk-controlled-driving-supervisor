"""build_p44.py [pilot]: run-time check with wrong objects, wrong pose on the map and wrong vehicle motion (3.18). CPU, all navtest scenes of a quarter, no labels.
Every 20th scene is also checked without errors (mode rt_ref) and must equal the stored values. pilot: 24 scenes on K4, all with rt_ref."""
import ast, sys, json, build_p26 as G
def build(q, pilot=0):
    s = G.build(q)
    def r(a, b, c=1):
        nonlocal s
        assert s.count(a) == c, (s.count(a), a); s = s.replace(a, b)
    i, j = s.index('_, bout = run("S3b_bench"'), s.index('ok, out = run("S4_score"'); s = s[:i] + s[j:]
    r("def brake_along(poses, v0, a=4.0):", (G.R/"pert_scorer.py").read_text() + "def brake_along(poses, v0, a=4.0):"); r("pool.imap_unordered(score_token, jobs, chunksize=1)", "pool.imap_unordered(score_pert, jobs, chunksize=1)"); r(".Pool(3, maxtasksperchild=10)", ".Pool(4, maxtasksperchild=25)")
    r('G[k].__class__ = c\n', 'G[k].__class__ = c\n    G["fast"].__class__ = FastRT3\n')
    if pilot: r("    if os.environ.get('ONLY_TOKENS'):", f"    os.environ['PILOT'] = '1'; jobs = jobs[:: len(jobs) // {pilot}][:{pilot}]\n    if os.environ.get('ONLY_TOKENS'):")
    s = s.replace("rt_q{Q}", "pert_q{Q}").replace("p26_log.txt", "p44_log.txt").replace("p26_results.json", "p44_results.json"); ast.parse(s); k = s.index("SCORER = r'''") + 13; ast.parse(s[k:s.index("'''", k)]); return s
def write(q, slug, **kw): d = G.write(q, slug); (d/f"{slug}.py").write_text(build(q, **kw)); return d
if __name__ == "__main__": print([str(write(4, "p44_pilot", pilot=24))] if "pilot" in sys.argv else [str(write(q, "p44_pert")) for q in (1, 2, 3, 4)])
