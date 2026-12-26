"""Two CPU tasks per clean quarter: (1) corrected check without the traffic light rule for the scenes in which a recorded red light changed the check score (all other scenes are identical by construction);
(2) comparison of the fast check with the exact check on evenly spaced scenes, one process and one thread."""
import ast, json, build_p26 as G
R = G.R; TOK = json.load(open(R.parent.parent/"results/p26/tl_tokens.json"))
def build(q, n=60):
    s = G.build(q)
    def r(a, b, c=1):
        nonlocal s
        assert s.count(a) == c, (s.count(a), a); s = s.replace(a, b)
    r("BENCH='60'", f"COMPARE='{n}'"); r("bench_q{Q}.csv", "compare_q{Q}.csv"); r("bench_profile.txt", "compare_log.txt"); r("p26_log.txt", "p28_log.txt"); r("p26_results.json", "p28_results.json", 2)
    r("rt_q{Q}", "rtfix_q{Q}", 2); k = s.index('ok, out = run("S4_score"'); s = s[:k] + f'json.dump({json.dumps(TOK[str(q)])}, open("/tmp/only.json", "w"))\n' + s[k:].replace("dict(ENV2,", 'dict(ENV2, ONLY_TOKENS="/tmp/only.json",', 1)
    ast.parse(s); return s
if __name__ == "__main__":
    for q in (1, 2, 3, 4):
        d = G.write(q, "p28_rtfix"); (d/"p28_rtfix.py").write_text(build(q)); print(d)
