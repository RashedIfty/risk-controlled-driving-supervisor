"""build_p29.py: pass "map" to prepare the static map before the timed part (p35).
CPU: array version of the run-time check (FastRT2) against the exact check on evenly spaced scenes, one process and one thread. No labels, no other output."""
import ast, build_p26 as G
def build(q, n=100):
    s = G.build(q)
    def r(a, b, c=1):
        nonlocal s
        assert s.count(a) == c, (s.count(a), a); s = s.replace(a, b)
    r("BENCH='60'", f"COMPARE='{n}'"); r("bench_q{Q}.csv", "compare2_q{Q}.csv"); r("bench_profile.txt", "compare_log.txt"); r("p26_log.txt", "p29_log.txt"); r("p26_results.json", "p29_results.json", 2); r("compare_fast(jobs[::", "compare_fast2(jobs[::")
    i, j = s.index('ok, out = run("S4_score"'), s.index('R["done"] = True'); s = s[:i] + s[j:]; ast.parse(s); return s
if __name__ == "__main__":
    import sys
    m = "map" in sys.argv; slug = "p35_fastmap" if m else "p29_fast2"
    for q in (1, 2, 3, 4): d = G.write(q, slug); s = build(q); s = s.replace("os.environ['RT_ONLY'] = '1'\n", "os.environ['RT_ONLY'] = '1'; os.environ['PREPARE_MAP'] = '1'\n", 1) if m else s; assert not m or "PREPARE_MAP'] = '1'" in s; (d/f"{slug}.py").write_text(s); print(d)
