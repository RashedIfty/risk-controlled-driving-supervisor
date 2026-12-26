"""build_p39.py: speed test of the array version with a prepared map and garbage collection between decisions (compare_fast3).
CPU, one process and one thread, 250 scenes per account that are not among the 100 scenes of p29/p35. No labels, no other output."""
import ast, build_p26 as G, build_p29 as B
def build(q, n=250):
    s = B.build(q)
    def r(a, b, c=1):
        nonlocal s
        assert s.count(a) == c, (s.count(a), a); s = s.replace(a, b)
    r("COMPARE='100'", f"COMPARE='{n}'"); r("compare2_q{Q}.csv", "compare3_q{Q}.csv"); r("p29_log.txt", "p39_log.txt"); r("p29_results.json", "p39_results.json", 2)
    a = "compare_fast2(jobs[:: max(1, len(jobs) // int(os.environ['COMPARE']))][: int(os.environ['COMPARE'])]); return"
    r(a, "old = {x[0] for x in jobs[:: max(1, len(jobs) // 100)][:100]}; new = [x for x in jobs if x[0] not in old]; n_ = int(os.environ['COMPARE']); compare_fast3(new[:: max(1, len(new) // n_)][:n_]); return")
    ast.parse(s); return s
if __name__ == "__main__":
    for q in (1, 2, 3, 4): d = G.write(q, "p39_gc"); (d/"p39_gc.py").write_text(build(q)); print(d)
