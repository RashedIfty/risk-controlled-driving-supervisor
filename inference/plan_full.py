"""Allocates the remaining shift work (results/splits/shift_plan_full.json) to the four accounts and writes the GPU (p24) and CPU scoring (p25) kernels.
A chunk stays on one account, because private kernel outputs cannot be shared between accounts. Longest job first.
Usage: python plan_full.py <seconds per scene-variant for one T4 lane> [--write]"""
import json, pathlib, sys
import build_p24 as G, build_p25 as C
rate = float(sys.argv[1]); R = pathlib.Path(__file__).resolve().parent; plan = json.load(open(R.parent.parent/"results/splits/shift_plan_full.json"))
SETUP, PER_CHUNK, PER_VAR, CAP = 400, 200, 200, 5 * 3600            # pilot: set-up 294 s, chunk download 140 s, about 200 s start-up time per variant and lane; planned session length 5 h (limit 12 h)
def dur(cs): return SETUP + sum(PER_CHUNK + (plan[c]["ct_scenes"] * rate + PER_VAR) * len(plan[c]["need"]) / 2 for c in cs)
acc = {a: [] for a in (1, 2, 3, 4)}
for c in sorted((c for c in plan if plan[c]["need"]), key=lambda c: -plan[c]["ct_scenes"] * len(plan[c]["need"])): a = min(acc, key=lambda a: dur(acc[a])); acc[a].append(c)
tot = 0
for a, cs in acc.items():
    ses, cur = [], []
    for c in cs:
        if cur and dur(cur + [c]) > CAP: ses.append(cur); cur = []
        cur.append(c)
    ses.append(cur); h = [dur(s) / 3600 for s in ses]; tot += sum(h); print(f"K{a}: {len(cs)} chunks, sessions", [(s, round(x, 1)) for s, x in zip(ses, h)], "total %.1f h" % sum(h))
    if "--write" in sys.argv:
        for i, s in enumerate(ses):
            slug = f"p24_full_{'abc'[i]}"; print(G.write(a, slug, [[int(c), plan[c]["need"]] for c in s]))
            for c in s: C.write(a, int(c), plan[c]["need"], [f"eswa-p24-full-{'abc'[i]}"])
print("total session hours %.1f" % tot)
