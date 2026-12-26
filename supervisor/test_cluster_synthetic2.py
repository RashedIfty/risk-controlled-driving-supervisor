"""Extended synthetic check of the correlation-aware test (post-hoc): alpha = 2 % and 3 %, 10 to 75 calibration drives, and failures of the rules whose drive effect is independent of the drive effect of the chosen plans
and up to twice as strong. Error = a rule with a true risk above alpha is accepted (must be <= 0.1). 4,000 trials per cell. 'deff': design effect of the chosen plans; 'deff_max': larger value of the chosen plans and the tested rule."""
import json, numpy as np
from scipy.stats import binom
DELTA, NT = 0.1, 4000; rel = np.array([.3, .4, .5, .6, .7, .8, .9, 1.005, 1.1, 1.25]); out = {}
for A in (0.02, 0.03):
    for G in (10, 20, 47, 75):
        for phi in (0.5, 1.0, 2.0):
            for ratio in (1.0, 2.0):
                for same in ((True, False) if ratio == 1 else (False,)):
                    for br in (1.325, 2.65):
                        rng = np.random.default_rng(2026); e = dict(binomial=0, deff=0, deff_max=0); acc = dict(e); dc, dr = [], []; risks = rel * A; inc = np.diff(np.concatenate([[0], risks])); base = br * A
                        for _ in range(NT):
                            m = np.maximum(rng.gamma(2.0, 44.0, G).astype(int), 5); n = m.sum(); f = rng.gamma(1 / phi, phi, G); h = f if same else rng.gamma(1 / (phi * ratio), phi * ratio, G)
                            K = np.cumsum(rng.binomial(m[None], np.clip(inc[:, None] * h[None], 0, 1)), 0); C = K[-1] + rng.binomial(m, np.clip((base - risks[-1]) * f, 0, 1)) if same else rng.binomial(m, np.clip(base * f, 0, 1))
                            def de(x): rh = x.sum(-1, keepdims=True) / n; return np.maximum(1, ((x - rh * m) ** 2).sum(-1) * G / (G - 1) / n / np.maximum(rh * (1 - rh), 1e-12)[..., 0])
                            D0, D1 = float(de(C[None])[0]), de(K); ks = K.sum(1); dc.append(D0); dr.append(D1[7])
                            for nm, D in (("binomial", np.ones(10)), ("deff", np.full(10, D0)), ("deff_max", np.maximum(D0, D1))):
                                ok = binom.cdf(np.ceil(ks / D), np.floor(n / D), A) <= DELTA; k = 10 if ok.all() else int(ok.argmin()); e[nm] += k > 7; acc[nm] += k > 0
                        out[f"a{A}_G{G}_phi{phi}_ratio{ratio}_same{int(same)}_base{br}"] = r = {"alpha": A, "drives": G, "phi": phi, "ratio": ratio, "same": same, "base_ratio": br, "D_chosen": float(np.mean(dc)), "D_rule": float(np.mean(dr)), **{f"error_{k}": v / NT for k, v in e.items()}, **{f"accepted_{k}": v / NT for k, v in acc.items()}}
                        print({k: round(float(v), 3) for k, v in r.items()}, flush=True)
json.dump(out, open(__file__.rsplit("/", 2)[0] + "/results/p26/cluster_synthetic2.json", "w"), indent=1); print("SYN2_OK")
