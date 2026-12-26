"""P2-6: synthetic validity tests of the LTT supervisor with known true risk.

Each trial draws a calibration set, selects lambda, and computes the TRUE executed risk of the selected lambda on a
very large independent sample from the same (or a shifted) distribution. The violation frequency
P(true risk > alpha) must be <= delta for a valid procedure.
Scenarios:
  S1 independent fallback failures
  S2 fallback failures correlated with the risk score (non-monotone executed loss)
  S3 covariate shift handled by the weighted variant with known density ratios
  S4 a naive plug-in threshold (no test) as a negative control: expected to violate more often than delta
"""
import json, sys, zlib
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import ltt

ALPHA, DELTA = 0.01, 0.1


def draw(n, rng, shift=0.0, corr=False):
    x = rng.normal(shift, 1.0, n)
    risk = 1 / (1 + np.exp(-(x - 2.5)))                          # risk score monotone in x
    p_primary = 0.9 * risk + 0.01                               # true catastrophic prob of the chosen plan
    lp = rng.random(n) < p_primary
    p_fb = 0.004 + (0.03 * risk if corr else 0.0)               # fallback failure prob (optionally rises with risk)
    lf = rng.random(n) < p_fb
    e_p = np.where(lp, 0.0, 0.9); e_f = np.where(lf, 0.0, 0.65)
    return x, risk, lp.astype(float), lf.astype(float), e_p, e_f


def true_risk(sel, rng, shift, corr, N=400_000):
    if sel is None:                     # frozen plan (3.12): no valid lambda -> always use the fallback
        sel = {"t": -np.inf}
    _, r, lp, lf, _, _ = draw(N, rng, shift, corr)
    return float(np.where(r < sel["t"], lp, lf).mean())


def trial(rng, n_cal=4000, shift=0.0, corr=False, weighted=False, naive=False):
    x, r, lp, lf, ep, ef = draw(n_cal, rng, 0.0, corr)
    if naive:                                                    # plug-in: largest t whose empirical risk <= alpha
        grid = ltt.threshold_grid(r)
        ok = [t for t in grid if np.where(r < t, lp, lf).mean() <= ALPHA]
        sel = {"t": max(ok), "m": "F"} if ok else None
    else:
        w = np.exp(shift * x - shift ** 2 / 2) if weighted else None   # N(shift,1)/N(0,1) density ratio
        sel = ltt.calibrate(r, lp, {"F": lf}, ep, {"F": ef}, ALPHA, DELTA, weights=w)["selected"]
    return true_risk(sel, rng, shift, corr), sel is not None


def run(name, n_trials=300, **kw):
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    res = [trial(rng, **kw) for _ in range(n_trials)]
    tr = np.array([a for a, _ in res]); found = np.mean([b for _, b in res]); trs = tr[~np.isnan(tr)]
    return {"scenario": name, "violation_freq": float((trs > ALPHA).mean()) if trs.size else None, "mean_true_risk": float(trs.mean()) if trs.size else None,
            "frac_selected": float(found), "n_trials": n_trials}


if __name__ == "__main__":
    out = [run("S1_independent"), run("S2_correlated_fallback", corr=True),
           run("S3_shift_weighted", shift=0.5, weighted=True), run("S3b_shift_unweighted", shift=0.5),
           run("S4_naive_plugin", naive=True)]
    for o in out:
        print(json.dumps(o))
    core = [o for o in out if o["scenario"] in ("S1_independent", "S2_correlated_fallback", "S3_shift_weighted")]
    # validity: violation frequency <= delta + 3 Monte-Carlo standard errors; non-vacuous: lambda selected in >= 50% of trials
    se = (DELTA * (1 - DELTA) / 300) ** 0.5
    valid = all(o["violation_freq"] <= DELTA + 3 * se for o in core)
    nonvacuous = all(o["frac_selected"] >= 0.5 for o in core)
    neg_control = [o for o in out if o["scenario"] == "S4_naive_plugin"][0]["violation_freq"] > DELTA
    print(json.dumps({"validity": valid, "non_vacuous": nonvacuous, "negative_control_violates": neg_control}))
    print("VALIDITY_TESTS_PASS" if (valid and nonvacuous and neg_control) else "VALIDITY_TESTS_FAIL")
