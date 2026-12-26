"""Remaining pre-specified analyses of 3.5, 3.6 and 3.12 on clean data, applied to the revised supervisor (3.13).
 A alpha curve | B risk-score and calibration baselines | C log-level paired bootstrap (2,000) with Holm | D worst group, AURC, base-rate CIs
 E training variability (5 log-bootstrap replicates) | F reactive-traffic labels.   Usage: python run_extra.py <planner>
Output: results/p3/extra_<P>.json"""
import sys, json, glob, pickle
import numpy as np, pandas as pd
from scipy.stats import binom, beta
from sklearn.metrics import roc_auc_score, average_precision_score
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import run_rq13 as R13
ROOT = __file__.rsplit("/", 2)[0]; DELTA, NS, NB = 0.1, 200, 2000
ALPHAS = [0.01, 0.02, 0.03]; CURVE = [round(x, 4) for x in np.arange(0.005, 0.0601, 0.0025)]


def main(P):
    c = pickle.load(open(f"{ROOT}/results/cache/clean_{P}.pkl", "rb")); T, tr = c["T"], c["tr"]; ct = ~tr
    flag = T.f_rt_chosen_cat.values; Tc = T[ct]; lg = Tc.log_name.values.astype(str); logs = np.array(sorted(set(lg)))
    lp, sp = Tc.cat_chosen.values.astype(float), Tc.score_chosen.values.astype(float); n = len(Tc)
    M = np.zeros((n, NS), bool)                                                    # calibration masks: the same 200 splits as RQ2
    for s in range(NS): M[:, s] = np.isin(lg, np.random.default_rng(s).permutation(logs)[: len(logs) // 2])
    Mf = M.astype(np.float64); nc = Mf.sum(0); nt = n - nc

    def family(score, rep=0):
        T2 = T.assign(cat_F4_lowrisk=c["f4c"][rep], score_F4_lowrisk=c["f4s"][rep])
        gt = np.concatenate([[-np.inf], np.quantile(score[tr], np.linspace(0, 1, 101)[1:-1]), [np.inf]])
        lam, L, S, I = R13.lam_matrices(T2, score, flag, gt, R13.FB); order = np.argsort(L[:, tr].mean(1), kind="stable")
        L, S, I = L[:, ct].astype(np.float64), S[:, ct].astype(np.float64), I[:, ct].astype(np.float64)
        return dict(lam=lam, L=L, S=S, I=I, order=order, KL=L @ Mf, KS=S @ Mf, KI=I @ Mf)

    def ltt(F, a):
        o = F["order"]; ok = binom.cdf(F["KL"][o], nc[None, :], a) <= DELTA
        m = np.where(ok.all(0), len(o), ok.argmin(0)); j = np.zeros(NS, int)
        for s in range(NS):
            if m[s] == 0: j[s] = o[0]; continue
            v = o[: m[s]]; sc = np.round(F["KS"][v, s] / nc[s], 9); j[s] = v[np.lexsort((F["KI"][v, s], -sc))[0]]
        return j, m > 0

    def summary(Lx, Ix, Sx, a, ok=None):                                           # scene x split arrays of executed loss / intervention / score
        w = ~M; r_ = (Lx * w).sum(0) / nt
        return {"risk": float(r_.mean()), "viol": float((r_ > a).mean()), "interv": float(((Ix * w).sum(0) / nt).mean()),
                "score": float(((Sx * w).sum(0) / nt).mean()), "valid": None if ok is None else float(np.mean(ok))}

    def grab(F, j): return F["L"][j].T, F["I"][j].T, F["S"][j].T
    res = {"n": n, "n_logs": len(logs)}; r0 = c["r"][0]
    k = int(lp.sum()); res["base"] = {"rate": k / n, "events": k, "cp95": [float(beta.ppf(.025, k, n - k + 1)), float(beta.ppf(.975, k + 1, n - k))]}
    Fam = {"ours": family(r0), "own_score": family(c["own"]), "dispersion": family(c["disp"]), "ensemble": family(c["r"][1:].mean(0))}
    # A: curve
    res["curve"] = {}
    for a in CURVE:
        j, ok = ltt(Fam["ours"], a); res["curve"][a] = summary(*grab(Fam["ours"], j), a, ok)
    # B/C: baselines
    fb = {m: (Tc[f"cat_{m}"].values.astype(float), Tc[f"score_{m}"].values.astype(float)) for m in ("F1_pdm", "F6_rtclose", "F7_rtsafe")}
    rc = r0[ct]; u = np.unique(lg); li = np.searchsorted(u, lg); nl = np.bincount(li)
    B = np.random.default_rng(99).multinomial(len(u), np.ones(len(u)) / len(u), size=NB).astype(float)
    res["alpha"] = {}
    for a in ALPHAS:
        E, out = {}, {}
        for name, F in Fam.items():
            j, ok = ltt(F, a); E[name] = grab(F, j); out[name] = summary(*E[name], a, ok)
            if name == "ours": out[name]["rules"] = pd.Series([f"g{F['lam'][q][0]}|{F['lam'][q][1]}" for q in j]).value_counts().head(4).to_dict()
        for m, (lf, sf) in fb.items():
            iv = np.repeat((flag[ct] == 1)[:, None], NS, 1); E[f"rt_rule_{m[:2]}"] = (np.where(iv, lf[:, None], lp[:, None]), iv.astype(float), np.where(iv, sf[:, None], sp[:, None]))
        o_ = np.argsort(rc, kind="stable")
        for m in ("F1_pdm", "F6_rtclose"):                                          # calibration rules that ignore fallback failures (abstention view)
            lf, sf = fb[m]; tcrc, tsc, tab = np.zeros(NS), np.zeros(NS), np.zeros(NS)
            for s in range(NS):
                q = o_[M[o_, s]]; cum = np.concatenate([[0], np.cumsum(lp[q])]); nn = len(q); th = np.append(rc[q], np.inf)
                g = np.where((cum + 1) / (nn + 1) <= a)[0]; tcrc[s] = th[g[-1]] if len(g) else -np.inf      # conformal risk control (expected loss)
                g = np.where(binom.cdf(cum, nn, a) <= DELTA)[0]; tab[s] = th[g[-1]] if len(g) else -np.inf  # high-probability abstention bound
                pf = np.sort(rc[q][lp[q] == 1]); kk = int(np.floor(a * (len(pf) + 1))); tsc[s] = pf[kk - 1] if kk >= 1 else -np.inf  # split conformal on failures
            for nm, t in (("crc", tcrc), ("abstain_ltt", tab), ("split_conformal", tsc)):
                iv = rc[:, None] >= t[None, :]; E[f"{nm}_{m[:2]}"] = (np.where(iv, lf[:, None], lp[:, None]), iv.astype(float), np.where(iv, sf[:, None], sp[:, None]))
        E["none"] = (np.repeat(lp[:, None], NS, 1), np.zeros((n, NS)), np.repeat(sp[:, None], NS, 1))
        for name in E:
            if name not in out: out[name] = summary(*E[name], a)
        w = (~M).astype(float); cnt = np.maximum(w.sum(1), 1); mean_s = {nm: [(x * w).sum(1) / cnt for x in e] for nm, e in E.items()}
        pv = {}
        for nm in E:                                                                # paired log bootstrap of ours - baseline, given the calibrated rules
            if nm == "ours": continue
            out[nm]["diff_ours_minus"] = {}
            for q, lab in enumerate(("risk", "interv", "score")):
                dl = np.bincount(li, mean_s["ours"][q] - mean_s[nm][q]); est = dl.sum() / n; bs = (B @ dl) / (B @ nl)
                p = min(1.0, 2 * min((1 + (bs <= 0).sum()) / (NB + 1), (1 + (bs >= 0).sum()) / (NB + 1)))
                out[nm]["diff_ours_minus"][lab] = {"est": float(est), "ci95": [float(x) for x in np.quantile(bs, [.025, .975])], "p": float(p)}; pv[(lab, nm)] = p
        for lab in ("risk", "interv", "score"):                                     # Holm over the baselines
            it = sorted([(p, nm) for (l_, nm), p in pv.items() if l_ == lab]); run = 0
            for q, (p, nm) in enumerate(it): run = max(run, min(1.0, p * (len(it) - q))); out[nm]["diff_ours_minus"][lab]["p_holm"] = float(run)
        # D: groups (command x speed band), pooled over test appearances
        g = np.array([f"c{x}_b{y}" for x, y in zip(c["cmd"][ct], np.digitize(Tc.f_v0.values, [5.0, 12.0]))])
        out["groups"] = {h: {"n": int((g == h).sum()), "none": float(lp[g == h].mean()), "ours": float(mean_s["ours"][0][g == h].mean()),
                             "interv": float(mean_s["ours"][1][g == h].mean())} for h in sorted(set(g))}
        # E: training variability
        out["replicates"] = []
        for b in range(1, c["r"].shape[0]):
            F = family(c["r"][b], b); j, ok = ltt(F, a); out["replicates"].append(summary(*grab(F, j), a, ok))
        res["alpha"][a] = out
    # D: ranking quality
    def aurc(s): q = np.argsort(s, kind="stable"); return float(np.mean(np.cumsum(lp[q]) / np.arange(1, n + 1)))
    yb = lp.astype(int); res["ranking"] = {nm: {"auroc": float(roc_auc_score(yb, s)), "aupr": float(average_precision_score(yb, s)), "aurc": aurc(s)}
        for nm, s in (("ours", rc), ("own", c["own"][ct]), ("dispersion", c["disp"][ct]), ("ensemble", c["r"][1:].mean(0)[ct]), ("rt_flag", flag[ct]))}
    res["ranking"]["replicates_auroc"] = [float(roc_auc_score(yb, c["r"][b][ct])) for b in range(1, c["r"].shape[0])]
    dl0, dl1 = [np.array([(roc_auc_score(yb[ii], s[ii]) if 0 < yb[ii].sum() < len(ii) else np.nan) for ii in
                (np.concatenate([np.where(li == h)[0] for h in np.random.default_rng(q).integers(0, len(u), len(u))]) for q in range(300))]) for s in (rc, c["own"][ct])]
    res["ranking"]["auroc_ci95_ours"] = [float(x) for x in np.nanquantile(dl0, [.025, .975])]; res["ranking"]["auroc_ci95_own"] = [float(x) for x in np.nanquantile(dl1, [.025, .975])]
    bs = (B @ np.bincount(li, lp)) / (B @ nl); res["base"]["log_boot95"] = [float(x) for x in np.quantile(bs, [.025, .975])]
    # F: reactive labels, every 10th scene, chosen plan
    pr = pd.concat([x[(x["plan"] == f"{P}_chosen") & (x["mode"].isin(["pair_rx"]))] for x in
                    (pd.read_csv(f, usecols=["token", "plan", "mode", "no_at_fault_collisions", "drivable_area_compliance"]) for f in sorted(glob.glob(f"{ROOT}/results/p14b/q*/gtrs_scores_q*_parts/part_*.csv.gz")))])
    rx = ((pr.no_at_fault_collisions == 0) | (pr.drivable_area_compliance == 0)).astype(int).groupby(pr.token.values).max()
    q = np.isin(Tc.index.astype(str), rx.index); rl = rx.reindex(Tc.index[q].astype(str)).values
    res["reactive"] = {"n": int(q.sum()), "rate_rx": float(rl.mean()), "rate_nr": float(lp[q].mean()), "agree": float((rl == lp[q]).mean()),
                       "auroc_rx": float(roc_auc_score(rl, rc[q])), "auroc_nr": float(roc_auc_score(yb[q], rc[q]))}
    json.dump(res, open(f"{ROOT}/results/p3/extra_{P}.json", "w"), indent=1)
    old = json.load(open(f"{ROOT}/results/p3/rq2_revised.json"))[P]
    for a in ALPHAS:
        x, y_ = res["alpha"][a]["ours"], old[str(a)]["ours"]
        print(P, a, "REPRO new/old risk %.5f/%.5f viol %.3f/%.3f interv %.4f/%.4f valid %.2f/%.2f" % (x["risk"], y_["risk_mean"], x["viol"], y_["violation_freq"], x["interv"], y_["interv_mean"], x["valid"], y_["frac_valid"]))


if __name__ == "__main__": main(sys.argv[1])
