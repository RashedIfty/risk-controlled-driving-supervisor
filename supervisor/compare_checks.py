"""First against corrected run-time check, and all current objects against detected objects. Usage: compare_checks.py <old p3> <new p3> <detected p3> <rq3 p3>"""
import json, sys
O, N, D, R = sys.argv[1:5]; P = ["dd", "dp", "gtrs_dense", "hydra_mdp", "gtrs_aug"]; j = lambda d, f: json.load(open(f"{d}/{f}.json")); S = (("old", O), ("new", N), ("detected", D))
f = lambda x: "%.2f/%.3f/%.1f/%.2f" % (100 * x[0], x[1], 100 * x[2], x[3])
print("RQ1 AUROC risk model (frozen design model); own score"); [print(" ", n, [round(j(d, "rq12_main")[p]["auroc_risk"], 3) for p in P], [round(j(d, "rq12_main")[p]["auroc_own"], 3) for p in P]) for n, d in S]
print("3.13 AUROC / 5 refits"); [print(" ", n, [{k: (round(v["auroc"], 3) if isinstance(v, dict) and "auroc" in v else v) for k, v in list(j(d, f"extra_{p}")["ranking"].items())[:1]} for p in P]) for n, d in S]
print("\nRQ2 risk%/violation/interventions%/valid")
for a in ("0.01", "0.02", "0.03"):
    for m in ("ours", "own_score", "plugin", "rt_rule_F7"):
        for n, d in S: print(" ", a, m, n, [f([j(d, "rq2_revised")[p][a][m][k] for k in ("risk_mean", "violation_freq", "interv_mean", "frac_valid")]) for p in P])
print("\n3.14 highest score"); [print(" ", a, n, [f([j(d, f"cluster_{p}")[a]["deff_binomial"][k] for k in ("risk", "viol_test", "interv", "valid")]) for p in P]) for a in ("0.02", "0.03", "0.05") for n, d in S]
print("\nfrontier min"); [print(" ", a, n, [f([j(d, "frontier")[p][a]["min"][k] for k in ("risk", "viol", "interv", "valid")]) for p in P], "F7 certified", [j(d, "frontier")[p][a]["rt_rule_certified"]["F7_rtsafe"] for p in P]) for a in ("0.02|deff", "0.03|deff") for n, d in S]
print("\nRQ4 loss"); [print(" ", n, {p: round(v["auroc_loss"], 4) for p, v in j(d, "rq4_transfer").items() if isinstance(v, dict) and "auroc_loss" in v}) for n, d in S]
print("\nRQ5 violation (interventions) at 2% | 3%")
x = {n: j(d, "rq5_ablation") for n, d in S}
for v in x["new"]["dd"]:
    for n, _ in S[:2]: print(" ", v, n, [" | ".join("%.3f (%.0f)" % (x[n][p][v][a]["viol"], 100 * x[n][p][v][a]["interv"]) for a in ("0.02", "0.03")) for p in P])
print("\nbaselines2 at 2%: violation (interv)"); 
for m in j(N, "baselines2_dd")["alpha"]["0.02"]:
    for n, d in S:
        try: print(" ", m, n, ["%.3f (%.1f)" % (y.get("viol", y.get("violation_freq", -1)), 100 * y.get("interv", y.get("interv_mean", -1))) for y in (j(d, f"baselines2_{p}")["alpha"]["0.02"][m] for p in P)])
        except Exception as e: print(m, n, repr(e))
print("\nRQ3 a=3% risk/viol, old then new")
Q = P[:4]
for v in ("cam_fog", "cam_blur", "cam_dark", "cam_drop_f0", "ego_speed_bias", "ego_speed_stuck"):
    for k in ("none", "corr_aware", "clean_corr_aware", "corr_aware_min", "weighted", "rt_rule_F7", "online_executed"):
        for n, d in (("old", O), ("new", R)): print(" ", v, k, n, ["%.1f/%.2f/%.0f" % (100 * y["risk"], y["viol"], 100 * y["interv"]) for y in (j(d, f"rq3_{p}")[f"{v}|privileged"]["0.03"][k] for p in Q)], [j(d, f"rq3_{p}")[f"{v}|privileged"]["n_logs"] for p in Q] if k == "none" else "")
    print("  ", v, "perceived corr_aware new", ["%.1f/%.2f" % (100 * y["risk"], y["viol"]) for y in (j(R, f"rq3_{p}")[f"{v}|perceived"]["0.03"]["corr_aware"] for p in Q)])
print("\nshiftcal same, a=3%: found / viol&found")
for v in ("cam_dark", "cam_drop_f0", "ego_speed_bias"):
    for n, d in (("old", O), ("new", R)): print(" ", v, n, ["%.2f/%.2f" % (y["found"], y["viol_and_found"]) for y in (j(d, f"rq3_shiftcal_{p}")[v]["0.03"]["same_score"] for p in Q)])
