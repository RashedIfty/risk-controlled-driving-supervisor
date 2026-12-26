"""Build every results table and data figure of the paper_output from results/*.json. No number is typed by hand."""
import json, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
def preview(fig, name, dpi):                                  # optional PNG copy for a visual check
    if os.environ.get("PREVIEW"): fig.savefig(os.path.join(os.environ["PREVIEW"], name + ".png"), dpi=dpi)
ROOT = pathlib.Path(__file__).resolve().parent.parent; OUT = ROOT/"paper_output"; (OUT/"tables").mkdir(exist_ok=True); (OUT/"figures").mkdir(exist_ok=True)
J = lambda f: json.load(open(ROOT/"results"/f))
P = ["dd", "dp", "gtrs_dense", "hydra_mdp", "gtrs_aug"]
N = dict(dd="DiffusionDrive", dp="GTRS-DP", gtrs_dense="GTRS-Dense", hydra_mdp="Hydra-MDP", gtrs_aug="GTRS-Aug")
E = {p: J(f"p3/extra_{p}.json") for p in P}; C = {p: J(f"p3/cluster_{p}.json") for p in P}
B2 = {p: J(f"p3/baselines2_{p}.json") for p in P}
F = J("p3/frontier.json"); R = J("p3/rq2_revised.json"); A = J("p3/rq5_ablation.json"); T = J("p3/rq4_transfer.json"); S = J("p26/cluster_synthetic.json")
V = {p: J(f"p3/review_{p}.json") for p in P}; AC = J("p3/rq5_ablation_cluster.json")
pc = lambda v, d=1: f"{100*v:.{d}f}"
def table(name, cols, head, rows, caption, note="", sep="3.5pt"):
    s = "\\begin{table}[htbp]\n\\centering\n\\caption{%s}\n\\label{tab:%s}\n\\footnotesize\\setlength{\\tabcolsep}{%s}\n\\begin{tabular}{%s}\n\\toprule\n%s\n\\midrule\n%s\n\\bottomrule\n\\end{tabular}\n%s\\end{table}\n" % (caption, name, sep, cols, head, "\n".join(rows), ("\n\\vspace{2pt}\n\n{\\footnotesize "+note+"}\n") if note else "")
    (OUT/"tables"/f"{name}.tex").write_text(s)

# RQ1
rows = []
for p in P:
    r = E[p]["ranking"]; b = E[p]["base"]; own = "--" if p == "dp" else f"{r['own']['auroc']:.3f}"
    rows.append(f"{N[p]} & {pc(b['rate'],2)} [{pc(b['log_boot95'][0],2)}, {pc(b['log_boot95'][1],2)}] & {own} & {r['dispersion']['auroc']:.3f} & {r['rt_flag']['auroc']:.3f} & {r['ours']['auroc']:.3f} [{r['auroc_ci95_ours'][0]:.3f}, {r['auroc_ci95_ours'][1]:.3f}] \\\\")
table("rq1", "lccccc", "Planning & Catastrophic & Confi- & Disper- & Run-time & Risk model \\\\\nmodel & plans (\\%) & dence & sion & check & \\\\", rows,
      "Rate of catastrophic chosen plans and AUROC of four risk scores.")

# RQ2: correlation-aware test, both selections
rows = []
for a in ("0.02", "0.03"):
    rows.append(f"\\multicolumn{{10}}{{l}}{{$\\alpha={pc(float(a),0)}\\,\\%$}} \\\\")
    for p in P:
        d = C[p][a]["deff_binomial"]; m = F[p][a+"|deff"]["min"]; s = F[p][a+"|deff"]["1.0"]
        assert abs(d["risk"]-s["risk"]) < 1e-9 and abs(d["interv"]-s["interv"]) < 1e-9, (p, a)
        rows.append(f"{N[p]} & {pc(E[p]['base']['rate'],2)} & {pc(V[p][a]['none']['viol'])} & {pc(d['valid'],1)} & {pc(d['risk'],2)} & {pc(d['viol_test'],1)} & {pc(d['interv'])} & {pc(m['risk'],2)} & {pc(m['viol'],1)} & {pc(m['interv'])} \\\\")
    if a == "0.02": rows.append("\\midrule")
table("rq2", "lccccccccc", " & \\multicolumn{2}{c}{No supervisor} & Rule & \\multicolumn{3}{c}{Highest score} & \\multicolumn{3}{c}{Fewest interventions} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\nPlanning model & Risk & Viol. & found & Risk & Viol. & Int. & Risk & Viol. & Int. \\\\", rows,
      "Results without a supervisor and with the supervisor.")

# effect of the fallback failures in the loss
rows = []
for a in ("0.02", "0.03"):
    rows.append(f"\\multicolumn{{6}}{{l}}{{$\\alpha={pc(float(a),0)}\\,\\%$}} \\\\")
    for h, hn in (("score", "Highest score"), ("min", "Fewest int.")):
        for n, nn in (("complete", "included"), ("ignore_fallback", "ignored")): rows.append(f"{hn}, {nn} & "+" & ".join(f"{pc(V[p][a][f'deff|{h}|{n}']['viol'])} ({pc(V[p][a][f'deff|{h}|{n}']['interv'])})" for p in P)+" \\\\")
    if a == "0.02": rows.append("\\midrule")
table("fallbackterm", "lccccc", "Selection, failures of & Diffusion- & GTRS- & GTRS- & Hydra- & GTRS- \\\\\nthe fallback plan & Drive & DP & Dense & MDP & Aug \\\\", rows,
      "Violation frequency if the calibration includes or ignores the failures of the fallback plan.", sep="3pt")

# comparison with the run-time check at 2%; Acc.: single test of the check without the other rules (run_single.py)
SG = {p: json.load(open(ROOT/f"results/p3/single_{p}.json")) for p in P}
rows = []
for p in P:
    q = V[p]["0.02"]; z = lambda x: f"{pc(x['risk'],2)} & {pc(x['interv'])} & {x['score']:.3f}"; rows.append(f"{N[p]} & {pc(SG[p]['clean']['0.02']['F7_rtsafe']['deff']['accepted'])} & {z(q['run_time_check'])} & {z(q['deff|score|complete'])} & {z(q['deff|min|complete'])} \\\\")
table("check", "lcccccccccc", " & \\multicolumn{4}{c}{Run-time check only} & \\multicolumn{3}{c}{Highest score} & \\multicolumn{3}{c}{Fewest interventions} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}\nPlanning model & Acc. & Risk & Int. & Score & Risk & Int. & Score & Risk & Int. & Score \\\\", rows,
      "Comparison of the supervisor with the run-time check at $\\alpha=2\\,\\%$.", sep="3pt")

# design effect of the selected rules and the stricter test (3.18)
RV = {p: J(f"p3/review_{p}.json") for p in P}; rows = []
for a in ("0.02", "0.03"):
    if a == "0.03": rows.append("\\midrule")
    rows.append(f"\\multicolumn{{8}}{{l}}{{$\\alpha={100*float(a):.0f}\\,\\%$}} \\\\")
    for p in P:
        g = lambda h, t="deff": RV[p][a][f"{t}|{h}|complete"]; rows.append(f"{N[p]} & {RV[p]['D_chosen'][1]:.2f} & " + " & ".join(f"{g(h)['D_rule_quartiles'][1]:.2f} ({g(h)['D_rule_quartiles'][2]:.2f}) & {pc(g(h)['viol'])} & {pc(g(h, 'deff_max')['viol'])}" for h in ("score", "min")) + " \\\\")
table("strict", "lccccccc", " & $D$ of the & \\multicolumn{3}{c}{Highest score} & \\multicolumn{3}{c}{Fewest interventions} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\nPlanning model & chosen plans & $D$ of the rule & Main & Stricter & $D$ of the rule & Main & Stricter \\\\", rows,
      "Design effects and violation frequency with the main test and the stricter test.", sep="3pt")

# collisions and departures separately, and separate bounds (3.18)
TY = {p: J(f"p3/types_{p}.json") for p in P}; rows = []
for n, l in (("collision", "At-fault collision"), ("departure", "Departure from the drivable area")):
    if rows: rows.append("\\midrule")
    rows.append(f"\\multicolumn{{7}}{{l}}{{{l}}} \\\\")
    for p in P: rows.append(f"{N[p]} & " + " & ".join(pc(TY[p]["by_type"][k][n], 2) for k in ("none", "check", "0.02|score", "0.02|min", "0.03|score", "0.03|min")) + " \\\\")
table("types", "lcccccc", " & No & Check & \\multicolumn{2}{c}{Supervisor, $\\alpha=2\\,\\%$} & \\multicolumn{2}{c}{Supervisor, $\\alpha=3\\,\\%$} \\\\\n\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\nPlanning model & supervisor & only & Highest score & Fewest int. & Highest score & Fewest int. \\\\", rows,
      "Rate of executed plans with a collision and with a departure from the drivable area.", sep="3pt")
rows = []
for q in ("0.02|0.01", "0.015|0.005"):
    a, b = q.split("|")
    if rows: rows.append("\\midrule")
    rows.append(f"\\multicolumn{{9}}{{l}}{{At most {100*float(a):g}\\,\\% collisions and {100*float(b):g}\\,\\% departures}} \\\\")
    for p in P:
        z = TY[p]["joint"][q]; rows.append(f"{N[p]} & {pc(z['none']['viol_collision'])} & {pc(z['none']['viol_departure'])} & " + " & ".join(f"{pc(z[k]['accepted'])} & {pc(z[k]['viol_any'])} & {pc(z[k]['interv'])}" for k in ("check", "min")) + " \\\\")
table("joint", "lcccccccc", " & \\multicolumn{2}{c}{Viol., no supervisor} & \\multicolumn{3}{c}{Check only} & \\multicolumn{3}{c}{Fewest interventions} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\nPlanning model & Collision & Departure & Acc. & Viol. & Int. & Acc. & Viol. & Int. \\\\", rows,
      "Calibration with separate bounds for collisions and departures.", sep="3pt")

# errors in the inputs of the check (3.18); check with F_6 as the only rule
KD = (("none", "No errors"), ("obj", "Objects"), ("map", "Pose on the map"), ("dyn", "Vehicle motion"), ("all", "All three errors")); PD = lambda m, f: J(("p3/" if m == "none" else f"pert/{m}/p3/") + f + ".json"); rows = []
for l, g in (("Risk (\\%)", lambda m, p: pc(PD(m, f"types_{p}")["by_type"]["check"]["risk"], 2)), ("Intervention rate (\\%)", lambda m, p: pc(PD(m, f"types_{p}")["by_type"]["check"]["interv"])),
             ("Test accepts the check at $\\alpha=2\\,\\%$ (\\% of repetitions)", lambda m, p: pc(PD(m, f"single_{p}")["clean"]["0.02"]["F7_rtsafe"]["deff"]["accepted"])), ("Test accepts the check at $\\alpha=3\\,\\%$ (\\% of repetitions)", lambda m, p: pc(PD(m, f"single_{p}")["clean"]["0.03"]["F7_rtsafe"]["deff"]["accepted"]))):
    if rows: rows.append("\\midrule")
    rows.append(f"\\multicolumn{{6}}{{l}}{{{l}}} \\\\")
    if l.startswith("Risk"): rows.append("No supervisor & " + " & ".join(pc(TY[p]["by_type"]["none"]["risk"], 2) for p in P) + " \\\\")
    rows += [f"{n} & " + " & ".join(g(m, p) for p in P) + " \\\\" for m, n in KD]
table("errors", "lccccc", "Errors in the check & DiffusionDrive & GTRS-DP & GTRS-Dense & Hydra-MDP & GTRS-Aug \\\\", rows, "Results of the run-time check with errors in its inputs.")

# check with detected objects only, 3%
DF = J("detected/p3/frontier.json"); DC = {p: J(f"detected/p3/cluster_{p}.json") for p in P}
rows = []
for p in P:
    m = DF[p]["0.03|deff"]["min"]; h = DF[p]["0.03|deff"]["1.0"]; fa = F[p]["0.03|deff"]["min"]
    rows.append(f"{N[p]} & {pc(DC[p]['0.03']['deff_binomial']['valid'])} & {pc(h['risk'],2)} & {pc(h['viol'])} & {pc(h['interv'])} & {pc(m['risk'],2)} & {pc(m['viol'])} & {pc(m['interv'])} & {pc(fa['risk'],2)} & {pc(fa['interv'])} \\\\")
table("detected", "lccccccccc", " & Rule & \\multicolumn{3}{c}{Highest score,} & \\multicolumn{3}{c}{Fewest interventions,} & \\multicolumn{2}{c}{Fewest int.,} \\\\\n & found & \\multicolumn{3}{c}{detected objects} & \\multicolumn{3}{c}{detected objects} & \\multicolumn{2}{c}{all objects} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-10}\nPlanning model & & Risk & Viol. & Int. & Risk & Viol. & Int. & Risk & Int. \\\\", rows,
      "Results at $\\alpha=3\\,\\%$ if the run-time check receives only the detected objects.", sep="3pt")

# calibration methods at 2%
def cell(v, i): return f"{pc(v,1)} ({pc(i,1)})"
X = lambda m: [cell(E[p]["alpha"]["0.02"][m]["viol"], E[p]["alpha"]["0.02"][m]["interv"]) for p in P]
rows = []
def add(label, cells): rows.append(label+" & "+" & ".join(cells)+" \\\\")
add("Without supervisor", X("none"))
add("Observed risk, no test", [cell(R[p]["0.02"]["plugin"]["violation_freq"], R[p]["0.02"]["plugin"]["interv_mean"]) for p in P])
add("Conformal risk control", X("crc_F1")); add("Bound on accepted plans", X("abstain_ltt_F1")); add("Run-time check only", X("rt_rule_F7"))
rows.append("\\midrule")
add("Confidence as risk score", X("own_score")); add("Dispersion as risk score", X("dispersion")); add("Ensemble as risk score", X("ensemble"))
Y = lambda m: [cell(B2[p]["alpha"]["0.02"][m]["viol"], B2[p]["alpha"]["0.02"][m]["interv"]) for p in P]
add("Monitor as risk score", Y("monitor_ltt"))
rows.append("\\midrule")
add("Monitor with braking", Y("monitor_brake")); add("Online, accepted plans", Y("online_selective")); add("Online, executed plans", Y("online_executed"))
rows.append("\\midrule")
add("Supervisor, binomial", X("ours")); add("Supervisor, corr.-aware", [cell(C[p]["0.02"]["deff_binomial"]["viol_test"], C[p]["0.02"]["deff_binomial"]["interv"]) for p in P])
table("calib", "lccccc", "Method & Diffusion- & GTRS- & GTRS- & Hydra- & GTRS- \\\\\n & Drive & DP & Dense & MDP & Aug \\\\", rows,
      "Violation frequency of the supervisor and the baselines at $\\alpha=2\\,\\%$.", sep="2.2pt")

# ablation at 2%
lab = [("full", "Complete supervisor"), ("no_rt_features", "No check in $r(x)$"), ("no_own_features", "No confidence in $r(x)$"), ("gate_g0_only", "Only $g=0$"), ("gate_g1_only", "Only $g=1$"),
       ("only_F1_pdm", "Only $F_1$"), ("only_F2_brake_chosen", "Only $F_2$"), ("only_F3_brake_pdm", "Only $F_3$"), ("only_F4_lowrisk", "Only $F_4$"), ("only_F6_rtclose", "Only $F_5$"), ("only_F7_rtsafe", "Only $F_6$")]
rows = []
for k, l in lab:
    rows.append(l+" & "+" & ".join(" / ".join(pc(AC[p][k]["0.02"]["score"][z], 1 if z != "valid" else 0) for z in ("valid", "viol", "interv")) for p in P)+" \\\\")
    if k in ("full", "gate_g1_only"): rows.append("\\midrule")
table("ablation", "lccccc", "Variant & Diffusion- & GTRS- & GTRS- & Hydra- & GTRS- \\\\\n & Drive & DP & Dense & MDP & Aug \\\\", rows,
      "Ablation of the supervisor at $\\alpha=2\\,\\%$.", sep="2pt")

# transfer
rows = [f"{N[p]} & {T[p]['auroc_inplanner']:.3f} & {T[p]['auroc_transfer']:.3f} & {T[p]['aupr_inplanner']:.3f} & {T[p]['aupr_transfer']:.3f} \\\\" for p in P if p in T]
table("transfer", "lcccc", " & \\multicolumn{2}{c}{AUROC} & \\multicolumn{2}{c}{AUPR} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nEvaluated model & Same & Other & Same & Other \\\\", rows,
      "Transfer of the risk model to an unseen planning model.")

# figures
INK, MUT, GRID, BLUE, ORANGE, AQUA = "#191919", "#666666", "#e3e3e3", "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 8, "axes.edgecolor": "#bdbdbd", "axes.linewidth": .6, "xtick.color": MUT, "ytick.color": MUT, "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42})
def clean(ax):
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True); ax.tick_params(length=0)
B = ["0.05", "0.075", "0.1", "0.15", "0.2", "0.3", "1.0"]
fig, axs = plt.subplots(1, 5, figsize=(7.2, 2.4), sharey=True, sharex=True)
for ax, p in zip(axs, P):
    f = F[p]["0.03|deff"]; pts = sorted([(100*f[b]["interv"], f[b]["score"]) for b in B+["min"] if f[b]["valid"] >= .9])
    ax.plot(*zip(*pts), color=BLUE, lw=1.6, marker="o", ms=4.5, mec="white", mew=.8, label="Supervisor", zorder=3)
    r = E[p]["alpha"]["0.03"]["rt_rule_F7"]; ax.plot(100*r["interv"], r["score"], "D", color=ORANGE, ms=6, mec="white", mew=.8, label="Run-time check only", zorder=4)
    n = E[p]["alpha"]["0.03"]["none"]; ax.plot(0, n["score"], "s", color=MUT, ms=5.5, mec="white", mew=.8, label="Without supervisor", zorder=4, clip_on=False)
    ax.set_title(N[p], fontsize=8.5, color=INK); clean(ax); ax.set_xlim(-2, 48); ax.set_xticks([0, 20, 40]); ax.set_ylim(.74, .87)
axs[0].set_ylabel("Mean driving score"); fig.supxlabel("Intervention rate (%)", fontsize=8, y=.17)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, .1, 1, 1), w_pad=.6); fig.savefig(OUT/"figures"/"frontier.pdf"); preview(fig, "frontier", 170)

# risk and violation frequency over alpha
AL = ["0.01", "0.015", "0.02", "0.025", "0.03", "0.04", "0.05"]; xa = [100*float(a) for a in AL]
fig, axs = plt.subplots(2, 5, figsize=(7.2, 3.5), sharex=True, sharey="row")
for j, p in enumerate(P):
    for m, c, mk, l in (("binomial", ORANGE, "D", "Binomial test"), ("deff_binomial", BLUE, "o", "Correlation-aware test")):
        for ax, key in ((axs[0, j], "risk"), (axs[1, j], "viol_test")):
            y = [100*C[p][a][m][key] for a in AL]; ax.plot(xa, y, color=c, lw=1.4, label=l, zorder=3)
            for x_, y_, a in zip(xa, y, AL): ok = C[p][a][m]["valid"] >= .9; ax.plot(x_, y_, mk, ms=4.2, color=c if ok else "white", mec="white" if ok else c, mew=.7 if ok else 1.1, zorder=4)
    axs[0, j].plot([0.6, 5.4], [0.6, 5.4], color=MUT, lw=1, ls=(0, (6, 4)), zorder=1); axs[0, j].axhline(100*E[p]["base"]["rate"], color=MUT, lw=1, ls=":", zorder=1); axs[1, j].axhline(10, color=MUT, lw=1, ls=(0, (6, 4)), zorder=1)
    axs[0, j].set_title(N[p], fontsize=8.5); axs[1, j].set_xticks([1, 2, 3, 4, 5]); axs[0, j].set_ylim(0, 5.6); axs[1, j].set_ylim(-2, 104); axs[1, j].set_xlim(.6, 5.4)
    for ax in axs[:, j]: clean(ax)
axs[0, 0].set_ylabel("Risk (%)"); axs[1, 0].set_ylabel("Violation\nfrequency (%)"); fig.supxlabel("Acceptable risk $\\alpha$ (%)", fontsize=8, y=.1); fig.align_ylabels(axs[:, 0])
h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, .09, 1, 1), w_pad=.6, h_pad=.6); fig.savefig(OUT/"figures"/"alpha.pdf"); preview(fig, "alpha", 170)

fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True)
for ax, b in zip(axs, ("0.0265", "0.053", "0.107")):
    ks = [k for k in S if k.endswith("base"+b)]
    for m, c, mk, l in (("binomial", ORANGE, "D", "Binomial test"), ("cluster_t", AQUA, "s", "Drive-level t test"), ("deff_binomial", BLUE, "o", "Correlation-aware test")):
        ax.plot([S[k]["design_effect"] for k in ks], [100*S[k][m]["fwer"] for k in ks], color=c, lw=1.6, marker=mk, ms=5, mec="white", mew=.8, label=l)
    ax.axhline(10, color=MUT, lw=1.1, ls=(0, (6, 4)), zorder=1); clean(ax); ax.set_ylim(0, 36); ax.set_xlim(.7, 6.2); ax.set_title(f"Rate without supervisor {100*float(b):.3g} %", fontsize=8.5); ax.set_xlabel("Design effect of the tested rule")
axs[0].text(6.15, 10.6, "$\\delta$ = 10 %", ha="right", va="bottom", fontsize=7.5, color=MUT); axs[0].set_ylabel("Rate of accepting a\nrule above $\\alpha$ (%)")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, .1, 1, 1)); fig.savefig(OUT/"figures"/"synthetic.pdf"); preview(fig, "synthetic", 170)

# failure types and joint failures (labels only)
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
FT = J("p3/failure_types.json"); n = FT["n_scenes"]; O = P + ["pdm_closed", "brake_pdm_path"]; NM = {**N, "pdm_closed": "PDM-Closed ($F_1$)", "brake_pdm_path": "Braking ($F_3$)"}
fig, (a0, a1) = plt.subplots(1, 2, figsize=(6.6, 2.75), gridspec_kw=dict(width_ratios=[1, 1.42]))
yy = np.arange(len(O))[::-1] + np.r_[np.full(5, .25), 0, 0]; left = np.zeros(len(O))
for k, c, l in (("area_only", BLUE, "Leaves the drivable area"), ("collision_only", ORANGE, "At-fault collision"), ("both", INK, "Both")):
    v = np.array([100*FT["types"][o][k]/n for o in O]); a0.barh(yy, v, left=left, color=c, height=.62, label=l, edgecolor="white", linewidth=.7); left += v
for y_, v in zip(yy, left): a0.text(v+.15, y_, f"{v:.2f}", va="center", fontsize=7.5)
a0.set_yticks(yy, [NM[o] for o in O]); a0.tick_params(length=0); a0.tick_params(axis="y", labelcolor=INK); a0.spines[["top", "right"]].set_visible(False); a0.grid(axis="x", color=GRID, lw=.6); a0.set_axisbelow(True)
a0.set_xlim(0, 12.3); a0.set_xlabel("Catastrophic plans (% of scenes)"); a0.set_title("(a) Type of failure", fontsize=8.5, loc="left")
M = np.array([[100*FT["joint"][a][b]/FT["joint"][a][a] for b in O] for a in P])
D = np.ma.masked_where(np.array([[a == b for b in O] for a in P]), M)
a1.imshow(D, cmap=LinearSegmentedColormap.from_list("b", ["#f3f8fe", BLUE, "#0d3f78"]), vmin=0, vmax=60, aspect="auto")
for i in range(5):
    for j in range(7): a1.text(j, i, "–" if P[i] == O[j] else f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7.5, color="white" if P[i] != O[j] and M[i, j] > 28 else INK)
SH = {"dd": "Diffu-\nsionDrive", "dp": "GTRS-\nDP", "gtrs_dense": "GTRS-\nDense", "hydra_mdp": "Hydra-\nMDP", "gtrs_aug": "GTRS-\nAug", "pdm_closed": "PDM-\nClosed", "brake_pdm_path": "Brak-\ning"}
a1.set_xticks(range(7), [SH[o] for o in O], fontsize=7); a1.set_yticks(range(5), [N[p] for p in P]); a1.tick_params(length=0, labelcolor=INK); a1.spines[:].set_visible(False); a1.axvline(4.5, color="white", lw=3)
a1.set_xlabel("Second plan"); a1.set_title("(b) Second plan also fails (% of failures)", fontsize=8.5, loc="left")
h, l = a0.get_legend_handles_labels(); fig.legend(h, l, loc="lower left", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(.02, -.01), columnspacing=1.2, handlelength=1.1)
fig.tight_layout(rect=(0, .07, 1, 1), w_pad=1.2); fig.savefig(OUT/"figures"/"failures.pdf"); preview(fig, "failures", 170)

# ROC curves of the risk scores
RO = J("p3/roc.json"); fig, axs = plt.subplots(1, 5, figsize=(7.2, 2.25), sharey=True)
for ax, p in zip(axs, P):
    q = RO[p]; ax.plot([0, 100], [0, 100], color=MUT, lw=1, ls=(0, (6, 4)), zorder=1)
    for k, c, l in (("dispersion", AQUA, "Dispersion"), ("own", ORANGE, "Confidence"), ("ours", BLUE, "Risk model")):
        if k == "own" and p == "dp": continue
        assert abs(q[k]["auroc"] - E[p]["ranking"][k]["auroc"]) < 1e-9, (p, k); ax.plot([100*v for v in q["fpr"]], [100*v for v in q[k]["tpr"]], color=c, lw=1.6, label=l, zorder=3)
    ax.plot(100*q["flag"]["fpr"], 100*q["flag"]["tpr"], "D", color=INK, ms=5.5, mec="white", mew=.8, label="Flag of the run-time check", zorder=5)
    ax.set_title(N[p], fontsize=8.5); clean(ax); ax.set_xlim(-3, 101); ax.set_ylim(0, 103); ax.set_xticks([0, 50, 100])
axs[0].set_ylabel("Detected catastrophic\nplans (%)"); fig.supxlabel("Other plans with a false alarm (%)", fontsize=8, y=.17)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h[::-1], l[::-1], loc="lower center", ncol=4, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, .1, 1, 1), w_pad=.6); fig.savefig(OUT/"figures"/"roc.pdf"); preview(fig, "roc", 170)

# which failures are corrected
RT = J("p3/repair_types.json"); fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.35), sharey=True); X = np.arange(5)
for ax, ty, t in ((axs[0], "off_road", "(a) Plans that leave the drivable area"), (axs[1], "collision_only", "(b) Plans with an at-fault collision only")):
    for i, (k, c, l) in enumerate((("0.03|interventions", BLUE, "Fewest interventions"), ("0.03|score", AQUA, "Highest score"), ("rt_rule_F7", ORANGE, "Run-time check only"))):
        v = [100*RT[p][k]["corrected_"+ty] for p in P]; ax.bar(X + .27*(i-1), v, width=.25, color=c, label=l, zorder=3)
        for x_, y_ in zip(X + .27*(i-1), v): ax.text(x_, y_+1.5, f"{y_:.0f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(X, [N[p] for p in P], fontsize=7.2); clean(ax); ax.tick_params(axis="x", labelcolor=INK); ax.set_ylim(0, 112); ax.set_title(t, fontsize=8.5, loc="left"); ax.set_yticks([0, 25, 50, 75, 100])
axs[0].set_ylabel("Corrected failures (%)"); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, .08, 1, 1), w_pad=1); fig.savefig(OUT/"figures"/"repair.pdf"); preview(fig, "repair", 170)

# number of calibration drives, and driving situations (exploratory)
FX = J("p3/fig_extra.json"); G = [10, 15, 20, 30, 40, 47, 60, 75]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.45))
for p, c, mk in zip(P, (BLUE, ORANGE, AQUA, "#f2a600", "#ee7fac"), "oDs^v"):
    for ax, k in zip(axs, ("valid", "interv")): ax.plot(G, [100*FX[p]["size"][str(g)]["interventions"][k] for g in G], color=c, lw=1.5, marker=mk, ms=5, mec="white", mew=.7, label=N[p], zorder=3)
for ax, t, y, hi in zip(axs, ("(a) Repetitions with an accepted rule", "(b) Intervention rate"), ("Rule found (%)", "Interventions (%)"), (104, 14)):
    clean(ax); ax.set_title(t, fontsize=8.5, loc="left"); ax.set_ylabel(y); ax.set_ylim(0, hi); ax.set_xlim(7, 78); ax.set_xticks([10, 20, 30, 40, 50, 60, 70]); ax.set_xlabel("Number of calibration drives")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, .09, 1, 1), w_pad=1.5); fig.savefig(OUT/"figures"/"drives.pdf"); preview(fig, "drives", 170)

from matplotlib.colors import LinearSegmentedColormap
K = ["0|0", "0|1", "1|0", "1|1", "1|2", "2|0", "2|1"]; assert all(sorted(FX[p]["situation"]) == K for p in P)
CM = LinearSegmentedColormap.from_list("b", ["#f7fafd", "#a9cbf3", BLUE, "#123f78"]); fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.2), sharey=True)
for ax, t, f, top in zip(axs, ("(a) Risk without supervisor (%)", "(b) Risk with supervisor (%)", "(c) Intervention rate (%)"), (lambda d: d["none"], lambda d: d["interventions"]["risk"], lambda d: d["interventions"]["interv"]), (20, 20, 22)):
    M = np.array([[100*f(FX[p]["situation"][k]) for k in K] for p in P]); ax.pcolormesh(M, cmap=CM, vmin=0, vmax=top, edgecolors="white", linewidth=1.5)
    for i in range(5):
        for j in range(7): ax.text(j+.5, i+.5, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] > .47*top else INK)
    ax.set_ylim(5, 0); ax.set_xticks(np.arange(7)+.5, ["<5", "5-12", "<5", "5-12", ">12", "<5", "5-12"], fontsize=7); ax.set_yticks(np.arange(5)+.5, [N[p] for p in P], fontsize=8); ax.tick_params(length=0); ax.tick_params(axis="y", labelcolor=INK); ax.spines[:].set_visible(False); ax.set_title(t, fontsize=8.5, loc="left")
    for x, w in ((1, "Left"), (3.5, "Straight"), (6, "Right")): ax.text(x, 6.05, w, ha="center", va="center", fontsize=7.5, color=INK)
    for x in (2, 5): ax.axvline(x, color="white", lw=4)
for y, w, c in ((5.38, "Speed (m/s)", MUT), (6.05, "Command", INK)): axs[0].text(-.18, y, w, ha="right", va="center", fontsize=7.2, color=c)
fig.tight_layout(w_pad=.8); fig.savefig(OUT/"figures"/"situations.pdf"); preview(fig, "situations", 170)
