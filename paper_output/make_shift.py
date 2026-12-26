"""RQ3: two figures and the numbers for the text, read from results/p3/rq3_*.json and rq3_shiftcal_*.json.
While fewer than MIN_DRIVES drives are covered, everything goes to paper_output/interim/ and is not used in the paper."""
import json, pathlib, sys
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker
from matplotlib.colors import LinearSegmentedColormap
import os
def preview(fig, name, dpi):                                  # optional PNG copy for a visual check
    if os.environ.get("PREVIEW"): fig.savefig(os.path.join(os.environ["PREVIEW"], name + ".png"), dpi=dpi)
ROOT = pathlib.Path(__file__).resolve().parent.parent; J = lambda f: json.load(open(ROOT/"results/p3"/f)); MIN_DRIVES = 90; A = "0.03"
P = ["dd", "dp", "gtrs_dense", "hydra_mdp"]; N = dict(dd="DiffusionDrive", dp="GTRS-DP", gtrs_dense="GTRS-Dense", hydra_mdp="Hydra-MDP")
V = ["cam_dark", "cam_fog", "cam_blur", "cam_drop_f0", "ego_speed_bias", "ego_speed_stuck"]; VN = ["Darkness", "Fog", "Motion\nblur", "Missing\nfront cam.", "Speed\nbias", "Delayed\nspeed"]
R = {p: J(f"rq3_{p}.json") for p in P}; SC = {p: J(f"rq3_shiftcal_{p}.json") for p in P}; dr = min(R[p][f"{v}|privileged"]["n_logs"] for p in P for v in V); final = dr >= MIN_DRIVES
OUT = ROOT/"paper_output" if final else ROOT/"paper_output/interim"; (OUT/"figures").mkdir(parents=True, exist_ok=True); print("drives", dr, "FINAL" if final else "INTERIM", OUT)
INK, MUT, GRID, BLUE, ORANGE, AQUA = "#191919", "#666666", "#e3e3e3", "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 8, "axes.edgecolor": "#bdbdbd", "axes.linewidth": .6, "xtick.color": MUT, "ytick.color": MUT, "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42})
g = lambda p, v, m, k="risk", o="privileged", a=A: R[p][f"{v}|{o}"][a][m][k]
# risk per condition
fig, axs = plt.subplots(1, 4, figsize=(7.4, 3.2), sharey=True); x = np.arange(6)
for ax, p in zip(axs, P):
    ax.axhline(3, color=MUT, lw=1, ls=(0, (6, 4)), zorder=1)
    for m, c, mk, l, dx in (("none", MUT, "s", "Without supervisor", 0), ("corr_aware", AQUA, "D", "Highest score", -.24), ("corr_aware_min", BLUE, "o", "Fewest interventions", 0), ("rt_rule_F7", ORANGE, "^", "Run-time check only", .24)):
        y = np.array([100*g(p, v, m) for v in V]); ax.plot(x+dx, y, mk, color=c, ms=5, mec="white", mew=.6, label=l, zorder=4)
        if m != "none": ci = np.array([g(p, v, m, "risk_ci95_logboot") for v in V])*100; ax.vlines(x+dx, np.maximum(ci[:, 0], .3), ci[:, 1], color=c, lw=1, zorder=3)
    ax.set_yscale("log"); ax.set_ylim(.4, 60); ax.set_yticks([.5, 1, 3, 10, 30], ["0.5", "1", "3", "10", "30"]); ax.minorticks_off(); ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.set_xticks(x, [s.replace("\n", " ") for s in VN], rotation=55, ha="right", fontsize=7, rotation_mode="anchor"); ax.set_title(N[p], fontsize=8.5); ax.set_xlim(-.5, 5.5)
for ax in axs: ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
axs[0].set_ylabel("Risk (%)"); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8); fig.tight_layout(rect=(0, .07, 1, 1), w_pad=.6)
fig.savefig(OUT/"figures"/"shift_risk.pdf"); preview(fig, "shift_risk", 170)
# violation frequency per calibration method
M = [("Original inputs, same scenes", lambda p, v: g(p, v, "clean_corr_aware", "viol")), ("Highest score", lambda p, v: g(p, v, "corr_aware", "viol")), ("Fewest interventions", lambda p, v: g(p, v, "corr_aware_min", "viol")), ("Weighted calibration", lambda p, v: g(p, v, "weighted", "viol")),
     ("Group calibration", lambda p, v: g(p, v, "mondrian", "viol")), ("Online adjustment", lambda p, v: g(p, v, "online_executed", "viol")), ("Run-time check only", lambda p, v: g(p, v, "rt_rule_F7", "viol")),
     ("Unsuitable rule, same condition", lambda p, v: SC[p][v][A]["same_score"]["viol_and_found"]), ("Unsuitable rule, other conditions", lambda p, v: SC[p][v][A]["pooled_score"]["viol_and_found"])]   # last two rows: a different measure
Z = np.array([[100*f(p, v) for v in V for p in P] for _, f in M]); CM = LinearSegmentedColormap.from_list("b", ["#f7fafd", "#a9cbf3", BLUE, "#123f78"])
fig, ax = plt.subplots(figsize=(7.4, 3.3)); ax.pcolormesh(Z, cmap=CM, vmin=0, vmax=100, edgecolors="white", linewidth=1)
for i in range(Z.shape[0]):
    for j in range(24): ax.text(j+.5, i+.5, f"{Z[i, j]:.0f}", ha="center", va="center", fontsize=6.7 if Z[i, j] >= 99.5 else 7.4, color="white" if Z[i, j] > 45 else INK, fontweight="bold" if Z[i, j] > 10+1e-6 else "normal")
ax.set_ylim(len(M), 0); ax.set_yticks(np.arange(len(M))+.5, [m for m, _ in M], fontsize=7.8); ax.tick_params(length=0); ax.tick_params(axis="y", labelcolor=INK); ax.spines[:].set_visible(False); ax.set_xticks(np.arange(24)+.5, ["DD", "DP", "De", "Hy"]*6, fontsize=6.8)
for k in range(1, 6): ax.axvline(4*k, color="white", lw=5)
ax.axhline(1, color="white", lw=5); ax.axhline(7, color="white", lw=5)
for k, n in enumerate(VN): ax.text(4*k+2, -.25, n.replace("cam.", "camera").replace("\n", " "), ha="center", va="bottom", fontsize=7.6)
fig.tight_layout(); fig.savefig(OUT/"figures"/"shift_viol.pdf"); preview(fig, "shift_viol", 170)
# facts for the text
f1 = lambda v: "/".join(f"{100*x:.1f}" for x in v)
for v in V:
    print(f"{v:16s} scenes {[R[p][f'{v}|privileged']['n_target'] for p in P]} drives {[R[p][f'{v}|privileged']['n_logs'] for p in P]}")
    print("   none, original → degraded", f1([R[p][f"{v}|privileged"]["base_clean_same_scenes"] for p in P]), "→", f1([R[p][f"{v}|privileged"]["base_target"] for p in P]), "| AUROC", "/".join(f"{R[p][f'{v}|privileged']['auroc_risk']:.3f}" for p in P))
    for o in ("privileged", "perceived"): print("  ", o, *[f"{m}: {f1([g(p, v, m, 'risk', o) for p in P])} viol {f1([g(p, v, m, 'viol', o) for p in P])} int {f1([g(p, v, m, 'interv', o) for p in P])} |" for m in ("corr_aware", "corr_aware_min", "rt_rule_F7")])
    print("   same condition: rule found", f1([SC[p][v][A]["same_score"]["found"] for p in P]))
