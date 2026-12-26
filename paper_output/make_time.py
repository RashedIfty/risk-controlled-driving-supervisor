"""Figure: time per decision (check with the NAVSIM code, check with the array version, complete decision with the PDM-Closed plan). Data: p39 and p40, same 1,000 scenes; rules as in supervisor/verify_pdm.py."""
import glob, os, pathlib
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = pathlib.Path(__file__).resolve().parent.parent; INK, MUT, GRID, BLUE, ORANGE, AQUA, YEL = "#191919", "#666666", "#e3e3e3", "#257de0", "#f47230", "#00b894", "#e0a100"; RISK = .021
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 8, "axes.edgecolor": "#bdbdbd", "axes.linewidth": .6, "xtick.color": MUT, "ytick.color": MUT, "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42})
T = pd.concat([pd.read_csv(x) for x in sorted(glob.glob(str(ROOT/"results/p26/gc/q*/compare3_q?.csv")))]); T = T[T["mode"] == "rt_cv"].copy(); T["check"] = T[["t_match", "t_prep", "t_sim", "t_check", "t_gc"]].sum(axis=1)
p = pd.concat([pd.read_csv(f, names=["token", "city", "run", "init", "route", "map", "plan"]).assign(acc=f.split("/")[-2]) for f in sorted(glob.glob(str(ROOT/"results/p26/pdm/q*/pdm_time_q?.csv")))]); p = p[p.run == "cold"]; p = p[p.duplicated(["acc", "city"])]; p["pdm"] = p["map"] + p["plan"]
f = T[T.kind == "fast2gc"]; d = f.merge(p[["token", "pdm"]], on="token"); d["total"] = d.pdm + d.check + d.t_map + RISK
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.25), gridspec_kw={"width_ratios": [1, 1.25]}); ax = axs[0]
for n, x, c in (("Check, array version", f.check, AQUA), ("Check, NAVSIM code", T[T.kind == "exact"].check, ORANGE), ("Complete decision", d.total, BLUE)): x = np.sort(x.values); ax.plot(x, 100*np.arange(1, len(x)+1)/len(x), color=c, lw=1.6, label=n)
ax.axvline(.5, color=MUT, lw=1, ls=(0, (6, 4))); ax.set_xlim(0, 1.75); ax.set_ylim(0, 102); ax.set_xlabel("Time (s)"); ax.set_ylabel("Decisions (%)"); ax.set_title("(a) Distribution", fontsize=8.5, loc="left"); ax.legend(frameon=False, fontsize=7.2, loc="lower right", handlelength=1.4, bbox_to_anchor=(1.03, 0))
ax = axs[1]; rows = [("All decisions", d), ("Slowest 5 %", d[d.total >= d.total.quantile(.95)])]
for i, (l, g) in enumerate(rows):
    z = 0; q = [("Plan of PDM-Closed", g.pdm.mean(), BLUE), ("Check, simulation", g.t_sim.mean(), YEL), ("Check, rules", (g.check+g.t_map-g.t_sim).mean(), AQUA), ("Risk model and rule", RISK, ORANGE)]
    for nm, v, c in q: ax.barh(i, v, left=z, color=c, height=.5, edgecolor="white", linewidth=1, label=nm if i == 0 else None, zorder=3); z += v
    ax.text(z+.015, i, f"{z:.2f} s", va="center", fontsize=7.4)
ax.set_yticks(range(2), [l for l, _ in rows]); ax.tick_params(axis="y", labelcolor=INK); ax.set_ylim(1.6, -.6); ax.set_xlabel("Mean time (s)"); ax.set_title("(b) Parts of the complete decision", fontsize=8.5, loc="left"); ax.set_xlim(0, ax.get_xlim()[1]*1.1)
for ax, k in zip(axs, "yx"): ax.spines[["top", "right"]].set_visible(False); ax.grid(axis=k, color=GRID, lw=.6); ax.set_axisbelow(True); ax.tick_params(length=0)
h, l = axs[1].get_legend_handles_labels(); fig.legend(h, l, loc="lower right", ncol=4, frameon=False, fontsize=7.4, bbox_to_anchor=(1, -.01), columnspacing=1.2, handlelength=1.2); fig.tight_layout(rect=(0, .075, 1, 1), w_pad=1.4)
out = ROOT/"paper_output/figures/time.pdf"; fig.savefig(out); print(out, len(d), round(d.total.median(), 3))
if os.environ.get("PREVIEW"): fig.savefig(os.path.join(os.environ["PREVIEW"], "time.png"), dpi=170)
