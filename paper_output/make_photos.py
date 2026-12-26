"""Figures with camera images: degraded inputs and real decisions. The planned paths are drawn on the images with the calibration of the camera. Images, geometry and calibration come from the Kaggle jobs eswa-p34-images, eswa-p33-scenes-q<n>, eswa-p41-calib, eswa-p42-degraded and eswa-p43-* (full resolution); the scenes were chosen by supervisor/select_scenes.py and supervisor/select_degraded_scene.py."""
import glob, json, os, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import Polygon
ROOT = pathlib.Path(__file__).resolve().parent.parent; I = ROOT/"results/p3/scenes/full"; OUT = ROOT/"paper_output/figures"; PNG = pathlib.Path(os.environ.get("PREVIEW", ".") + "")
INK, MUT, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 9, "pdf.fonttype": 42, "text.color": INK})
def save(f, n): f.savefig(OUT/f"{n}.pdf", dpi=400); f.savefig(PNG/f"{n}.png", dpi=170); plt.close(f)

GROUND = -0.36                                                                       # height of the road in the vehicle frame (origin at the rear axle); median of the annotated objects next to the road surface, flat road assumed
def project(c, P):                                                                  # points of the vehicle frame on the image (1920 x 1080), with the lens distortion of the camera
    R, t0, K = (np.array(c[k]) for k in ("sensor2lidar_rotation", "sensor2lidar_translation", "cam_intrinsic")); k1, k2, p1, p2, k3 = c["distortion"]; q = (P - t0) @ R; z = np.maximum(q[:, 2], 1e-6); x, y = q[:, 0]/z, q[:, 1]/z; r = x*x + y*y; d = 1 + k1*r + k2*r*r + k3*r**3
    return np.c_[(x*d + 2*p1*x*y + p2*(r + 2*x*x))*K[0, 0] + K[0, 2], (y*d + p1*(r + 2*y*y) + 2*p2*x*y)*K[1, 1] + K[1, 2]], (q[:, 2] > .5) & (r < 1.2)
def on_image(a, c, poses, width, color, z=3):                                       # area that the vehicle covers when it follows the plan
    P = np.asarray(poses); P = np.vstack([[0, 0, 0], P]) if np.hypot(*P[0, :2]) > 1e-6 else P; u = np.linspace(0, len(P)-1, 200); P = np.c_[[np.interp(u, np.arange(len(P)), v) for v in (P[:, 0], P[:, 1], np.unwrap(P[:, 2]))]].T; e = []
    for s in (1, -1): q, ok = project(c, np.c_[P[:, 0] - s*np.sin(P[:, 2])*width/2, P[:, 1] + s*np.cos(P[:, 2])*width/2, np.full(len(P), GROUND)]); e.append(q[ok])
    if len(e[0]) < 2 or len(e[1]) < 2: return
    a.add_patch(Polygon(np.vstack([e[0], e[1][::-1]]), fc=color, ec="none", alpha=.28, zorder=z)); [a.plot(*q.T, color=color, lw=2, zorder=z+1) for q in e]

D, DC, DI = json.load(open(ROOT/"results/p3/degraded_scene.json")), json.load(open(ROOT/"results/p3/scenes/degraded/calib.json")), ROOT/"results/p3/scenes/degraded/full"; assert D["token"] == DC["token"]
WIDTH = json.load(open(ROOT/"results/p3/scenes/scenes_geo_q2.json"))["A"]["vehicle"]["width"]
W, PW, PH, GAP, TOP = 7.2, 2.36, 2.36*9/16, .06, .24; H = 2*(PH + TOP) + .32; f = plt.figure(figsize=(W, H)); LC = dict(zip(D["plans"], (INK, "#7a5bd0", "#8a9099", BLUE, "#c8322b"))); LN = {}
for i, (n, k, t) in enumerate(zip(("A_CAM_F0", "A_cam_dark_CAM_F0", "A_cam_fog_CAM_F0", "A_cam_blur_CAM_F0", "A_cam_drop_f0_CAM_F0"), ("clean", "cam_dark", "cam_fog", "cam_blur", "cam_drop_f0"), ("Original image", "Darkness", "Fog", "Motion blur", "Missing front camera"))):
    a = f.add_axes([(i % 3)*(PW + GAP)/W, (H - (i//3 + 1)*(PH + TOP))/H, PW/W, PH/H]); im = plt.imread(DI/f"{n}.jpg"); a.imshow(im); on_image(a, DC["cam"], D["plans"][k], WIDTH, ORANGE); a.set_xlim(0, im.shape[1]); a.set_ylim(im.shape[0], 0); a.axis("off"); a.set_title(f"({'abcde'[i]}) {t}", fontsize=9, loc="left", pad=3); LN[k] = t
b = f.add_axes([(2*(PW + GAP) + .42)/W, (H - 2*(PH + TOP) + .1)/H, (PW - .44)/W, (PH - .1)/H]); b.set_title("(f) Paths from above", fontsize=9, loc="left", pad=3)
for k, p in D["plans"].items(): p = np.vstack([[0, 0, 0], p]); b.plot(p[:, 0], p[:, 1], color=LC[k], lw=1.6, ls="-" if k != "cam_fog" else (0, (4, 2)), marker="o", ms=2.6, label=LN[k])
b.set_xlabel("Forward position (m)", fontsize=8, labelpad=1); b.set_ylabel("Left position (m)", fontsize=8, labelpad=1); b.tick_params(labelsize=8, length=2, pad=2); b.spines[["top", "right"]].set_visible(False); b.set_xlim(0, 31)
f.legend(*b.get_legend_handles_labels(), loc="lower left", ncol=5, frameon=False, fontsize=8, columnspacing=1, handlelength=1.6, handletextpad=.4, bbox_to_anchor=(-.012, -.01))
save(f, "degraded_images")

S = json.load(open(ROOT/"results/p3/scenes.json"))["scenes"]; G = {}
for x in glob.glob(str(ROOT/"results/p3/scenes/scenes_geo_q*.json")): G.update(json.load(open(x)))
CAL = json.load(open(ROOT/"results/p3/scenes/calib.json"))
T = {"A": "(a) Departure from the drivable area corrected", "B": "(b) Collision corrected", "C": "(c) Unnecessary intervention with a collision", "D": "(d) Collision not detected"}
def car(v, p):
    c, s = np.cos(p[2]), np.sin(p[2]); q = np.array([[v["length"]-v["rear"], v["width"]/2], [v["length"]-v["rear"], -v["width"]/2], [-v["rear"], -v["width"]/2], [-v["rear"], v["width"]/2]]); return q @ np.array([[c, s], [-s, c]]) + p[:2]
from matplotlib.path import Path
def contacts(g, n):                                                                 # contacts of the simulated plan with the recorded motion of the objects, every 0.5 s
    out = []
    for t in range(9):
        c = car(g["vehicle"], np.array(g[n][t*5]))
        for o in g["objects"]:
            q = o["future"][t]
            if q and (Path(q).contains_points(c).any() or Path(np.vstack([c, c[:1]])).contains_points(np.array(q)[:4]).any()): out.append((t*.5, o["type"], q))
    return out
K = [k for k in "ABCD" if k in G]; W, PW, PH, MH, GAP, TOP = 7.2, 3.55, 3.55*9/16, 1.42, .05, .26; COL = TOP + PH + GAP + MH; H = 2*COL + .1 + .34; f = plt.figure(figsize=(W, H))
for i, k in enumerate(K):                                                             # camera image above the map
    g, s = G[k], S[k]; assert g["token"] == s["token"] == CAL[k]["token"]; x0, y0 = (i % 2)*(W - PW), H - (i//2)*(COL + .1) - TOP - PH; a = f.add_axes([x0/W, y0/H, PW/W, PH/H]); im = plt.imread(I/f"{k}_CAM_F0.jpg"); a.imshow(im)
    if s["intervened"]: on_image(a, CAL[k]["cam"], g["executed"], g["vehicle"]["width"], BLUE, 5)
    on_image(a, CAL[k]["cam"], g["chosen"], g["vehicle"]["width"], ORANGE); a.set_xlim(0, im.shape[1]); a.set_ylim(im.shape[0], 0); a.axis("off"); a.set_title(T[k], fontsize=9, loc="left", pad=3)
    b = f.add_axes([x0/W, (y0 - GAP - MH)/H, PW/W, MH/H]); R_ = PW/MH; ch, ex = np.array(g["chosen"]), np.array(g["executed"]); pts = np.vstack([ch[:, :2], ex[:, :2]]); cx, cy = (pts.min(0)+pts.max(0))/2; h = max(np.ptp(pts[:, 1])/2 + 3.5, (np.ptp(pts[:, 0])/2 + 6)/R_, 6); w = R_*h
    b.set_facecolor("#ffffff"); [b.add_patch(Polygon(m["xy"], fc="#e4e6ea", ec="none", zorder=0)) for m in g["map"]]; [b.add_patch(Polygon(m["xy"], fc="none", ec="#c3c7ce", lw=.4, zorder=1)) for m in g["map"] if m["type"] in ("LANE", "LANE_CONNECTOR")]
    for o in g["objects"]:
        b.add_patch(Polygon(o["now"], fc="#8a9099", ec="white", lw=.4, zorder=3)); q = o["future"][-1] or next((x for x in o["future"][::-1] if x), None)
        if q and np.linalg.norm(np.mean(q[:4], 0)-np.mean(o["now"][:4], 0)) > .7: c0, c1 = np.mean(o["now"][:4], 0), np.mean(q[:4], 0); b.plot([c0[0], c1[0]], [c0[1], c1[1]], color="#8a9099", lw=.8, ls=(0, (2, 2)), zorder=2)
    b.add_patch(Polygon(car(g["vehicle"], np.zeros(3)), fc=INK, ec="white", lw=.5, zorder=6))
    for p, c, z in ((ch, ORANGE, 4), (ex, BLUE, 5)):
        if c == BLUE and not s["intervened"]: continue
        b.plot(p[:, 0]+1.4, p[:, 1], color=c, lw=2, zorder=z+3); b.add_patch(Polygon(car(g["vehicle"], p[-1]), fc="none", ec=c, lw=1.6, zorder=z+3))
    for n in ("chosen", "executed") if s["intervened"] else ("chosen",):                  # object at the time of the last contact
        z = contacts(g, n)
        if z: b.add_patch(Polygon(z[-1][2], fc="#8a909955", ec=INK, lw=.8, ls=(0, (2, 1.2)), zorder=6))
    b.set_xlim(cx-w, cx+w); b.set_ylim(cy-h, cy+h); b.set_aspect("equal"); b.set_xticks([]); b.set_yticks([]); b.spines[:].set_color("#bdbdbd"); b.spines[:].set_linewidth(.6)
    u = 2*w/PW; b.add_patch(plt.Rectangle((cx+w-11-.1*u, cy+h-.26*u), 11, .22*u, fc="white", ec="none", alpha=.85, zorder=8)); b.plot([cx+w-10.5-.1*u, cx+w-.5-.1*u], [cy+h-.22*u]*2, color=INK, lw=1.2, zorder=9); b.text(cx+w-5.5-.1*u, cy+h-.2*u, "10 m", ha="center", va="bottom", fontsize=8, zorder=9)
from matplotlib.lines import Line2D
f.legend(handles=[Line2D([], [], color=ORANGE, lw=1.5, label="Chosen plan"), Line2D([], [], color=BLUE, lw=1.5, label="Executed fallback plan"), Polygon([[0, 0]], fc=INK, label="Vehicle"), Polygon([[0, 0]], fc="#8a9099", label="Other objects"), Polygon([[0, 0]], fc="#8a909955", ec=INK, lw=.8, ls=(0, (2, 1.2)), label="Object at contact")], loc="lower center", ncol=5, frameon=False, fontsize=9, columnspacing=1.1, handlelength=1.6, bbox_to_anchor=(.5, -.005))
save(f, "scenes"); print("scenes drawn", K)
for k in K: print(k, {n: [(t, y) for t, y, _ in contacts(G[k], n)][:3] for n in ("chosen", "executed")}, S[k]["source"], S[k]["label_chosen"], S[k]["executed_catastrophic"])
