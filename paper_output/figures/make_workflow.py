"""Workflow diagram of the supervisor. One specification -> workflow.drawio (editable in draw.io) and workflow.svg/.pdf (vector, for LaTeX).
Usage: python3 make_workflow.py      The PDF is printed with headless Chrome. If the .drawio file is edited by hand, export the PDF from draw.io instead (File > Export as > PDF, crop)."""
import html, pathlib, subprocess, tempfile
HERE = pathlib.Path(__file__).resolve().parent; W, H = 1000, 1112; FS = 15
FROZEN, RULE, LEARN, CAL, DATA = "#E3E3E3", "#D6E6F7", "#FCE5C8", "#DCEFDC", "#FFFFFF"
N, E = {}, []                                                       # nodes: id -> (shape, x, y, w, h, label, fill, options); edges
def node(i, shape, x, y, w, h, label, fill=DATA, **o): N[i] = (shape, x, y, w, h, label, fill, o)
def edge(a, pa, b, pb, pts=(), label="", at=None, dash=False): E.append((a, pa, b, pb, list(pts), label, at, dash))
X = [20, 218, 416, 614, 812]; BW = 168; L, R, T, B = (0, .5), (1, .5), (.5, 0), (.5, 1)

# --- phase A
node("A", "lane", 0, 0, W, 152, "A. Preparation on the training drives (once)")
node("a1", "cyl", X[0], 44, BW, 88, "Training scenes<br>3,724 scenes, 41 drives,<br>labels ℓ(<i>x</i>, <i>p</i>)")
node("a2", "box", X[1], 48, BW, 80, "<b>Planning model</b><br>(frozen): plan,<br>candidates, confidence", FROZEN)
node("a3", "box", X[2], 48, BW, 80, "<b>Run-time check</b><br>of all plans", RULE)
node("a4", "box", X[3], 48, BW, 80, "Train <b>risk model</b> <i>r</i>(<i>x</i>)<br>and <b>candidate<br>model</b> <i>q</i>(<i>x</i>, <i>p</i>)", LEARN)
node("a5", "box", X[4], 48, BW, 80, "Sort all 1,212 rules by estimated risk:<br><i>λ</i><sub>(1)</sub>, …, <i>λ</i><sub>(1212)</sub>", CAL)
for a, b in (("a1", "a2"), ("a2", "a3"), ("a3", "a4"), ("a4", "a5")): edge(a, R, b, L)
node("m0", "conn", 685, 6, 26, 26, "1"); edge("a4", T, "m0", B)

# --- phase B
b = 166
node("B", "lane", 0, b, W, 344, "B. Calibration on the calibration drives (once per operating condition)")
node("b1", "cyl", X[0], b+62, BW, 88, "Calibration scenes<br><i>n</i> scenes, <i>G</i> drives,<br>labels ℓ(<i>x</i>, <i>p</i>)")
node("b2", "box", X[1], b+66, BW, 80, "Apply every rule:<br>loss <i>L<sub>λ</sub></i>(<i>x</i>),<br>intervention <i>I<sub>λ</sub></i>(<i>x</i>)", CAL)
node("b3", "box", X[2], b+66, BW, 80, "Design effect <i>D</i><br>with drives as units", CAL)
node("b4", "box", X[3], b+66, BW, 80, "Corrected p-value<br>of rule <i>λ</i><sub>(<i>j</i>)</sub>,<br>start with <i>j</i> = 1", CAL)
node("b5", "dia", X[4], b+58, BW, 96, "<i>p</i> ≤ <i>δ</i> ?", CAL)
node("b6", "box", X[4], b+190, BW, 58, "Accept <i>λ</i><sub>(<i>j</i>)</sub>,<br><i>j</i> ← <i>j</i> + 1", CAL)
node("b7", "dia", X[2], b+171, BW, 96, "Any rule<br>accepted?", CAL)
node("b8", "box", X[1], b+184, BW, 70, "Select highest score<br>or fewest interventions", CAL)
node("b9", "box", X[1], b+278, BW, 50, "Use <i>λ</i><sub>(1)</sub>, report<br>“no guarantee”", CAL)
node("b10", "doc", X[0], b+174, BW, 92, "<b>Decision rule</b><br><i>λ̂</i> = (<i>ĝ</i>, <i>m̂</i>, <i>t̂</i>)<br>and status of the guarantee")
node("k0", "conn", 91, b+294, 26, 26, "2"); edge("b10", (.5, .93), "k0", T)
edge("a5", B, "b4", T, [(896, b+44), (698, b+44)], "order", (797, b+35))
for a, c in (("b1", "b2"), ("b2", "b3"), ("b3", "b4"), ("b4", "b5")): edge(a, R, c, L)
edge("b5", B, "b6", T, label="yes", at=(914, b+171)); edge("b6", L, "b4", B, [(698, b+219)], "next rule", (754, b+209))
edge("b5", R, "b7", R, [(990, b+106), (990, b+268), (600, b+268), (600, b+219)], "no, stop testing", (800, b+280))
edge("b7", L, "b8", R, label="yes", at=(401, b+208)); edge("b7", B, "b9", R, [(500, b+303)], "no", (514, b+285))
edge("b8", L, "b10", (1, .489)); edge("b9", L, "b10", (.75, .93), [(146, b+303)])

# --- phase C
c = 524
node("C", "lane", 0, c, W, 530, "C. Operation in every scene")
node("c1", "par", X[0], c+44, BW, 72, "Sensor data,<br>ego state,<br>route command")
node("c2", "box", X[1], c+44, BW, 72, "<b>Planning model</b><br>(frozen)", FROZEN)
node("c3", "doc", X[2], c+40, BW, 88, "Chosen plan <i>p</i><sub>0</sub>,<br>candidates <i>p</i><sub>1</sub>, …, <i>p<sub>K</sub></i>,<br>confidence")
node("c4", "par", X[0], c+156, BW, 72, "Map, route,<br>current objects")
node("c5", "box", X[1], c+156, BW, 72, "<b>PDM-Closed</b><br>(rule-based planning model)", RULE)
node("c6", "box", X[2], c+156, BW, 72, "PDM-Closed plan and<br>two braking plans", RULE)
node("ck", "sub", X[3], c+30, 366, 204, "Rule-based run-time check of <i>K</i> + 4 plans", RULE)
cw = 169
node("s1", "in", 624, c+60, 346, 28, "1. Extrapolate every object at constant velocity")
node("s2", "in", 624, c+95, 346, 28, "2. Simulate every plan for 4 s on the map")
node("s3", "in", 624, c+130, cw, 28, "3. At-fault collision"); node("s4", "in", 624+cw+8, c+130, cw, 28, "4. Drivable area")
node("s5", "in", 624, c+165, cw, 28, "5. Time to collision"); node("s6", "in", 624+cw+8, c+165, cw, 28, "6. Driving direction")
node("s7", "in", 624, c+200, 346, 28, "Output: flags (rules 3 and 4), results, progress")
edge("c1", (.95, .5), "c2", L); edge("c2", R, "c3", (0, 40/88)); edge("c3", (1, .4), "ck", (0, (75.2-30)/204))
edge("c4", (.95, .5), "c5", L); edge("c5", R, "c6", L); edge("c6", R, "ck", (0, (192-30)/204)); edge("c3", (.5, .93), "c6", T, label="path", at=(520, c+141))
edge("c4", B, "ck", (26/366, 1), [(104, c+250), (640, c+250)], "map and objects", (300, c+261))
d = c + 304
node("d1", "box", X[4], d+8, BW, 80, "<b>Risk model</b><br>estimated risk <i>r</i>(<i>x</i>)", LEARN)
node("d2", "dia", X[3], d, BW, 96, "<i>r</i>(<i>x</i>) ≥ <i>t̂</i> ?", CAL)
node("d3", "dia", X[2], d, BW, 96, "<i>ĝ</i> = 1 and<br><i>p</i><sub>0</sub> flagged?", CAL)
node("d4", "term", X[1], d+16, BW, 64, "<b>Execute</b><br>chosen plan <i>p</i><sub>0</sub>")
node("fl", "sub", X[2], d+122, 366, 92, "Fallback library: prepare plan <i>F<sub>m̂</sub></i>", RULE)
fw = 110
for k, t in enumerate(["<i>F</i><sub>1</sub> PDM-Closed", "<i>F</i><sub>2</sub> Brake on <i>p</i><sub>0</sub>", "<i>F</i><sub>3</sub> Brake on <i>F</i><sub>1</sub>", "<i>F</i><sub>4</sub> Lowest risk", "<i>F</i><sub>5</sub> Unflagged", "<i>F</i><sub>6</sub> <i>F</i><sub>1</sub> or <i>F</i><sub>5</sub>"]):
    node(f"f{k}", "in", 426 + (k % 3) * 118, d+148 + (k // 3) * 32, fw, 28, t, LEARN if k == 3 else DATA)
node("d5", "term", X[1], d+136, BW, 64, "<b>Execute</b><br>fallback plan <i>F<sub>m̂</sub></i>")
node("d6", "doc", X[0], d+34, BW, 150, "<b>Decision record</b><br>executed plan,<br>violated rule,<br>estimated risk,<br>status of the guarantee")
edge("ck", (282/366, 1), "d1", T, label="results", at=(925, c+262))
edge("ck", (146/366, 1), "d3", T, [(760, c+266), (500, c+266)], "flag of <i>p</i><sub>0</sub>", (590, c+277))
edge("d1", L, "d2", R); edge("d2", L, "d3", R, label="no", at=(599, d+37)); edge("d3", L, "d4", R, label="no", at=(401, d+37))
edge("d2", B, "fl", (282/366, 0), label="yes", at=(716, d+109)); edge("d3", B, "fl", (84/366, 0), label="yes", at=(518, d+109))
edge("fl", L, "d5", R); edge("d4", L, "d6", (1, 14/150)); edge("d5", L, "d6", (1, 134/150))
node("k1", "conn", 685, d-34, 26, 26, "2"); edge("k1", B, "d2", T)
node("k2", "conn", 430, d-28, 26, 26, "2"); edge("k2", B, "d3", ((443-416)/168, .5-(443-416)/168))
node("m1", "conn", 883, d+112, 26, 26, "1"); edge("m1", T, "d1", B)
node("k3", "conn", 806, d+140, 26, 26, "2"); edge("k3", L, "fl", (1, (153-122)/92))
node("m2", "conn", 806, d+174, 26, 26, "1"); edge("m2", L, "fl", (1, (187-122)/92))

# --- legend
y = 1072
for x, f, t, w in ((20, FROZEN, "frozen model", 92), (150, RULE, "explicit rules", 92), (284, LEARN, "trained model", 96), (420, CAL, "statistical step", 100)):
    node(f"l{x}", "in", x, y+4, 20, 20, "", f); node(f"t{x}", "text", x+24, y, w+4, 28, t)
node("lc1", "conn", 566, y+1, 26, 26, "1"); node("lt1", "text", 595, y, 184, 28, "trained models from A")
node("lc2", "conn", 778, y+1, 26, 26, "2"); node("lt2", "text", 807, y, 190, 28, "decision rule from B")

def pos(i, p): _, x, yy, w, h, *_ = N[i]; return x + p[0] * w, yy + p[1] * h
# ---------- draw.io
ST = {"lane": "rounded=0;verticalAlign=top;align=left;spacingLeft=8;spacingTop=2;fontStyle=1;fillColor=#FAFAFA;strokeColor=#666666;", "box": "rounded=0;", "cyl": "shape=cylinder3;boundedLbl=1;backgroundOutline=1;size=9;",
      "dia": "rhombus;", "doc": "shape=document;boundedLbl=1;size=0.14;", "conn": "ellipse;aspect=fixed;fontStyle=1;", "par": "shape=parallelogram;perimeter=parallelogramPerimeter;fixedSize=1;size=16;",
      "sub": "rounded=0;verticalAlign=top;spacingTop=1;fontStyle=1;strokeWidth=1.6;", "in": "rounded=0;strokeColor=#7A7A7A;", "term": "rounded=1;arcSize=50;strokeWidth=1.6;", "text": "text;align=left;strokeColor=none;fillColor=none;"}
def drawio():
    q = lambda s: html.escape(s, quote=True); o = []
    for i, (s, x, yy, w, h, t, f, _) in N.items():
        fill = "" if s in ("lane", "text") else f"fillColor={f};"
        stroke = "" if s in ("lane", "in", "text") else "strokeColor=#333333;"
        o.append(f'<mxCell id="{i}" value="{q(t)}" style="{ST[s]}whiteSpace=wrap;html=1;fontFamily=Helvetica;fontSize={FS};fontColor=#000000;{stroke}{fill}" vertex="1" parent="1"><mxGeometry x="{x}" y="{yy}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    for k, (a, pa, bb, pb, pts, t, at, dash) in enumerate(E):
        st = f"edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;endFill=1;endSize=5;strokeColor=#333333;strokeWidth=1.2;exitX={pa[0]:.4f};exitY={pa[1]:.4f};exitPerimeter=0;entryX={pb[0]:.4f};entryY={pb[1]:.4f};entryPerimeter=0;"
        p = "".join(f'<mxPoint x="{u}" y="{v}"/>' for u, v in pts)
        o.append(f'<mxCell id="e{k}" style="{st}" edge="1" parent="1" source="{a}" target="{bb}"><mxGeometry relative="1" as="geometry">' + (f'<Array as="points">{p}</Array>' if p else "") + "</mxGeometry></mxCell>")
        if t: o.append(f'<mxCell id="e{k}t" value="{q(t)}" style="text;html=1;align=center;verticalAlign=middle;fontFamily=Helvetica;fontSize=14;fontColor=#000000;strokeColor=none;fillColor=none;" vertex="1" parent="1"><mxGeometry x="{at[0]-60}" y="{at[1]-10}" width="120" height="20" as="geometry"/></mxCell>')
    return f'<mxfile host="app.diagrams.net"><diagram id="workflow" name="Supervisor workflow"><mxGraphModel dx="{W}" dy="{H}" grid="1" gridSize="2" page="1" pageWidth="{W}" pageHeight="{H}" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(o) + "</root></mxGraphModel></diagram></mxfile>"
# ---------- svg
def svg():
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="-2 -2 {W+4} {H+4}"><defs><marker id="m" viewBox="0 0 8 8" refX="8" refY="4" markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#333"/></marker></defs>']
    def label(x, yy, w, h, t, al="center", va="center", bold=False, fs=FS):
        o.append(f'<foreignObject x="{x}" y="{yy}" width="{w}" height="{h}"><div xmlns="http://www.w3.org/1999/xhtml" style="width:100%;height:100%;display:flex;align-items:{va};justify-content:{"flex-start" if al=="left" else "center"};text-align:{al};font:{"bold " if bold else ""}{fs}px/1.2 Helvetica,Arial;color:#000"><div>{t}</div></div></foreignObject>')
    for i, (s, x, yy, w, h, t, f, _) in N.items():
        a = f'fill="{f}" stroke="#333" stroke-width="1.2"'
        if s == "lane": o.append(f'<rect x="{x}" y="{yy}" width="{w}" height="{h}" fill="#FAFAFA" stroke="#666" stroke-width="1.2"/>'); label(x+8, yy+4, w-16, 24, t, "left", "flex-start", True); continue
        if s == "text": label(x, yy, w, h, t, "left"); continue
        if s in ("box", "in", "sub"): o.append(f'<rect x="{x}" y="{yy}" width="{w}" height="{h}" ' + (a if s == "box" else f'fill="{f}" stroke="{"#7A7A7A" if s=="in" else "#333"}" stroke-width="{1 if s=="in" else 1.6}"') + "/>")
        if s == "sub": label(x, yy+4, w, 24, t, va="flex-start", bold=True); continue
        if s == "term": o.append(f'<rect x="{x}" y="{yy}" width="{w}" height="{h}" rx="{h*.5}" {a.replace("1.2","1.6")}/>')
        if s == "dia": o.append(f'<path d="M{x+w/2},{yy} L{x+w},{yy+h/2} L{x+w/2},{yy+h} L{x},{yy+h/2} z" {a}/>')
        if s == "conn": o.append(f'<circle cx="{x+w/2}" cy="{yy+h/2}" r="{w/2}" {a}/>')
        if s == "par": o.append(f'<path d="M{x+16},{yy} L{x+w},{yy} L{x+w-16},{yy+h} L{x},{yy+h} z" {a}/>')
        if s == "cyl": o.append(f'<path d="M{x},{yy+9} a{w/2},9 0 0 1 {w},0 v{h-18} a{w/2},9 0 0 1 {-w},0 z M{x},{yy+9} a{w/2},9 0 0 0 {w},0" {a}/>')
        if s == "doc": u = .14*h; o.append(f'<path d="M{x},{yy} h{w} v{h-u/2} q{-w/4},{-u*.9} {-w/2},0 q{-w/4},{u*.9} {-w/2},0 z" {a}/>')
        label(x, yy + (12 if s == "cyl" else 0), w, h - (12 if s in ("cyl", "doc") else 0), t, bold=s == "conn")
    for a, pa, bb, pb, pts, t, at, dash in E:
        P = [pos(a, pa)] + pts + [pos(bb, pb)]; o.append('<polyline points="' + " ".join(f"{u:.1f},{v:.1f}" for u, v in P) + '" fill="none" stroke="#333" stroke-width="1.2" marker-end="url(#m)"/>')
        for (u0, v0), (u1, v1) in zip(P, P[1:]): assert abs(u0-u1) < .6 or abs(v0-v1) < .6, ("edge is not orthogonal", a, bb, P)
        if t: label(at[0]-60, at[1]-10, 120, 20, t, fs=14)
    return "".join(o) + "</svg>"
(HERE / "workflow.drawio").write_text(drawio()); S = svg()
with tempfile.TemporaryDirectory() as tmp:
    p = pathlib.Path(tmp) / "w.html"; p.write_text(f'<meta charset="utf-8"><style>@page{{size:{W+4}px {H+4}px;margin:0}}body{{margin:0}}svg{{display:block;width:{W+4}px;height:{H+4}px}}</style>{S}')
    subprocess.run(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless", "--disable-gpu", f"--user-data-dir={tmp}/prof", "--no-pdf-header-footer", f"--print-to-pdf={HERE}/workflow.pdf", p.as_uri()], check=True, capture_output=True, timeout=90)
print("nodes", len(N), "edges", len(E))
