"""Full-resolution versions (1920 x 1080) of the front camera images for Figures 2 and 10: the jobs of build_p34.py and build_p42.py without the reduction of the size, front camera only."""
import ast, json, pathlib
R = pathlib.Path(__file__).resolve().parent; A = R.parent/"accounts/k3"
for src, new in (("p34_images", "p43_scenes_full"), ("p42_degraded", "p43_degraded_full")):
    t = (A/src/f"{src}.py").read_text(); t = t.replace('CAMS = ["CAM_L0", "CAM_F0", "CAM_R0"]', 'CAMS = ["CAM_F0"]'); assert 'CAMS = ["CAM_F0"]' in t
    a = "cv2.imwrite(dst, cv2.resize(x, (960, round(960 * h / w)), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])"; assert t.count(a) == 1
    t = t.replace(a, "assert w == 1920; cv2.imwrite(dst, x, [cv2.IMWRITE_JPEG_QUALITY, 95])"); ast.parse(t); d = A/new; d.mkdir(exist_ok=True); (d/f"{new}.py").write_text(t)
    m = json.load(open(A/src/"kernel-metadata.json")); s = "eswa-" + new.replace("_", "-"); m.update(id=f"kaggle-user-3/{s}", title=s, code_file=f"{new}.py"); json.dump(m, open(d/"kernel-metadata.json", "w"), indent=1); print(m["id"])
