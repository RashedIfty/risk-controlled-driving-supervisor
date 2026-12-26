"""Output-only risk features for the supervisor (Section 3.12). Only planner outputs and ego state are used,
never anything derived from the future or from ground-truth scoring."""
from __future__ import annotations

import numpy as np


def _softmax(z):
    z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)


def plan_geometry(traj):
    """traj: (N, 8, 3) ego-relative poses at 0.5 s. Returns per-plan geometry features."""
    xy = traj[..., :2]; h = traj[..., 2]
    step = np.linalg.norm(np.diff(np.concatenate([np.zeros_like(xy[:, :1]), xy], 1), axis=1), axis=-1)
    length = step.sum(1)
    v = step / 0.5; acc = np.diff(v, axis=1) / 0.5
    return {"len": length, "end_x": xy[:, -1, 0], "end_y": xy[:, -1, 1], "end_h": h[:, -1],
            "abs_end_y": np.abs(xy[:, -1, 1]), "abs_end_h": np.abs(h[:, -1]),
            "v_first": v[:, 0], "v_last": v[:, -1], "max_abs_acc": np.abs(acc).max(1), "min_acc": acc.min(1),
            "heading_rate_max": np.abs(np.diff(np.concatenate([np.zeros_like(h[:, :1]), h], 1), axis=1)).max(1) / 0.5}


def candidate_set(cands, chosen):
    """cands: (N, K, 8, 3); chosen: (N, 8, 3). Dispersion and agreement features."""
    end = cands[:, :, -1, :2]; mid = cands[:, :, 3, :2]
    c_end = chosen[:, None, -1, :2]
    d_end = np.linalg.norm(end - c_end, axis=-1)
    return {"cand_end_std": np.linalg.norm(end.std(1), axis=-1), "cand_mid_std": np.linalg.norm(mid.std(1), axis=-1),
            "cand_head_std": cands[:, :, -1, 2].std(1), "chosen_to_mean_end": np.linalg.norm(end.mean(1) - chosen[:, -1, :2], axis=-1),
            "cand_end_dist_med": np.median(d_end, 1), "cand_end_dist_max": d_end.max(1)}


def ego(ego_vel, ego_acc, cmd):
    """ego_vel, ego_acc: (N, 4, 2) history; cmd: (N, 4) one-hot."""
    sp = np.linalg.norm(ego_vel, axis=-1); ac = ego_acc[:, -1]
    f = {"speed": sp[:, -1], "speed_change": sp[:, -1] - sp[:, 0], "acc_lon": ac[:, 0], "acc_lat": ac[:, 1]}
    for i in range(cmd.shape[1]):
        f[f"cmd_{i}"] = cmd[:, i]
    return f


def diffusiondrive(npz):
    """Features for DiffusionDrive from its candidate dump (dd_q*.npz)."""
    p = _softmax(npz["all_scores"]); ps = np.sort(p, 1)
    f = {"own_top_prob": ps[:, -1], "own_margin": ps[:, -1] - ps[:, -2],
         "own_entropy": -(p * np.log(p + 1e-12)).sum(1), "own_logit_gap": np.sort(npz["all_scores"], 1)[:, -1] - np.sort(npz["all_scores"], 1)[:, -2]}
    for k, v in plan_geometry(npz["traj"]).items(): f[f"plan_{k}"] = v
    f.update(candidate_set(npz["all_traj"], npz["traj"]))
    f.update(ego(npz["ego_vel"], npz["ego_acc"], npz["cmd"]))
    return f


def to_matrix(fdict):
    names = sorted(fdict)
    return np.stack([np.asarray(fdict[n], float) for n in names], 1), names
