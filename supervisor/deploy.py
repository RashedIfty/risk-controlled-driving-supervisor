"""Reusable supervisor for a frozen end-to-end planning model (one interface for calibration and operation).

Before deployment:  rule, certificate = calibrate(...)          labelled calibration scenes -> decision rule and status of the guarantee
In every scene:     decision = supervisor.decide(chosen, candidates, confidence, speed, pdm_closed, check)

Plans are arrays (8, 3): x, y, heading in the vehicle frame every 0.5 s. `check` is the rule-based run-time check: a function that takes plans (N, 8, 3) and returns a dict of
arrays of length N with the keys CHECK_KEYS. It must use only information that is available at the time of the decision. The supervisor needs no internal state of the planning model.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import pickle
import numpy as np
from scipy.stats import binom

CHECK_KEYS = ["no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "ego_progress", "driving_direction_compliance", "pdm_score"]
FALLBACKS = {"F1_pdm": "rule-based planner", "F2_brake_chosen": "braking along the chosen path", "F3_brake_pdm": "braking along the path of the rule-based planner",
             "F4_lowrisk": "candidate with the lowest estimated risk", "F6_rtclose": "unflagged candidate closest to the chosen plan", "F7_rtsafe": "rule-based planner if unflagged, otherwise closest unflagged candidate"}


@dataclass(frozen=True)
class Rule:
    g: int                # 1: a flag of the check is sufficient for an intervention
    fallback: str         # key of FALLBACKS
    t: float              # threshold on the estimated risk


@dataclass(frozen=True)
class Certificate:
    valid: bool           # False: no rule was accepted, no guarantee is available
    alpha: float
    delta: float
    n_scenes: int
    n_drives: int
    design_effect: float
    condition: str = "clean inputs"      # the operating condition of the calibration data; the bound holds only for this condition
    def text(self):
        if not self.valid: return f"no guarantee available at {100 * self.alpha:g} % ({self.condition})"
        return f"rate of catastrophic executed plans at most {100 * self.alpha:g} % with confidence {100 * (1 - self.delta):g} %, on average over scenes, for: {self.condition}"


@dataclass(frozen=True)
class Assessment:
    risk: float
    flags: tuple          # violated rules of the chosen plan
    options: dict         # fallback -> (plan, source)


@dataclass(frozen=True)
class Decision:
    plan: np.ndarray = field(repr=False)
    source: str = ""      # which plan is executed, e.g. "chosen", "pdm_closed", "cand_03"
    intervened: bool = False
    reasons: tuple = ()
    risk: float = 0.0
    guarantee: str = ""
    violated_rules: tuple = ()      # rules that the chosen plan violates according to the check, stored in every scene


def brake_along(poses, v0, a=4.0):
    """Braking at a m/s^2 along the path of a plan until the vehicle stops."""
    pts = np.vstack([[0.0, 0.0], poses[:, :2]]); hd = np.concatenate([[0.0], np.unwrap(poses[:, 2])]); seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); length = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.arange(1, 9) * 0.5; v0 = max(float(v0), 0.0); s = np.maximum(np.where(t < v0 / a, v0 * t - 0.5 * a * t ** 2, v0 ** 2 / (2 * a)), 0.0); out = []
    for si in s:
        if length[-1] < 1e-6: out.append([si, 0.0, 0.0]); continue
        if si >= length[-1]:
            d = pts[-1] - pts[-2] if seg[-1] > 1e-6 else np.array([np.cos(hd[-1]), np.sin(hd[-1])]); p = pts[-1] + d / max(np.linalg.norm(d), 1e-6) * (si - length[-1]); out.append([p[0], p[1], hd[-1]]); continue
        k = int(np.searchsorted(length, si, side="right") - 1); r = (si - length[k]) / max(seg[k], 1e-9); p = pts[k] + r * (pts[k + 1] - pts[k]); out.append([p[0], p[1], hd[k] + r * (hd[k + 1] - hd[k])])
    return np.array(out)


class Supervisor:
    def __init__(self, risk_model, candidate_model, features, rule: Rule, certificate: Certificate):
        self.risk_model, self.candidate_model, self.features, self.rule, self.certificate = risk_model, candidate_model, list(features), rule, certificate

    def assess(self, chosen, candidates, confidence, speed, pdm_closed, check) -> Assessment:
        """Runs the check once on all plans, estimates the risk of the chosen plan and prepares every fallback plan."""
        K = len(candidates); bc, bp = brake_along(chosen, speed), brake_along(pdm_closed, speed)
        c = check(np.concatenate([[pdm_closed, chosen], candidates, [bc, bp]])); c = {k: np.asarray(c[k], np.float32) for k in CHECK_KEYS}      # 32-bit as in training: another precision can move a value across a tree threshold
        flag = ((c["no_at_fault_collisions"] == 0) | (c["drivable_area_compliance"] == 0)).astype(float); q = slice(2, 2 + K); s = c["pdm_score"][q]
        f = {f"f_rt_chosen_{k}": c[k][1] for k in CHECK_KEYS}; f.update(f_rt_chosen_cat=flag[1], f_rt_cand_frac_fail=flag[q].mean(), f_rt_cand_best_score=s.max(), f_rt_cand_mean_score=s.mean(),
                 f_rt_gap_best_minus_chosen=s.max() - c["pdm_score"][1], f_rt_pdm_cat=flag[0], f_rt_pdm_score=c["pdm_score"][0], f_v0=speed, **confidence)
        x = np.array([[f.get(k, np.nan) for k in self.features]], float); risk = float(self.risk_model.predict_proba(np.where(np.isnan(x), -1, x))[0, 1])
        z = np.column_stack([np.arange(K), flag[q], s] + [c[k][q] for k in ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "ego_progress")])
        low = int(self.candidate_model.predict_proba(z)[:, 1].argmin()); d = np.where(flag[q] == 0, np.linalg.norm(candidates[:, -1, :2] - chosen[-1, :2], axis=1), np.inf)
        close = (candidates[int(d.argmin())], f"cand_{int(d.argmin()):02d}") if np.isfinite(d).any() else (bc, "brake_chosen_path")
        opt = {"F1_pdm": (pdm_closed, "pdm_closed"), "F2_brake_chosen": (bc, "brake_chosen_path"), "F3_brake_pdm": (bp, "brake_pdm_path"), "F4_lowrisk": (candidates[low], f"cand_{low:02d}"),
               "F6_rtclose": close, "F7_rtsafe": (pdm_closed, "pdm_closed") if flag[0] == 0 else close}
        names = tuple(n for k, n in (("no_at_fault_collisions", "at-fault collision"), ("drivable_area_compliance", "leaves the drivable area")) if c[k][1] == 0)
        return Assessment(risk, names, opt)

    def decide(self, chosen, candidates, confidence, speed, pdm_closed, check) -> Decision:
        return self.apply(self.assess(chosen, candidates, confidence, speed, pdm_closed, check), chosen, self.rule)

    def apply(self, a: Assessment, chosen, rule: Rule) -> Decision:
        by_flag, by_risk = rule.g == 1 and bool(a.flags), a.risk >= rule.t; why = tuple(f"check: {n}" for n in a.flags) if by_flag else ()
        if by_risk: why += (f"estimated risk {a.risk:.3f} reaches the threshold {rule.t:.3f}",)
        plan, src = a.options[rule.fallback] if by_flag or by_risk else (chosen, "chosen")
        return Decision(plan, src, by_flag or by_risk, why, a.risk, self.certificate.text(), a.flags)

    def save(self, path): pickle.dump(self.__dict__, open(path, "wb"))
    @classmethod
    def load(cls, path): return cls(**pickle.load(open(path, "rb")))         # only load files from a trusted source


def calibrate(loss, score, intervene, order, unsupervised, drives, alpha, delta=0.1, prefer="score", condition="clean inputs"):
    """Correlation-aware learn-then-test. loss, score, intervene: (rules x calibration scenes); order: rules from the lowest risk, fixed on other data;
    unsupervised: index of the rule that never intervenes; drives: drive of each scene; prefer: 'score' or 'interventions'. Returns (rule index, Certificate)."""
    n = loss.shape[1]; u, inv = np.unique(np.asarray(drives), return_inverse=True); G = len(u); m = np.bincount(inv); k = np.bincount(inv, weights=loss[unsupervised].astype(float)); r = k.sum() / n
    var = r * (1 - r) / n; D = max(1.0, ((k - r * m) ** 2).sum() * G / (G - 1) / n ** 2 / var) if var > 0 else 1.0
    p = binom.cdf(np.ceil(loss.sum(1) / D), np.floor(n / D), alpha)[order]; stop = np.flatnonzero(p > delta); acc = np.asarray(order)[: stop[0] if len(stop) else len(order)]
    cert = Certificate(len(acc) > 0, alpha, delta, n, G, float(D), condition)
    if not len(acc): return int(order[0]), cert
    sc, iv = -np.round(score[acc].astype(float).mean(1), 9), intervene[acc].sum(1)
    return int(acc[np.lexsort((iv, sc) if prefer == "score" else (sc, iv))[0]]), cert
