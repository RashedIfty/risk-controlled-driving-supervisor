# --- run-time check with wrong inputs (3.18; design fixed before any result). Labels are not computed here. ---
def pert_draw(tok, nid):
    """One set of errors per scene, equal for all plans and planning models; the single errors and their combination use the same values."""
    g = np.random.default_rng([2026, int(tok[:8], 16)]); return dict(loc=g.normal(0, 0.3, 2), yaw=np.deg2rad(g.normal(0, 1.0)), dist=g.normal(1, 0.05), turn=g.normal(1, 0.1), pos=g.normal(0, 0.5, (nid, 2)), vel=g.normal(0, 0.5, (nid, 2)), miss=g.random(nid) < 0.10)

def rot(a, x): c, s = np.cos(a), np.sin(a); return np.stack([c * x[..., 0] - s * x[..., 1], s * x[..., 0] + c * x[..., 1]], -1)

def dyn_states(st, dist, turn):
    """Motion with a wrong vehicle model: distance of every step times dist, change of the heading times turn, integrated again from the current pose."""
    q = st.copy(); h = np.unwrap(st[..., 2], axis=1); h2 = h[:, :1] + turn * (h - h[:, :1]); d = np.diff(st[..., :2], axis=1); q[:, 1:, :2] = st[:, :1, :2] + np.cumsum(dist * rot(h2[:, :-1] - h[:, :-1], d), axis=1)
    q[..., 2] = np.arctan2(np.sin(h2), np.cos(h2)); q[..., 3:5] = dist * st[..., 3:5]; return q                       # columns 3 and 4: velocity in the vehicle frame

def shift_states(st, o, loc, yaw):
    """Wrong pose on the map: the vehicle is turned about its rear axle o and moved; the map stays."""
    q = st.copy(); q[..., :2] = o + loc + rot(yaw, st[..., :2] - o); h = st[..., 2] + yaw; q[..., 2] = np.arctan2(np.sin(h), np.cos(h)); return q

class FastRT3(FastRT2):
    pert = None; parts_on = (); nominal = None
    def _objects(self, mc, keep):
        super()._objects(mc, keep); B, e = self._ob, self.pert
        if e is None or B["n"] == 0: return
        i = B["tid"]; far = np.zeros(B["n"], bool)
        if "obj" in self.parts_on:                                          # wrong position and velocity, missing objects; objects that seem to overlap the vehicle now are ignored, as in the check without errors
            mv = (B["agent"] & ~B["stopped"])[i]; B["xy"] = B["xy"] + e["pos"][i][:, None]; B["v"] = B["v"] + e["vel"][i] * mv[:, None]; far = e["miss"][i] | shapely.intersects(shapely.polygons(B["xy"]), mc.ego_state.car_footprint.oriented_box.geometry)
        if "map" in self.parts_on: o = np.array([mc.ego_state.rear_axle.x, mc.ego_state.rear_axle.y]); B["xy"] = o + e["loc"] + rot(e["yaw"], B["xy"] - o); B["v"] = rot(e["yaw"], B["v"])
        B["xy"] = B["xy"] + 1e6 * far[:, None, None]; B["mid"] = B["xy"][:, :4].mean(1); B["ok"] = (~far if "obj" in self.parts_on else B["ok"]); B["last_ok"] = np.zeros(B["nid"], int)
        for k in range(B["n"]):
            if B["ok"][k]: B["last_ok"][i[k]] = k
    def _calculate_history_comfort(self):
        """Comfort depends on the motion only, not on the pose on the map: calculated from the states without errors, because these continue the past motion."""
        s = self._states; self._states = s if self.nominal is None else self.nominal; super()._calculate_history_comfort(); self._states = s

PERT_MODES = {"rt_p_obj": ("obj",), "rt_p_map": ("map",), "rt_p_dyn": ("dyn",), "rt_p_all": ("obj", "map", "dyn")}

def score_pert(job):
    tok, per, i = job; rows = []
    try:
        samp = G["sim"].proposal_sampling; mc = G["loader"].get_from_token(tok); v0 = float(mc.ego_state.dynamic_car_state.rear_axle_velocity_2d.x); prepare_map(mc.drivable_area_map); f = G["fast"]; o = np.array([mc.ego_state.rear_axle.x, mc.ego_state.rear_axle.y])
        e = pert_draw(tok, len({x.track_token for x in mc.current_tracked_objects[0].tracked_objects.tracked_objects})); modes = dict(PERT_MODES)
        if i % 20 == 0 or os.environ.get("PILOT"): modes["rt_ref"] = ()
        for P, (chosen, cands) in per.items():
            nm = ["pdm_closed", f"{P}_chosen"] + [f"{P}_cand_{k:02d}" for k in range(cands.shape[0])] + [f"{P}_brake_chosen_path", "brake_pdm_path"]; st = G["sim"].simulate_proposals(fast_states(chosen, cands, mc, samp, v0), mc.ego_state)
            for mode, on in modes.items():
                q = dyn_states(st, e["dist"], e["turn"]) if "dyn" in on else st; q = shift_states(q, o, e["loc"], e["yaw"]) if "map" in on else q
                f.pert, f.parts_on, f.nominal = (e if on else None), on, (st if on else None); r = f.check(q, mc); assert len(r["pdm_score"]) == len(nm)
                rows += [{"token": tok, "plan": n, "mode": mode, "planner": P, "log_name": mc.log_name, "v0": v0, **{k: float(x[j]) for k, x in r.items() if k != "lane_keeping"}} for j, n in enumerate(nm)]
        return rows
    except Exception as x:
        import traceback; return [{"token": tok, "plan": "ERROR", "mode": "ERROR", "err": traceback.format_exc()[-800:]}]

