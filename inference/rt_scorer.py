# --- run-time scorers (inserted into the scoring kernels by build_p26.scorer) ---
import shapely
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import PDMOccupancyMap
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import BBCoordsIndex, EgoAreaIndex, MultiMetricIndex, WeightedMetricIndex
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex

class RTScorer(PDMScorer):
    """Check without the traffic light rule: the recorded light states of the next 4 s are not available to a vehicle (log 2026-12-23). The benchmark score keeps the rule."""
    def _calculate_traffic_light_compliance(self): self._multi_metrics[MultiMetricIndex.TRAFFIC_LIGHT_COMPLIANCE] = 1.0

class FastRT(RTScorer):
    """Same rules and results as RTScorer, with bulk geometry queries. check() returns arrays instead of one table per plan."""
    def _calculate_ego_area(self):
        dm = self._drivable_area_map; self._center_inter = None
        def points_in_polygons(points):
            flat = points.reshape(-1, 2); out = np.zeros((len(dm._geometries), len(flat)), dtype=bool); i, j = dm._str_tree.query(shapely.points(flat), predicate="within"); out[j, i] = True
            out = out.reshape((len(dm._geometries),) + points.shape[:-1]); k = dm.get_indices_of_map_type([SemanticMapLayer.INTERSECTION]); self._center_inter = out[k][..., BBCoordsIndex.CENTER].any(0); return out
        dm.points_in_polygons = points_in_polygons
        try: super()._calculate_ego_area()
        finally: del dm.points_in_polygons
    def _calculate_driving_direction_compliance(self):
        c = self._ego_coords[:, :, BBCoordsIndex.CENTER]; p = np.zeros(c.shape[:2]); p[:, 1:] = np.linalg.norm(c[:, 1:] - c[:, :-1], axis=-1)
        p[~self._ego_areas[:, :, EgoAreaIndex.ONCOMING_TRAFFIC] | self._center_inter] = 0.0; h = int(self._config.driving_direction_horizon / self.proposal_sampling.interval_length)
        m = np.stack([p[:, max(0, t - h): t + 1].sum(axis=-1) for t in range(p.shape[1])], -1).max(axis=-1)
        self._multi_metrics[MultiMetricIndex.DRIVING_DIRECTION] = np.where(m < self._config.driving_direction_compliance_threshold, 1.0, np.where(m < self._config.driving_direction_violation_threshold, 0.5, 0.0))
    def _calculate_lane_keeping(self):
        need = int(np.ceil(self._config.lane_keeping_horizon_window / self.proposal_sampling.interval_length)); far = shapely.distance(shapely.points(self._ego_coords[:, :, BBCoordsIndex.CENTER]), self._centerline.linestring) > self._config.lane_keeping_deviation_limit
        s = np.ones(self._num_proposals)
        for i in range(self._num_proposals):
            run = 0
            for f in far[i][~self._center_inter[i]]:              # points in intersections neither add to nor reset the run
                run = run + 1 if f else 0
                if run >= need: s[i] = 0.0; break
        self._weighted_metrics[WeightedMetricIndex.LANE_KEEPING] = s
    def check(self, states, mc, keep=None):
        ego = mc.ego_state.car_footprint.oriented_box.geometry; allo = list(mc.current_tracked_objects[0].tracked_objects.tracked_objects); poly = np.array([o.box.geometry for o in allo], dtype=object)
        ok = ~shapely.intersects(poly, ego) if len(allo) else np.zeros(0, bool)
        if keep is not None: ok &= np.array([o.track_token in keep for o in allo], bool)
        cur = [o for o, k in zip(allo, ok) if k]; T = states.shape[1] - 1; dt = self.proposal_sampling.interval_length; tok = [o.track_token for o in cur]
        maps = [PDMOccupancyMap([o.track_token for o in allo], poly)]
        if cur:
            xy = np.stack([shapely.get_coordinates(p) for p in poly[ok]]); v = np.array([[o.velocity.x, o.velocity.y] if isinstance(o, Agent) else [0.0, 0.0] for o in cur])
            fut = shapely.polygons(xy[None] + (np.arange(1, T + 1) * dt)[:, None, None, None] * v[None, :, None, :]); maps += [PDMOccupancyMap(tok, fut[k]) for k in range(T)]
        else: maps += [PDMOccupancyMap([], np.array([], dtype=object)) for _ in range(T)]
        ob = mc.observation; ob._occupancy_maps = maps; ob._collided_track_ids = []; ob._initialized = True; u = {}
        for o in allo: u.setdefault(o.track_token, o)
        ob._unique_objects = u
        self._reset(states, ob, mc.centerline, mc.route_lane_ids, mc.drivable_area_map, mc.past_human_trajectory); self._calculate_ego_area(); self._calculate_no_at_fault_collision(); self._calculate_drivable_area_compliance()
        self._calculate_traffic_light_compliance(); self._calculate_driving_direction_compliance(); self._calculate_progress(); self._calculate_ttc(); self._calculate_lane_keeping(); self._calculate_history_comfort(); s = self._aggregate_pdm_scores()
        M, Wm = self._multi_metrics, self._weighted_metrics
        return {"no_at_fault_collisions": M[MultiMetricIndex.NO_COLLISION], "drivable_area_compliance": M[MultiMetricIndex.DRIVABLE_AREA], "driving_direction_compliance": M[MultiMetricIndex.DRIVING_DIRECTION], "ego_progress": Wm[WeightedMetricIndex.PROGRESS],
                "time_to_collision_within_bound": Wm[WeightedMetricIndex.TTC], "lane_keeping": Wm[WeightedMetricIndex.LANE_KEEPING], "history_comfort": Wm[WeightedMetricIndex.HISTORY_COMFORT], "pdm_score": s}

def compare_fast(jobs):
    """Exact check against the fast check on the same plans; every timed call starts from a freshly loaded scene. Writes one row per plan and one row per decision."""
    rows, times = [], []; samp = G["sim"].proposal_sampling
    for n_job, (tok, per, _) in enumerate(jobs):
        for P, (chosen, cands) in per.items():
            for mode in ("rt_cv", "rt_cv_perc"):
                res = {}
                for kind in (("exact", "fast") if n_job % 2 else ("fast", "exact")):
                    mc = G["loader"].get_from_token(tok); v0 = float(mc.ego_state.dynamic_car_state.rear_axle_velocity_2d.x); keep = detected(tok, mc) if mode == "rt_cv_perc" else None
                    t0 = time.perf_counter(); pl = [Trajectory(chosen, TS)] + [Trajectory(c, TS) for c in cands] + [Trajectory(brake_along(chosen, v0), TS), Trajectory(brake_along(rel_poses_of_global(mc.trajectory, mc), v0), TS)]
                    ar = np.stack([get_trajectory_as_array(mc.trajectory, samp, mc.ego_state.time_point)] + [get_trajectory_as_array(transform_trajectory(p, mc.ego_state), samp, mc.ego_state.time_point) for p in pl])
                    t1 = time.perf_counter(); st = G["sim"].simulate_proposals(ar, mc.ego_state); t2 = time.perf_counter()
                    if kind == "fast": res[kind] = G["fast"].check(st, mc, keep)
                    else:
                        G["cv"].keep_tokens = keep; q = G["rt"].score_proposals(st, mc.observation, mc.centerline, mc.route_lane_ids, mc.drivable_area_map, mc.map_parameters, G["cv"].simulate_environment(st[1], mc), mc.past_human_trajectory); G["cv"].keep_tokens = None
                    t3 = time.perf_counter()
                    if kind == "exact": z = [row_of(x) for x in q]; res[kind] = {k: np.array([y[k] for y in z]) for k in z[0] if z[0][k] is not None}
                    times.append(dict(token=tok, planner=P, mode=mode, kind=kind, n_objects=len(mc.current_tracked_objects[0].tracked_objects.tracked_objects), t_prep=t1 - t0, t_sim=t2 - t1, t_check=t3 - t2))
                for k, x in res["fast"].items(): rows.append(dict(token=tok, planner=P, mode=mode, metric=k, n=len(x), n_different=int((np.abs(x - res["exact"][k]) > 1e-9).sum()), max_diff=float(np.abs(x - res["exact"][k]).max())))
    pd.DataFrame(rows).to_csv(os.environ["OUT_CSV"].replace(".csv", "_equality.csv"), index=False); pd.DataFrame(times).to_csv(os.environ["OUT_CSV"], index=False); r = pd.DataFrame(rows)
    print("RESULT_JSON " + json.dumps({"decisions": len(times) // 2, "plans_compared": int(r[r.metric == "pdm_score"].n.sum()), "different_values": int(r.n_different.sum())}))

def _roundtrip(p, L):
    """Rear axle -> centre -> rear axle, as nuPlan stores every pose (keeps the rounding of the original code)."""
    c, s_ = np.cos(p[..., 2]), np.sin(p[..., 2]); q = p.copy(); q[..., 0] = (p[..., 0] + L * c) + -L * c; q[..., 1] = (p[..., 1] + L * s_) + -L * s_; return q

def _sample(x, lin, ang, t, L):
    """Linear interpolation of positions and unwrapped headings; same interpolator as nuPlan's InterpolatedTrajectory."""
    from scipy.interpolate import interp1d
    from nuplan.common.geometry.compute import principal_value
    return _roundtrip(np.concatenate([interp1d(x, lin, axis=0)(t), principal_value(interp1d(x, np.unwrap(ang, axis=0), axis=0)(t))[..., None]], -1), L)

def _times(sampling, start_s, lo, hi):
    ts = np.arange(0.0, sampling.time_horizon + sampling.interval_length, sampling.interval_length); ts += start_s; return np.clip([int(x * 1e6) for x in ts], lo, hi)

def fast_states(chosen, cands, mc, samp, v0):
    """All plans of one decision as one state array (PDM-Closed, chosen, candidates, two braking plans). Replaces the conversion of every pose into nuPlan objects."""
    from nuplan.planning.simulation.planner.ml_planner.transform_utils import _get_fixed_timesteps
    ego = mc.ego_state; ra = ego.rear_axle; L = ego.car_footprint.vehicle_parameters.rear_axle_to_center; tp = ego.time_point.time_s; tr = mc.trajectory; kn = tr.get_sampled_trajectory()
    kx = [k.time_us for k in kn]; kp = np.array([[k.rear_axle.x, k.rear_axle.y, k.rear_axle.heading] for k in kn], dtype=np.float64); at = lambda sm: _sample(kx, kp[:, :2], kp[:, 2], _times(sm, tp, kx[0], kx[-1]), L)
    g = at(TS)[1:]; c, s_ = np.cos(-ra.heading), np.sin(-ra.heading); dx, dy = g[:, 0] - ra.x, g[:, 1] - ra.y; rel = np.stack([c * dx - s_ * dy, s_ * dx + c * dy, np.unwrap(g[:, 2] - ra.heading)], 1)
    P = np.stack([np.asarray(x, dtype=np.float64) for x in [chosen, *cands, brake_along(chosen, v0), brake_along(rel, v0)]]); ch, sh = np.cos(P[..., 2]), np.sin(P[..., 2]); M = np.zeros(P.shape[:2] + (3, 3))
    M[..., 0, 0] = ch; M[..., 0, 1] = -sh; M[..., 0, 2] = P[..., 0]; M[..., 1, 0] = sh; M[..., 1, 1] = ch; M[..., 1, 2] = P[..., 1]; M[..., 2, 2] = 1.0
    O = np.array([[np.cos(ra.heading), -np.sin(ra.heading), ra.x], [np.sin(ra.heading), np.cos(ra.heading), ra.y], [0, 0, 1]]); A = O @ M; pose = _roundtrip(np.stack([A[..., 0, 2], A[..., 1, 2], np.arctan2(A[..., 1, 0], A[..., 0, 0])], -1), L)
    x = [ego.time_us] + [int(t * 1e6) for t in _get_fixed_timesteps(ego, TS.time_horizon, TS.interval_length)]; full = np.concatenate([np.broadcast_to([ra.x, ra.y, ra.heading], (len(P), 1, 3)), pose], 1).transpose(1, 0, 2)
    q = _sample(x, full[..., :2], full[..., 2], _times(samp, tp, x[0], x[-1]), L).transpose(1, 0, 2); st = np.zeros((len(P) + 1, q.shape[1], 11)); st[0, :, :3] = at(samp); st[1:, :, :3] = q; return st

class FastRT2(FastRT):
    """Same rules and results as RTScorer. All pairs of plan and object are handled in arrays; geometry objects are built only for pairs that are close enough to touch."""
    def _calculate_ego_area(self):
        dm = self._drivable_area_map; E = self._ego_coords; f = E.reshape(-1, 2); G_ = dm._geometries; ty = dm._map_types; b = getattr(dm, "_bounds", None)
        if b is None: b = dm._bounds = shapely.bounds(np.asarray(G_, dtype=object)).reshape(-1, 4)
        lo, hi = f.min(0), f.max(0); cand = np.nonzero((b[:, 0] <= hi[0]) & (b[:, 2] >= lo[0]) & (b[:, 1] <= hi[1]) & (b[:, 3] >= lo[1]))[0]; idx, ins = [], []
        for j in cand:
            ii = np.nonzero((f[:, 0] >= b[j, 0]) & (f[:, 0] <= b[j, 2]) & (f[:, 1] >= b[j, 1]) & (f[:, 1] <= b[j, 3]))[0]
            if len(ii) == 0: continue
            h = shapely.contains_xy(G_[j], f[ii, 0], f[ii, 1])
            if h.any(): o = np.zeros(len(f), bool); o[ii] = h; idx.append(j); ins.append(o.reshape(E.shape[:-1]))
        S = SemanticMapLayer; z = np.zeros((0,) + E.shape[:-1], bool); pick = lambda ok: np.stack([o for j, o in zip(idx, ins) if ok(j)]) if any(ok(j) for j in idx) else z; route = set(self._route_lane_ids)
        lane = pick(lambda j: ty[j] in (S.LANE, S.LANE_CONNECTOR)); area = pick(lambda j: ty[j] in (S.ROADBLOCK, S.INTERSECTION, S.DRIVABLE_AREA, S.CARPARK_AREA)); onr = pick(lambda j: ty[j] in (S.LANE, S.LANE_CONNECTOR) and dm.tokens[j] in route)
        n = lane[..., :-1].sum(-1); C = BBCoordsIndex.CENTER; self._center_inter = pick(lambda j: ty[j] == S.INTERSECTION)[..., C].any(0)
        self._ego_areas[..., EgoAreaIndex.MULTIPLE_LANES] = ((n > 0).sum(0) > 1) & (n != 4).all(0); self._ego_areas[..., EgoAreaIndex.NON_DRIVABLE_AREA] = area[..., :-1].any(0).sum(-1) < 4; self._ego_areas[..., EgoAreaIndex.ONCOMING_TRAFFIC] = ~onr[..., C].any(0)
    def _calculate_progress(self):
        a = shapely.line_locate_point(self._centerline.linestring, shapely.points(self._ego_coords[:, [0, -1], BBCoordsIndex.CENTER])); self._progress_raw = np.clip(a[:, 1] - a[:, 0], a_min=0, a_max=None)
    def _objects(self, mc, keep):
        from nuplan.planning.simulation.observation.idm.utils import is_track_stopped
        from nuplan.common.actor_state.tracked_objects_types import AGENT_TYPES
        o = list(mc.current_tracked_objects[0].tracked_objects.tracked_objects); n = len(o); poly = np.array([x.box.geometry for x in o], dtype=object); ok = ~shapely.intersects(poly, mc.ego_state.car_footprint.oriented_box.geometry) if n else np.zeros(0, bool)
        if keep is not None: ok &= np.array([x.track_token in keep for x in o], bool)
        ids, first = {}, []; tid = np.zeros(n, int)
        for k, x in enumerate(o):
            if x.track_token not in ids: ids[x.track_token] = len(ids); first.append(k)
            tid[k] = ids[x.track_token]
        u = [o[k] for k in first]; xy = np.stack([shapely.get_coordinates(p) for p in poly]) if n else np.zeros((0, 5, 2)); v = np.array([[x.velocity.x, x.velocity.y] if isinstance(x, Agent) else [0.0, 0.0] for x in o]).reshape(n, 2); mid = xy[:, :4].mean(1)
        last_all, last_ok = np.zeros(len(u), int), np.zeros(len(u), int)
        for k in range(n):
            last_all[tid[k]] = k
            if ok[k]: last_ok[tid[k]] = k
        self._ob = dict(n=n, ok=ok, tid=tid, nid=len(u), xy=xy, v=v, mid=mid, rad=np.linalg.norm(xy - mid[:, None], axis=-1).max(1) if n else np.zeros(0), stopped=np.array([is_track_stopped(x) for x in u], bool), agent=np.array([x.tracked_object_type in AGENT_TYPES for x in u], bool), last_all=last_all, last_ok=last_ok)
    def _close(self, centre, reach, t):
        """Indices (plan, step, object) of pairs whose centres are close enough for contact. centre: plans x steps x 2; t: time index of every step."""
        B = self._ob; dt = self.proposal_sampling.interval_length; oc = B["mid"][None] + (t * dt)[:, None, None] * B["v"][None]; d = centre[:, :, None] - oc[None]; near = d[..., 0] ** 2 + d[..., 1] ** 2 <= (reach + B["rad"] + 0.05) ** 2; near &= (t == 0)[None, :, None] | B["ok"][None, None]; return np.nonzero(near)
    def _polys(self, k, t):
        return shapely.polygons(self._ob["xy"][k] + (t * self.proposal_sampling.interval_length)[:, None, None] * self._ob["v"][k][:, None])
    def _angle(self, p, t, k, tk):
        c = shapely.centroid(self._polys(k, tk)); a = np.stack([shapely.get_x(c), shapely.get_y(c)], -1) - self._states[p, t, :2]; h = self._states[p, t, StateIndex.HEADING]
        with np.errstate(invalid="ignore", divide="ignore"): a = a / np.linalg.norm(a, axis=-1, keepdims=True); return np.arccos(np.cos(h) * a[:, 0] + np.sin(h) * a[:, 1])
    def _first_other(self, p, i, order, hit):
        """True for every hit that comes before the first non-hit of the same plan and object (later contacts of that object are ignored by the rule)."""
        m = np.full((self._num_proposals, self._ob["nid"]), np.inf); np.minimum.at(m, (p[~hit], i[~hit]), order[~hit]); return hit & (order < m[p, i])
    def _calculate_no_at_fault_collision(self):
        B = self._ob; s = np.ones(self._num_proposals); self._multi_metrics[MultiMetricIndex.NO_COLLISION] = s
        if B["n"] == 0: return
        T = np.arange(self._ego_coords.shape[1]); C = self._ego_coords[:, :, BBCoordsIndex.CENTER]; self._reach = np.linalg.norm(self._ego_coords[0, 0, 0] - C[0, 0]); p, t, k = self._close(C, self._reach, T)
        x = shapely.intersects(self._ego_polygons[p, t], self._polys(k, t)); p, t, k = p[x], t[x], k[x]
        if len(p) == 0: return
        i = B["tid"][k]; g = np.where(t == 0, B["last_all"][i], B["last_ok"][i]); st = self._states[p, t]; ego_stop = np.hypot(st[:, StateIndex.VELOCITY_X], st[:, StateIndex.VELOCITY_Y]) <= 5e-02; behind = self._angle(p, t, g, t) > np.deg2rad(150)
        front = shapely.intersects(shapely.linestrings(self._ego_coords[p, t][:, [BBCoordsIndex.FRONT_LEFT, BBCoordsIndex.FRONT_RIGHT]]), self._polys(g, t)); area = self._ego_areas[p, t, EgoAreaIndex.MULTIPLE_LANES] | self._ego_areas[p, t, EgoAreaIndex.NON_DRIVABLE_AREA]
        fault = self._first_other(p, i, t, ~ego_stop & (B["stopped"][i] | (~behind & (front | area)))); np.minimum.at(s, p[fault], np.where(B["agent"][i[fault]], 0.0, 0.5)); self._multi_metrics[MultiMetricIndex.NO_COLLISION] = s
    def _calculate_ttc(self):
        B = self._ob; s = np.ones(self._num_proposals); self._weighted_metrics[WeightedMetricIndex.TTC] = s
        if B["n"] == 0: return
        F = np.arange(0, int(self._config.future_collision_horizon_window * 10), 3); nt = self.proposal_sampling.num_poses - F.max() + 1; S = self._states[:, :nt]; sp = np.hypot(S[..., StateIndex.VELOCITY_X], S[..., StateIndex.VELOCITY_Y]); h = S[..., StateIndex.HEADING]
        dxy = np.stack([np.cos(h) * sp, np.sin(h) * sp], -1); dl = np.array([float(x) * self.proposal_sampling.interval_length for x in F]); C = self._ego_coords[:, :nt, None, BBCoordsIndex.CENTER] + dxy[:, :, None] * dl[None, None, :, None]; tk = (np.arange(nt)[:, None] + F[None]).reshape(-1)
        p, q, k = self._close(C.reshape(len(C), -1, 2), self._reach, tk); t, f = q // len(F), q % len(F); m = ~(sp[p, t] < self._config.stopped_speed_threshold); p, q, k, t, f = p[m], q[m], k[m], t[m], f[m]
        if len(p) == 0: return
        ce = self._ego_coords[p, t].copy(); ce[:, BBCoordsIndex.CENTER] = ce[:, BBCoordsIndex.FRONT_LEFT]; x = shapely.intersects(shapely.polygons(ce + dxy[p, t][:, None] * dl[f][:, None, None]), self._polys(k, tk[q])); p, q, k, t = p[x], q[x], k[x], t[x]
        if len(p) == 0: return
        i = B["tid"][k]; now = tk[q]; g = np.where(now == 0, B["last_all"][i], B["last_ok"][i]); ang = self._angle(p, t, g, now); area = self._ego_areas[p, t, EgoAreaIndex.MULTIPLE_LANES] | self._ego_areas[p, t, EgoAreaIndex.NON_DRIVABLE_AREA]
        dm = self._drivable_area_map; ra = self._states[p, t, :2]
        for j in dm.get_indices_of_map_type([SemanticMapLayer.INTERSECTION]): area = area | shapely.contains_xy(dm._geometries[j], ra[:, 0], ra[:, 1])
        hit = (ang < np.deg2rad(30)) | (area & ~(ang > np.deg2rad(150))); s[p[self._first_other(p, i, q, hit)]] = 0.0; self._weighted_metrics[WeightedMetricIndex.TTC] = s
    def check(self, states, mc, keep=None):
        c = time.perf_counter; t = [c()]; self._objects(mc, keep); self._reset(states, None, mc.centerline, mc.route_lane_ids, mc.drivable_area_map, mc.past_human_trajectory); t.append(c()); self._calculate_ego_area(); t.append(c()); self._calculate_no_at_fault_collision(); t.append(c())
        self._calculate_ttc(); t.append(c()); self._calculate_drivable_area_compliance(); self._calculate_traffic_light_compliance(); self._calculate_driving_direction_compliance(); self._calculate_progress(); self._calculate_lane_keeping(); t.append(c()); self._calculate_history_comfort(); s = self._aggregate_pdm_scores(); t.append(c())
        self.parts = dict(zip(["p_objects", "p_area", "p_collision", "p_ttc", "p_lane", "p_comfort"], np.diff(t))); M, Wm = self._multi_metrics, self._weighted_metrics
        return {"no_at_fault_collisions": M[MultiMetricIndex.NO_COLLISION], "drivable_area_compliance": M[MultiMetricIndex.DRIVABLE_AREA], "driving_direction_compliance": M[MultiMetricIndex.DRIVING_DIRECTION], "ego_progress": Wm[WeightedMetricIndex.PROGRESS],
                "time_to_collision_within_bound": Wm[WeightedMetricIndex.TTC], "lane_keeping": Wm[WeightedMetricIndex.LANE_KEEPING], "history_comfort": Wm[WeightedMetricIndex.HISTORY_COMFORT], "pdm_score": s}

def prepare_map(dm):
    """Work on the static map that a vehicle does once when the map is loaded: bounding boxes and the search index of every polygon. It uses no information about the scene."""
    G_ = np.asarray(dm._geometries, dtype=object); b = dm._bounds = shapely.bounds(G_).reshape(-1, 4); shapely.prepare(G_)
    for g, q in zip(G_, b): shapely.contains_xy(g, (q[0] + q[2]) / 2, (q[1] + q[3]) / 2)      # the index is built by the first query

def compare_fast2(jobs):
    """Exact check against the array version (states and check). Every timed call starts from a freshly loaded scene; the order of the two versions alternates."""
    rows, times = [], []; samp = G["sim"].proposal_sampling; G["fast"].__class__ = FastRT2
    for n_job, (tok, per, _) in enumerate(jobs):
        for P, (chosen, cands) in per.items():
            for mode in ("rt_cv", "rt_cv_perc"):
                res = {}; sts = {}
                for kind in (("exact", "fast2") if n_job % 2 else ("fast2", "exact")):
                    mc = G["loader"].get_from_token(tok); v0 = float(mc.ego_state.dynamic_car_state.rear_axle_velocity_2d.x); tk = time.perf_counter(); tm = 0.0
                    if kind == "fast2" and os.environ.get("PREPARE_MAP") == "1": prepare_map(mc.drivable_area_map); tm = time.perf_counter() - tk; tk = time.perf_counter()
                    keep = detected(tok, mc) if mode == "rt_cv_perc" else None; t0 = time.perf_counter()
                    if kind == "fast2": ar = fast_states(chosen, cands, mc, samp, v0)
                    else:
                        pl = [Trajectory(chosen, TS)] + [Trajectory(c, TS) for c in cands] + [Trajectory(brake_along(chosen, v0), TS), Trajectory(brake_along(rel_poses_of_global(mc.trajectory, mc), v0), TS)]
                        ar = np.stack([get_trajectory_as_array(mc.trajectory, samp, mc.ego_state.time_point)] + [get_trajectory_as_array(transform_trajectory(p, mc.ego_state), samp, mc.ego_state.time_point) for p in pl])
                    t1 = time.perf_counter(); st = G["sim"].simulate_proposals(ar, mc.ego_state); t2 = time.perf_counter(); sts[kind] = st
                    if kind == "fast2": res[kind] = G["fast"].check(st, mc, keep)
                    else:
                        G["cv"].keep_tokens = keep; q = G["rt"].score_proposals(st, mc.observation, mc.centerline, mc.route_lane_ids, mc.drivable_area_map, mc.map_parameters, G["cv"].simulate_environment(st[1], mc), mc.past_human_trajectory); G["cv"].keep_tokens = None
                    t3 = time.perf_counter()
                    if kind == "exact": z = [row_of(x) for x in q]; res[kind] = {k: np.array([y[k] for y in z]) for k in z[0] if z[0][k] is not None}
                    times.append(dict(token=tok, planner=P, mode=mode, kind=kind, n_objects=len(mc.current_tracked_objects[0].tracked_objects.tracked_objects), t_map=tm, t_match=t0 - tk, t_prep=t1 - t0, t_sim=t2 - t1, t_check=t3 - t2, **(G["fast"].parts if kind == "fast2" else {})))
                sd = float(np.abs(sts["fast2"] - sts["exact"]).max())
                for k, x in res["fast2"].items(): rows.append(dict(token=tok, planner=P, mode=mode, metric=k, n=len(x), n_different=int((~(np.abs(x - res["exact"][k]) <= 1e-9)).sum()), max_diff=float(np.abs(x - res["exact"][k]).max()), state_diff=sd))
    pd.DataFrame(rows).to_csv(os.environ["OUT_CSV"].replace(".csv", "_equality.csv"), index=False); pd.DataFrame(times).to_csv(os.environ["OUT_CSV"], index=False); r = pd.DataFrame(rows)
    print("RESULT_JSON " + json.dumps({"decisions": len(times) // 2, "plans_compared": int(r[r.metric == "pdm_score"].n.sum()), "different_values": int(r.n_different.sum()), "max_state_diff": float(r.state_diff.max())}))

def compare_fast3(jobs):
    """As compare_fast2 with two runs of the array version: \"fast2\" with the default garbage collection of Python (every pause inside the timed part is recorded) and \"fast2gc\" with collection only after the decision. The time of that collection (t_gc) belongs to the decision."""
    import gc; pause = [0.0, 0.0]
    def cb(ph, info): pause[0 if ph == "start" else 1] = time.perf_counter() if ph == "start" else pause[1] + time.perf_counter() - pause[0]
    gc.callbacks.append(cb); ORD = [("exact", "fast2", "fast2gc"), ("fast2gc", "exact", "fast2"), ("fast2", "fast2gc", "exact")]
    rows, times = [], []; samp = G["sim"].proposal_sampling; G["fast"].__class__ = FastRT2
    for n_job, (tok, per, _) in enumerate(jobs):
        for P, (chosen, cands) in per.items():
            for mode in ("rt_cv", "rt_cv_perc"):
                res = {}; sts = {}
                for kind in ORD[n_job % 3]:
                    mc = G["loader"].get_from_token(tok); v0 = float(mc.ego_state.dynamic_car_state.rear_axle_velocity_2d.x); tk = time.perf_counter(); tm = 0.0
                    fast = kind != "exact"
                    if fast: prepare_map(mc.drivable_area_map); tm = time.perf_counter() - tk; tk = time.perf_counter()
                    t_gc = 0.0
                    if kind == "fast2gc": gc.collect(); gc.freeze(); gc.disable()
                    pause[1] = 0.0; tk = time.perf_counter(); keep = detected(tok, mc) if mode == "rt_cv_perc" else None; t0 = time.perf_counter()
                    if fast: ar = fast_states(chosen, cands, mc, samp, v0)
                    else:
                        pl = [Trajectory(chosen, TS)] + [Trajectory(c, TS) for c in cands] + [Trajectory(brake_along(chosen, v0), TS), Trajectory(brake_along(rel_poses_of_global(mc.trajectory, mc), v0), TS)]
                        ar = np.stack([get_trajectory_as_array(mc.trajectory, samp, mc.ego_state.time_point)] + [get_trajectory_as_array(transform_trajectory(p, mc.ego_state), samp, mc.ego_state.time_point) for p in pl])
                    t1 = time.perf_counter(); st = G["sim"].simulate_proposals(ar, mc.ego_state); t2 = time.perf_counter(); sts[kind] = st
                    if fast: res[kind] = G["fast"].check(st, mc, keep)
                    else:
                        G["cv"].keep_tokens = keep; q = G["rt"].score_proposals(st, mc.observation, mc.centerline, mc.route_lane_ids, mc.drivable_area_map, mc.map_parameters, G["cv"].simulate_environment(st[1], mc), mc.past_human_trajectory); G["cv"].keep_tokens = None
                    t3 = time.perf_counter(); inside = pause[1]
                    if kind == "fast2gc": gc.collect(); t_gc = time.perf_counter() - t3; gc.enable(); gc.unfreeze()
                    if kind == "exact": z = [row_of(x) for x in q]; res[kind] = {k: np.array([y[k] for y in z]) for k in z[0] if z[0][k] is not None}
                    times.append(dict(token=tok, planner=P, mode=mode, kind=kind, n_objects=len(mc.current_tracked_objects[0].tracked_objects.tracked_objects), t_map=tm, t_match=t0 - tk, t_prep=t1 - t0, t_sim=t2 - t1, t_check=t3 - t2, t_gc=t_gc, t_pause=inside, **(G["fast"].parts if fast else {})))
                for F_ in ("fast2", "fast2gc"):
                    sd = float(np.abs(sts[F_] - sts["exact"]).max())
                    for k, x in res[F_].items(): rows.append(dict(kind=F_, token=tok, planner=P, mode=mode, metric=k, n=len(x), n_different=int((~(np.abs(x - res["exact"][k]) <= 1e-9)).sum()), max_diff=float(np.abs(x - res["exact"][k]).max()), state_diff=sd))
    pd.DataFrame(rows).to_csv(os.environ["OUT_CSV"].replace(".csv", "_equality.csv"), index=False); pd.DataFrame(times).to_csv(os.environ["OUT_CSV"], index=False); r = pd.DataFrame(rows)
    print("RESULT_JSON " + json.dumps({"decisions": len(times) // 3, "plans_compared": int(r[r.metric == "pdm_score"].n.sum()), "different_values": int(r.n_different.sum()), "max_state_diff": float(r.state_diff.max())}))
