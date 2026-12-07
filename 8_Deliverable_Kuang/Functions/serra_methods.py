"""Serra's CWAM weather exclusion, capsule separation and Active Corner check for the v18 model.

Ported from 3_MILP_Serra:
  - load_weather_frames and add_weather_constraints from milp_multiple_Debug.py,
  - the capsule separation branches from milp_multiple_Debug_SI.py (helpers in
    Functions/capsule_geometry_si.py),
  - the Active Corner segment check from 2.2_Active Corner Method/run_acm_two_aircraft.py.
Differences from her scripts: positions are east/north metres around DTW instead
of degrees, each flight has its own time grid, and holds are covered.
"""

import contextlib
import io
import math
import sys
from datetime import timedelta, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp
from sympy import Interval, Point, Polygon

from Functions.capsule_geometry_si import add_capsule, build_segment
from Functions.free_holding import overlapping_intervals, position_at
from Functions.utilities import _latlon_to_xy

_REPO = Path(__file__).resolve().parents[2]
sys.path.append(str(_REPO / "5_Weather"))                # cwam_weather.py
sys.path.append(str(_REPO / "automatic-safety-proofs"))  # Active Corners library
from safe_region_utils import compute_unsafe_cond


###########
# WEATHER #
###########

def utc_naive(value):
    """Naive flight timestamps are assumed UTC, as in CWAM."""
    if value.tzinfo is not None:
        return value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def load_weather_frames(start, end, *, apt_code="DTW", step_minutes=5,
                        cwam_options=None, runner=None, return_tracon=False):
    """Call CWAM across UTC dates; return (time, blocked rectangles) frames.

    Copied unchanged from milp_multiple_Debug.py.
    Rectangles are (min_lat, max_lat, min_lon, max_lon). A cell blocked at
    ANY evaluated flight level is blocked horizontally at every altitude.
    Missing snapshots/levels raise rather than silently permitting flight.
    With return_tracon=True, also return the CWAM TRACON exterior (lon, lat).
    """
    if runner is None:
        from cwam_weather import run_cwam
        runner = run_cwam
    if not isinstance(step_minutes, int) or not 0 < step_minutes <= 60 or 60 % step_minutes:
        raise ValueError("step_minutes must be a positive integer divisor of 60")
    start, end = utc_naive(start), utc_naive(end)
    if end < start:
        raise ValueError("Weather end precedes start")
    step = timedelta(minutes=step_minutes)
    first = start.replace(minute=start.minute // step_minutes * step_minutes,
                          second=0, microsecond=0)
    stamps = []
    stamp = first
    while stamp <= end:
        stamps.append(stamp)
        stamp += step

    options = dict(cwam_options or {})
    frames = []
    tracon_polygon = None
    for day in sorted({stamp.date() for stamp in stamps}):
        daily = [stamp for stamp in stamps if stamp.date() == day]
        result = runner(date=day.isoformat(), start_time=daily[0].strftime("%H:%M"),
                        end_time=daily[-1].strftime("%H:%M"), apt_code=apt_code,
                        step_minutes=step_minutes, return_data=True, **options)
        if return_tracon and tracon_polygon is None:
            # Use the same STAR-hull boundary that defines CWAM's weather ROI.
            tracon_polygon = tuple(result["roi"]["tracon"].exterior.coords)
        levels = result["flight_levels"]
        if not levels:
            raise ValueError("CWAM returned no flight levels")
        for stamp in daily:
            blocked = set()
            for level in levels:
                df = result["data"].get((stamp, level))
                if df is None or df.empty:
                    raise ValueError(f"Missing CWAM weather for {stamp} UTC / {level}")
                columns = ["infeasible", "min_lat", "max_lat", "min_lon", "max_lon"]
                for flag, *bounds in df[columns].itertuples(index=False, name=None):
                    # run_cwam returns boolean flags in memory, not CSV strings.
                    if flag not in (True, False):
                        raise ValueError(f"Invalid CWAM infeasible flag: {flag!r}")
                    if not flag:
                        continue
                    bounds = tuple(float(v) for v in bounds)
                    lo_lat, hi_lat, lo_lon, hi_lon = bounds
                    if (not all(math.isfinite(v) for v in bounds)
                            or not -90 <= lo_lat < hi_lat <= 90
                            or not -180 <= lo_lon < hi_lon <= 180):
                        raise ValueError(f"Invalid CWAM rectangle: {bounds}")
                    blocked.add(bounds)
            frames.append((stamp, tuple(sorted(blocked))))
    return (frames, tracon_polygon) if return_tracon else frames


def project_weather_frames(frames, lat0, lon0):
    """Replace each blocked lat/lon rectangle by the east/north box (metres) enclosing its four corners."""
    boxes = {}
    for _, rectangles in frames:
        for rectangle in rectangles:
            if rectangle not in boxes:
                min_lat, max_lat, min_lon, max_lon = rectangle
                east, north = _latlon_to_xy([min_lat, min_lat, max_lat, max_lat],
                                            [min_lon, max_lon, min_lon, max_lon], lat0, lon0)
                boxes[rectangle] = (float(east.min()), float(north.min()), float(east.max()), float(north.max()))
    return [(stamp, tuple(boxes[rectangle] for rectangle in rectangles)) for stamp, rectangles in frames]


def weather_box_windows(frames, reference_time, step_minutes=5):
    """List each box once per unbroken run of frames that block it.

    Returns the boxes and their (start, end) windows in seconds after
    reference_time, the form the v18 reports and plots expect.
    """
    step = step_minutes * 60.0
    first = (frames[0][0] - utc_naive(reference_time)).total_seconds()
    runs = {}
    for index, (_, boxes) in enumerate(frames):
        for box in boxes:
            windows = runs.setdefault(box, [])
            if windows and windows[-1][1] == index:
                windows[-1][1] = index + 1
            else:
                windows.append([index, index + 1])
    pairs = [(list(box), (first + start * step, first + end * step))
             for box, windows in runs.items() for start, end in windows]
    return [box for box, _ in pairs], [window for _, window in pairs]


def add_weather_constraints(model, xy, entry_seconds, dt, reference_time, frames, holds, hold_bounds,
                            *, step_minutes=5, epsilon=11.0):
    """Keep each segment portion (and the last waypoint) outside blocked boxes.

    Serra's rule from milp_multiple_Debug.py: weather is held constant until
    the next snapshot. Segments crossing a snapshot boundary are split by
    linear interpolation. Both ends of each portion must lie on the SAME
    exterior side of each box. This is conservative near corners but prevents
    between-waypoint crossings.
    Her separate waypoint check is kept only for the last waypoint: every
    earlier waypoint starts a portion checked against the same snapshot, which
    already keeps it outside, so repeating it would only add binaries.

    xy[i][k] is flight i's (east, north) at its own step k, flown
    entry_seconds[i] + k * dt after reference_time. Added for holding:
    holds[i][k] is 1 when interval k-1 -> k is a hold, and its racetrack
    envelope hold_bounds = (lower, upper) around the anchor must clear the box.
    """
    if not frames or epsilon <= 0:
        raise ValueError("Weather frames and a positive clearance are required")
    step = step_minutes * 60.0
    stamps = [stamp for stamp, _ in frames]
    if any(b - a != timedelta(seconds=step) for a, b in zip(stamps, stamps[1:])):
        raise ValueError("CWAM weather frames must be consecutive")
    first = (stamps[0] - utc_naive(reference_time)).total_seconds()
    lower, upper = hold_bounds

    def frame_index(time_s):
        idx = math.floor((time_s - first) / step)
        if not 0 <= idx < len(frames):
            raise ValueError(f"Weather does not cover {time_s:g} s after the weather start")
        return idx

    count = 0

    def outside(points, boxes, tag, hold=0):
        nonlocal count
        for r, (min_x, min_y, max_x, max_y) in enumerate(boxes):
            side = model.addVars(4, vtype="B", name=f"weather_side_{tag}_{r}")
            model.addConstr(side.sum() >= 1, name=f"weather_outside_{tag}_{r}")
            for p, (x, y) in enumerate(points):
                for s, condition in enumerate((x + upper[0] * hold <= min_x - epsilon,
                                                x + lower[0] * hold >= max_x + epsilon,
                                                y + upper[1] * hold <= min_y - epsilon,
                                                y + lower[1] * hold >= max_y + epsilon)):
                    model.addGenConstrIndicator(side[s], True, condition,
                                                name=f"weather_bound_{tag}_{r}_{p}_{s}")
            count += 1

    for i, entry in enumerate(entry_seconds):
        for k in range(len(xy[i])):
            start = entry + k * dt
            if k == len(xy[i]) - 1:
                outside([xy[i][k]], frames[frame_index(start)][1], f"point_{i}_{k}")
                continue
            finish = start + dt
            frame_index(finish)
            cursor, part = start, 0
            while cursor < finish:
                idx = frame_index(cursor)
                stop = min(finish, first + (idx + 1) * step)
                points = []
                for instant in (cursor, stop):
                    alpha = (instant - start) / dt
                    points.append(((1 - alpha) * xy[i][k][0] + alpha * xy[i][k + 1][0],
                                   (1 - alpha) * xy[i][k][1] + alpha * xy[i][k + 1][1]))
                outside(points, frames[idx][1], f"segment_{i}_{k}_{part}", holds[i][k + 1])
                cursor, part = stop, part + 1
    return count


######################
# CAPSULE SEPARATION #
######################

def _capsule_overlaps(scenario):
    """Yield (a, b, k, j, start, end, tag) for every overlap of two flights' intervals."""
    for a, b in combinations(range(len(scenario["aircraft"])), 2):
        for k, j, start, end in overlapping_intervals(scenario["aircraft"][a], scenario["aircraft"][b], scenario):
            yield a, b, k, j, start, end, f"{a}_{b}_{k}_{j}"


def add_capsule_separation(model, scenario, variables, displacements, max_length, shape="octagon"):
    """Add Serra's active-corner capsule branches on every overlap of two flights' intervals.

    As in milp_multiple_Debug_SI.py, at least one must hold: flight b's point is
    outside the capsule swept by flight a's leg, a's point is outside b's
    capsule, or the two are vertically separated. Her model has one shared time
    grid; here the legs are cut to the time the two intervals overlap, and each
    point is taken at the end of that overlap.
    displacements[i][k] is flight i's (east, north) change over interval k-1 -> k.
    """
    dt = scenario["time_step_seconds"]
    delta, vertical = scenario["horizontal_separation_m"], scenario["vertical_separation_m"]
    segments = [{k: build_segment(model, dx, dy, max_length, f"{i}_{k}") for k, (dx, dy) in steps.items()}
                for i, steps in enumerate(displacements)]
    for a, b, k, j, start, end, tag in _capsule_overlaps(scenario):
        first, second = scenario["aircraft"][a], scenario["aircraft"][b]
        xyz_a, arrived_a = variables[a][:2]
        xyz_b, arrived_b = variables[b][:2]
        near_a, far_a = (position_at(xyz_a, first, k, time_s, dt) for time_s in (start, end))
        near_b, far_b = (position_at(xyz_b, second, j, time_s, dt) for time_s in (start, end))
        branches = model.addVars(4, vtype="B", name=f"capsule_{tag}")
        model.addConstr(branches.sum() + arrived_a[k - 1] + arrived_b[j - 1] >= 1)
        add_capsule(model, segments[a][k], near_a[:2], far_a[:2], far_b[:2], delta,
                    branches[0], f"{tag}_0", shape)
        add_capsule(model, segments[b][j], near_b[:2], far_b[:2], far_a[:2], delta,
                    branches[1], f"{tag}_1", shape)
        model.addConstr((branches[2] == 1) >> (far_a[2] - far_b[2] >= vertical))
        model.addConstr((branches[3] == 1) >> (far_b[2] - far_a[2] >= vertical))


def _waypoint_faces(waypoint, point, shape):
    """Clearance values exactly as add_waypoint builds them (one distance for a circle)."""
    dx, dy = point[0] - waypoint[0], point[1] - waypoint[1]
    if shape == "circle":
        return [math.hypot(dx, dy)]
    faces = [dx, -dx, dy, -dy]
    if shape == "octagon":
        faces += [(dx + dy) / math.sqrt(2), (-dx - dy) / math.sqrt(2),
                  (dx - dy) / math.sqrt(2), (-dx + dy) / math.sqrt(2)]
    return faces


def capsule_warm_start(model, scenario, variables, shape="octagon", eps=1e-3):
    """Give every capsule variable a start value matching the positions' start values.

    The capsule's unit directions are defined by nonconvex equalities that the
    solver rarely satisfies by itself, so it is slow to find a first route. Here
    they are computed directly from a route found before the capsule was added.
    Call after add_capsule_separation. Returns how many overlaps of that route
    break the capsule rule; their choice variables are left for the solver.
    """
    model.update()
    dt, n = scenario["time_step_seconds"], scenario["horizon_intervals"]
    delta, vertical = scenario["horizontal_separation_m"], scenario["vertical_separation_m"]

    def set_start(name, value):
        model.getVarByName(name).Start = value

    routes = [np.array([[axis[k].Start for k in range(n + 1)] for axis in xyz]) for xyz, *_ in variables]
    arrived = [[flags[k].Start for k in range(n + 1)] for _, flags, *_ in variables]
    directions = {}
    for i, route in enumerate(routes):
        for k in range(1, n + 1):
            dx, dy = route[:2, k] - route[:2, k - 1]
            length = math.hypot(dx, dy)
            east, north = (dx / length, dy / length) if length > 0 else (1.0, 0.0)
            directions[i, k] = east, north, length >= eps
            for name, value in (("length", length), ("unit_east", east), ("unit_north", north),
                                ("moves", float(length >= eps))):
                set_start(f"{name}_{i}_{k}", value)

    unmatched = 0
    for a, b, k, j, start, end, tag in _capsule_overlaps(scenario):
        first, second = scenario["aircraft"][a], scenario["aircraft"][b]
        near_a, far_a = (position_at(routes[a], first, k, time_s, dt) for time_s in (start, end))
        near_b, far_b = (position_at(routes[b], second, j, time_s, dt) for time_s in (start, end))
        plans = []
        for branch, ((east, north, moves), near, far, point) in enumerate((
                (directions[a, k], near_a, far_a, far_b), (directions[b, j], near_b, far_b, far_a))):
            perp = east * (point[1] - near[1]) - north * (point[0] - near[0])
            along_far = east * (point[0] - far[0]) + north * (point[1] - far[1])
            along_near = east * (point[0] - near[0]) + north * (point[1] - near[1])
            for name, value in (("perp_m", perp), ("along_far_m", along_far), ("along_near_m", along_near)):
                set_start(f"{name}_{tag}_{branch}", value)
            faces = {"far": _waypoint_faces(far, point, shape), "near": _waypoint_faces(near, point, shape)}
            cleared = {side: next((f for f, value in enumerate(values) if value >= delta), None)
                       for side, values in faces.items()}
            case = (0 if moves and perp >= delta else 1 if moves and perp <= -delta
                    else 2 if along_far >= 0 and cleared["far"] is not None
                    else 3 if along_near <= 0 and cleared["near"] is not None else None)
            plans.append((case, faces, cleared))
        chosen = next((branch for branch, (case, _, _) in enumerate(plans) if case is not None),
                      2 if far_a[2] - far_b[2] >= vertical else 3 if far_b[2] - far_a[2] >= vertical else None)
        if chosen is None and arrived[a][k - 1] + arrived[b][j - 1] < 0.5:
            unmatched += 1
            continue
        for branch in range(4):
            set_start(f"capsule_{tag}[{branch}]", float(branch == chosen))
        for branch, (case, faces, cleared) in enumerate(plans):
            for option in range(4):
                set_start(f"cases_{tag}_{branch}[{option}]", float(branch == chosen and option == case))
            for side, option in (("far", 2), ("near", 3)):
                if shape == "circle":
                    set_start(f"distance_{side}_{tag}_{branch}", faces[side][0])
                    continue
                for face in range(len(faces[side])):
                    set_start(f"faces_{side}_{tag}_{branch}[{face}]",
                              float(branch == chosen and option == case and face == cleared[side]))
    return unmatched


########################
# ACTIVE CORNER METHOD #
########################
# The next four functions are copied unchanged from run_acm_two_aircraft.py.

def rectangle_poly(half_x, half_y):
    """ACM protected zone polygon centered at the moving aircraft."""
    return Polygon(
        Point(-half_x, -half_y),
        Point( half_x, -half_y),
        Point( half_x,  half_y),
        Point(-half_x,  half_y),
    )


def point_inside_box(px, py, half_x, half_y):
    """Degenerate segment check."""
    return abs(px) <= half_x and abs(py) <= half_y


def segment_to_sympy_trajectory(p0, p1, x, y, eps=1e-9):
    """Convert a 2D line segment into the form expected by compute_unsafe_cond.

    Returns:
        trajectory expression, domain, mode

    mode is either:
        "y=f(x)" or "x=f(y)"

    If the segment is vertical, we use x=f(y), because y=f(x) would fail.
    If the segment goes backwards, the domain is still sorted geometrically.
    """
    x0, y0 = map(float, p0)
    x1, y1 = map(float, p1)
    dx = x1 - x0
    dy = y1 - y0

    if abs(dx) < eps and abs(dy) < eps:
        return None, None, "point"

    if abs(dx) >= eps:
        m = dy / dx
        b = y0 - m * x0
        trajectory = sp.Float(m) * x + sp.Float(b)
        domain = Interval(sp.Float(min(x0, x1)), sp.Float(max(x0, x1)))
        return trajectory, domain, "y=f(x)"

    # vertical segment: x = constant as a function of y
    trajectory = sp.Float(x0)
    domain = Interval(sp.Float(min(y0, y1)), sp.Float(max(y0, y1)))
    return trajectory, domain, "x=f(y)"


def acm_check_segment(p0, p1, half_x, half_y, add_notches=True):
    """Run ACM for one 2D relative segment.

    In the relative frame, aircraft 2 is fixed at the origin.
    compute_unsafe_cond returns the set of obstacle locations that would be unsafe
    for the moving relative trajectory. So we check whether (0,0) is unsafe.
    """
    x, y = sp.symbols("x y", real=True)
    poly = rectangle_poly(half_x, half_y)

    traj, domain, mode = segment_to_sympy_trajectory(p0, p1, x, y)

    if mode == "point":
        unsafe = point_inside_box(p0[0], p0[1], half_x, half_y)
        return unsafe, "degenerate-point", None

    unsafe_cond = compute_unsafe_cond(
        x=x,
        y=y,
        poly=poly,
        trajectory=traj,
        domain=domain,
        add_notches=add_notches,
        print_latex=False,
    )

    unsafe_at_origin = unsafe_cond.subs({x: 0, y: 0})
    unsafe_bool = bool(sp.simplify(unsafe_at_origin))
    return unsafe_bool, mode, unsafe_cond


ACM_PLANES = {"lat_lon": (1, 0), "lat_alt": (1, 2), "lon_alt": (0, 2)}  # Axis pairs: 0 east, 1 north, 2 altitude.


def acm_check(scenario, schedules, tolerance=0.01):
    """Run the Active Corner check on every overlap of two flights' straight legs.

    Follows run_acm_multi_aircraft.py: the relative path of each pair is checked
    in three 2D planes, until either flight reaches its STAR, and a 3D conflict
    needs all three planes UNSAFE. Relative positions come straight from the
    model's metres. tolerance (m) keeps a path that only touches the protected
    box from counting as unsafe. A hold is not a straight leg and is marked HOLD.
    Returns (all results, 3D conflicts).
    """
    half = np.array([scenario["horizontal_separation_m"]] * 2 + [scenario["vertical_separation_m"]]) - tolerance
    dt = scenario["time_step_seconds"]
    rows = []
    for a, b in combinations(range(len(schedules)), 2):
        first, second = scenario["aircraft"][a], scenario["aircraft"][b]
        da, db = schedules[a], schedules[b]
        xyz_a, xyz_b = ([data[column].to_numpy() for column in ("f1_x", "f1_y", "f1_z")] for data in (da, db))
        for k, j, start, end in overlapping_intervals(first, second, scenario):
            if da.f1_status.iloc[k - 1] != 1 or db.f1_status.iloc[j - 1] != 1:
                continue
            holding = da.f1_hold.iloc[k] or db.f1_hold.iloc[j]
            p0, p1 = (np.subtract(position_at(xyz_a, first, k, time_s, dt), position_at(xyz_b, second, j, time_s, dt))
                      for time_s in (start, end))
            for plane, axes in ACM_PLANES.items():
                axes = list(axes)
                if holding:
                    status, mode = "HOLD", ""
                else:
                    try:
                        with contextlib.redirect_stdout(io.StringIO()):  # The library prints its working for every segment.
                            unsafe, mode, _ = acm_check_segment(p0[axes], p1[axes], *half[axes])
                        status = "UNSAFE" if unsafe else "SAFE"
                    except Exception as error:
                        status, mode = "ERROR", repr(error)
                rows.append({"aircraft_1": first["acId"], "aircraft_2": second["acId"], "plane": plane,
                             "t_start": start, "t_end": end, "status": status, "mode": mode})
    results = pd.DataFrame(rows, columns=["aircraft_1", "aircraft_2", "plane", "t_start", "t_end", "status", "mode"])
    conflicts = results[results.status == "UNSAFE"].groupby(
        ["aircraft_1", "aircraft_2", "t_start", "t_end"]).filter(lambda group: set(ACM_PLANES) <= set(group.plane))
    return results, conflicts
