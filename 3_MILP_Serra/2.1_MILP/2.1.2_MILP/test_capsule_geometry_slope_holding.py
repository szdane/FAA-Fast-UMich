"""
Tests for the holding-pattern separation in capsule_geometry_slope_holding.py
(used by main_v15_holding.py).

Each check builds a tiny Gurobi model, fixes the positions and the hold /
arrived yes-no values, calls the real add_holding_cube_clearance(), and sees
whether Gurobi finds a solution:
  - solution found  -> the constraint allows that setup;
  - infeasible      -> the constraint blocks it.
The expected answer comes from simple geometry, not from the code being tested.

Groups:
  1. Sizes        - box sizes, and that a lap never gets farther than L
                    from where it started.
  2. Single cube  - one aircraft holds; another aircraft's waypoint.
  3. Double cube  - both aircraft hold during the same step.
  4. Legs         - another aircraft's whole leg (both ends) must clear the
                    box, not just its waypoint.

Run: python3 test_capsule_geometry_slope_holding.py   (exit code 1 on failure)
"""
import math
from gurobipy import Model, GRB, Env

from capsule_geometry_slope_holding import (
    racetrack_dimensions, holding_cube_half_extents, add_holding_cube_clearance)

FT2M, KM = 0.3048, 1000.0
SEP_HOR, SEP_VERT = 500 * FT2M, 100 * FT2M
HOLD_SPEED = 210 * 1852 / 3600          # 210 kt in m/s, as in main_v15_holding.py
LAP_S = 400.0                           # one lap per 400 s time step

L, W, LEG, R = racetrack_dimensions(HOLD_SPEED, LAP_S)
HXY, HZ = holding_cube_half_extents(L, SEP_HOR, SEP_VERT)
PXY, PZ = holding_cube_half_extents(L, SEP_HOR, SEP_VERT, num_holding_aircraft=2)
ANCHOR = (-50_000.0, 40_000.0, 4_000.0)
FEAS, INF = GRB.OPTIMAL, GRB.INFEASIBLE

BIG_M = 1e7                          # same as main_v15_holding.py
ENV = Env(params={"OutputFlag": 0})
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}")


def solve(points, half_xy, half_z, binaries, active_fn, objective_center=None):
    """Fix each point (None = leave it free), fix the yes/no values, add the
    clearance rule, solve. Returns (status, objective value or None)."""
    m = Model(env=ENV)
    pts = []
    for p in points:
        v = [m.addVar(lb=-1e6, ub=1e6) for _ in range(3)]
        if p is not None:
            for var, val in zip(v, p):
                m.addConstr(var == val)
        pts.append(tuple(v))
    bins = [m.addVar(vtype=GRB.BINARY) for _ in binaries]
    for b, val in zip(bins, binaries):
        m.addConstr(b == val)
    add_holding_cube_clearance(m, ANCHOR, pts, half_xy, half_z, active_fn(*bins), "t", big_m=BIG_M)
    if objective_center is not None:  # L1 distance of the single free point to the anchor
        a = m.addVars(3, lb=0)
        for k, (v, c) in enumerate(zip(pts[0], ANCHOR)):
            m.addConstr(a[k] >= v - c)
            m.addConstr(a[k] >= c - v)
        m.setObjective(a.sum())
    m.optimize()
    return m.Status, (m.ObjVal if m.Status == GRB.OPTIMAL else None)


def offset(dx, dy, dz):
    cx, cy, cz = ANCHOR
    return (cx + dx, cy + dy, cz + dz)


def point_status(dx, dy, dz, hold=1, arrived=0):
    """Other aircraft's waypoint at anchor + (dx, dy, dz) vs. a single cube."""
    return solve([offset(dx, dy, dz)], HXY, HZ, (hold, arrived), lambda h, a: h - a)[0]


def pair_status(dx, dz=0.0, hold_i=1, hold_j=1):
    """j's anchor at i's anchor + (dx, 0, dz) vs. the double cube."""
    return solve([offset(dx, 0.0, dz)], PXY, PZ, (hold_i, hold_j), lambda hi, hj: hi + hj - 1)[0]


def leg_status(a, b, hold=1, arrived=0):
    """Other aircraft's leg from anchor + a to anchor + b vs. a single cube."""
    return solve([offset(*a), offset(*b)], HXY, HZ, (hold, arrived), lambda h, r: h - r)[0]


def racetrack_points(n=4000):
    """Sample a stadium of straight LEG and turn radius R, starting at the
    origin and running along +x first."""
    pts, total = [], 4 * LEG
    for t in range(n):
        s = total * t / n
        if s < LEG:
            pts.append((s, 0.0))
        elif s < 2 * LEG:
            th = (s - LEG) / R
            pts.append((LEG + R * math.sin(th), R - R * math.cos(th)))
        elif s < 3 * LEG:
            pts.append((LEG - (s - 2 * LEG), 2 * R))
        else:
            th = (s - 3 * LEG) / R
            pts.append((-R * math.sin(th), R + R * math.cos(th)))
    return pts


def main():
    print(f"racetrack {L:,.1f} x {W:,.1f} m; cube half {HXY:,.1f} / {HZ:.2f} m; "
          f"double cube half {PXY:,.1f} / {PZ:.2f} m\n")

    print("--- sizes ---")
    check("cube half_xy = racetrack length + 500 ft", abs(HXY - (L + SEP_HOR)) < 1e-6)
    check("cube half_z = 100 ft exactly (level laps stack)", abs(HZ - SEP_VERT) < 1e-9)
    check("double cube half_xy = 2 x racetrack length + 500 ft", abs(PXY - (2 * L + SEP_HOR)) < 1e-6)
    check("double cube half_z = 100 ft exactly", abs(PZ - SEP_VERT) < 1e-9)
    try:
        holding_cube_half_extents(L, SEP_HOR, SEP_VERT, num_holding_aircraft=3)
        check("num_holding_aircraft=3 raises instead of sizing a bogus box", False)
    except ValueError:
        check("num_holding_aircraft=3 raises instead of sizing a bogus box", True)
    # The box half-width is L because L is the farthest a lap can get from
    # its start, over every start point on the track (worst: starting at a tip).
    track = racetrack_points()
    reach = max(math.hypot(x - sx, y - sy) for sx, sy in track[::20] for x, y in track)
    check("farthest a lap gets from any start point = racetrack length",
          abs(reach - L) < 1.0, f"({reach:,.1f} vs {L:,.1f} m)")

    print("\n--- single cube: other aircraft's waypoint ---")
    check("waypoint on the anchor is rejected", point_status(0, 0, 0) == INF)
    check("waypoint just inside +x face is rejected", point_status(HXY - 1, 0, 0) == INF)
    check("waypoint just inside a corner is rejected", point_status(HXY - 1, -HXY + 1, HZ - 1) == INF)
    check("waypoint just outside +x face is accepted", point_status(HXY + 1, 0, 0) == FEAS)
    check("waypoint just outside -y face is accepted", point_status(0, -HXY - 1, 0) == FEAS)
    check("waypoint 100 ft + 1 m above the hold is accepted (stacking)", point_status(0, 0, HZ + 1) == FEAS)
    check("waypoint 100 ft - 1 m above the hold is rejected", point_status(0, 0, HZ - 1) == INF)
    closest = solve([None], HXY, HZ, (1, 0), lambda h, a: h - a, objective_center=True)[1]
    check("closest allowed waypoint is 100 ft vertically (z face beats x/y)",
          closest is not None and abs(closest - HZ) < 1e-3, f"({closest})")
    check("not holding: waypoint on the anchor is accepted", point_status(0, 0, 0, hold=0) == FEAS)
    check("other aircraft already arrived: waypoint on the anchor is accepted",
          point_status(0, 0, 0, arrived=1) == FEAS)

    print("\n--- double cube: both aircraft hold ---")
    check("anchors 2L + sep - 1 m apart is rejected", pair_status(PXY - 1) == INF)
    check("anchors 2L + sep + 1 m apart is accepted", pair_status(PXY + 1) == FEAS)
    check("only i holds: double cube is off", pair_status(20 * KM, hold_j=0) == FEAS)
    check("only j holds: double cube is off", pair_status(20 * KM, hold_i=0) == FEAS)
    check("neither holds: coincident anchors accepted", pair_status(0.0, hold_i=0, hold_j=0) == FEAS)
    check("stacked holds 100 ft + 1 m above are accepted", pair_status(0.0, SEP_VERT + 1) == FEAS)
    check("stacked holds 100 ft + 1 m below are accepted", pair_status(0.0, -(SEP_VERT + 1)) == FEAS)
    check("stacked holds 100 ft - 1 m apart are rejected", pair_status(0.0, SEP_VERT - 1) == INF)
    # Worst case: the two laps point straight at each other, with their
    # anchors as close as the double cube allows. The gap should be exactly
    # 500 ft (not more, or the box would be bigger than needed).
    tip_x = min(x for x, _ in track)
    track_i = [(x - tip_x, y - R) for x, y in track]     # anchor at origin, extends to +L
    track_j = [(PXY - x, y) for x, y in track_i]         # mirrored, anchor at +PXY
    gap = min(x for x, _ in track_j) - max(x for x, _ in track_i)
    check("facing racetracks at minimum anchor spacing keep exactly 500 ft",
          abs(gap - SEP_HOR) < 1.0, f"(gap {gap:.2f} m)")

    print("\n--- legs: the other aircraft's whole leg must clear the cube ---")
    check("leg straight through the hold with both endpoints outside is rejected",
          leg_status((-20 * KM, 0, 0), (20 * KM, 0, 0)) == INF)
    check("same leg is accepted when i is not holding",
          leg_status((-20 * KM, 0, 0), (20 * KM, 0, 0), hold=0) == FEAS)
    check("same leg is accepted when the other aircraft had already arrived",
          leg_status((-20 * KM, 0, 0), (20 * KM, 0, 0), arrived=1) == FEAS)
    check("leg south to north through the hold is rejected",
          leg_status((0, -60 * KM, 0), (0, 60 * KM, 0)) == INF)
    check("diagonal leg through the hold is rejected",
          leg_status((0, 20 * KM, 0), (20 * KM, 0, 0)) == INF)
    check("leg entirely east of the cube is accepted",
          leg_status((HXY + 1, -50 * KM, 0), (HXY + 1, 50 * KM, 0)) == FEAS)
    check("leg entirely north of the cube is accepted",
          leg_status((-50 * KM, HXY + 1, 0), (50 * KM, HXY + 1, 0)) == FEAS)
    check("leg overflying the hold 100 ft + 1 m above is accepted",
          leg_status((-50 * KM, 0, HZ + 1), (50 * KM, 0, HZ + 1)) == FEAS)
    check("leg overflying the hold 100 ft - 1 m above is rejected",
          leg_status((-50 * KM, 0, HZ - 1), (50 * KM, 0, HZ - 1)) == INF)
    check("leg descending through the hold altitude well east of the cube is accepted",
          leg_status((40 * KM, 0, 2000), (40 * KM, 10 * KM, -2000)) == FEAS)
    check("leg ending just inside the east face is rejected",
          leg_status((50 * KM, 0, 0), (HXY - 1, 0, 0)) == INF)
    # Known limitation: this leg cuts past the corner without touching the box,
    # but its two ends are past different sides, so it is rejected anyway.
    # If this starts passing, the rule changed - update the comments too.
    check("corner-sweeping leg that misses the cube is still rejected (by design)",
          leg_status((10 * KM, 40 * KM, 0), (40 * KM, 10 * KM, 0)) == INF)
    try:
        add_holding_cube_clearance(Model(env=ENV), ANCHOR, [], HXY, HZ, 1, "empty", big_m=BIG_M)
        check("empty point list raises instead of adding a vacuous constraint", False)
    except ValueError:
        check("empty point list raises instead of adding a vacuous constraint", True)

    print(f"\n{sum(results)}/{len(results)} passed.")
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
