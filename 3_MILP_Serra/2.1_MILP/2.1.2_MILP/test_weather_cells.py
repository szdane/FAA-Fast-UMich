"""
Tests for weather_cells.py (hold boxes vs CWAM infeasible weather cells).

  1. add_hold_weather_clearance - tiny Gurobi models with the anchor fixed:
     a solution found means the rule allows that hold, infeasible means it
     blocks it.
  2. cells_during - which 5-min snapshots count for a hold step, and that
     missing weather raises instead of silently allowing the hold.
  3. cell_to_xy_box - the metre box really covers the cell, including its
     slightly curved edges (needs openap, like the rest of the model).

Run: python3 test_weather_cells.py   (exit code 1 on failure)
"""
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from gurobipy import Model, GRB, Env

# Same shared Functions/ package main_v15_holding.py uses.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "8_Deliverable_Kuang"))
from Functions.utilities import _latlon_to_xy
from weather_cells import add_hold_weather_clearance, cells_during, cell_to_xy_box

HALF = 17_833.3                      # hold box half-width (m), as in main
CELL = (100_000.0, 116_000.0, 50_000.0, 66_000.0)   # x_min, x_max, y_min, y_max
FEAS, INF = GRB.OPTIMAL, GRB.INFEASIBLE
BIG_M = 1e7                          # same as main_v15_holding.py
ENV = Env(params={"OutputFlag": 0})
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}")


def hold_status(x, y, hold=1, cells=(CELL,)):
    """Fix the anchor at (x, y) and the hold flag, add the rule, solve."""
    m = Model(env=ENV)
    ax, ay = m.addVar(lb=-1e6, ub=1e6), m.addVar(lb=-1e6, ub=1e6)
    h = m.addVar(vtype=GRB.BINARY)
    m.addConstr(ax == x); m.addConstr(ay == y); m.addConstr(h == hold)
    add_hold_weather_clearance(m, (ax, ay), list(cells), HALF, h, "t", big_m=BIG_M)
    m.optimize()
    return m.Status


def main():
    x_min, x_max, y_min, y_max = CELL
    y_mid, x_mid = (y_min + y_max) / 2, (x_min + x_max) / 2

    print("--- add_hold_weather_clearance ---")
    check("anchor inside the cell is blocked", hold_status(x_mid, y_mid) == INF)
    check("box 1 m west of the cell is allowed", hold_status(x_min - HALF - 1, y_mid) == FEAS)
    check("box overlapping the cell by 1 m (west side) is blocked", hold_status(x_min - HALF + 1, y_mid) == INF)
    check("box 1 m north of the cell is allowed", hold_status(x_mid, y_max + HALF + 1) == FEAS)
    check("box overlapping the cell by 1 m (north side) is blocked", hold_status(x_mid, y_max + HALF - 1) == INF)
    check("box clipping only the cell's corner is blocked",
          hold_status(x_max + HALF - 1, y_max + HALF - 1) == INF)
    check("box diagonally past the corner is allowed",
          hold_status(x_max + HALF + 1, y_max + HALF + 1) == FEAS)
    check("not holding: anchor inside the cell is allowed", hold_status(x_mid, y_mid, hold=0) == FEAS)
    far = (300_000.0, 316_000.0, 50_000.0, 66_000.0)
    check("clear of one cell but overlapping a second one is blocked",
          hold_status(x_min - HALF - 1, y_mid, cells=(CELL, (x_min - 40_000, x_min - 20_000, y_min, y_max))) == INF)
    check("clear of two separate cells is allowed",
          hold_status(x_min - HALF - 1, y_mid, cells=(CELL, far)) == FEAS)

    print("\n--- cells_during ---")
    t0 = datetime(2026, 9, 3, 19, 0)
    frames = [(t0 + timedelta(minutes=5 * n), (f"c{n}",)) for n in range(4)]   # 19:00 .. 19:15
    at = lambda minutes: t0 + timedelta(minutes=minutes)
    check("step 19:03-19:09:40 uses the 19:00 and 19:05 snapshots",
          cells_during(frames, at(3), at(9 + 40 / 60), 5) == ["c0", "c1"])
    check("step 19:04-19:10:40 also uses the 19:10 snapshot",
          cells_during(frames, at(4), at(10 + 40 / 60), 5) == ["c0", "c1", "c2"])
    check("step ending exactly at 19:10 does not use the 19:10 snapshot",
          cells_during(frames, at(5), at(10), 5) == ["c1"])
    check("a cell in two snapshots is listed once",
          cells_during([(at(0), ("a",)), (at(5), ("a", "b"))], at(0), at(10), 5) == ["a", "b"])
    for label, start, end in (("before the first snapshot", at(-1), at(4)),
                              ("after the last snapshot ends", at(16), at(21))):
        try:
            cells_during(frames, start, end, 5)
            check(f"step {label} raises instead of skipping weather", False)
        except ValueError:
            check(f"step {label} raises instead of skipping weather", True)

    print("\n--- cell_to_xy_box ---")
    lat0, lon0 = 42.2125, -83.3534           # DTW, as in main
    for lat, lon in ((42.3, -83.2), (44.6, -80.6), (39.9, -86.3)):   # near DTW and ~300 km away
        cell = (lat, lat + 0.144, lon, lon + 0.194)                   # about 16 km x 16 km
        bx0, bx1, by0, by1 = cell_to_xy_box(cell, lat0, lon0)
        t = np.linspace(0, 1, 401)
        edge_lat = np.r_[np.full_like(t, cell[0]), np.full_like(t, cell[1]),
                         cell[0] + t * (cell[1] - cell[0]), cell[0] + t * (cell[1] - cell[0])]
        edge_lon = np.r_[cell[2] + t * (cell[3] - cell[2]), cell[2] + t * (cell[3] - cell[2]),
                         np.full_like(t, cell[2]), np.full_like(t, cell[3])]
        ex, ey = _latlon_to_xy(edge_lat, edge_lon, lat0, lon0)
        miss = max(0.0, float(np.max(np.r_[bx0 - ex, ex - bx1, by0 - ey, ey - by1])))
        check(f"box covers the cell at ({lat}, {lon}) to within 2 m",
              miss <= 2.0, f"(largest miss {miss:.2f} m)")

    print(f"\n{sum(results)}/{len(results)} passed.")
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
