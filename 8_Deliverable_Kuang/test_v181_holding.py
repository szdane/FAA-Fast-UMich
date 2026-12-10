"""Tests for v18.1's square hold box (--hold-box square) and CWAM hold-vs-weather
(--weather-source cwam) helpers in Functions/free_holding.py.

The constraint tests build tiny Gurobi models with every position fixed: OPTIMAL
means the rule allows that layout, INFEASIBLE means it blocks it.

Run from 8_Deliverable_Kuang:  python3 -m unittest test_v181_holding -v
"""
from datetime import datetime, timedelta
import math
import unittest

import gurobipy as gp
import numpy as np

from Functions.free_holding import (
    add_hold_cell_clearance, add_separation, cells_overlapping, hold_bounds_xy, racetrack_bounds,
    square_hold_bounds,
)

SPEED = 210.0 * 1852.0 / 3600.0      # hold speed in main_v18.1.py, m/s
DT = 400.0                           # time step in main_v18.1.py, s
SEP_HOR, SEP_VERT = 152.4, 30.48     # 500 ft / 100 ft, as in main_v18.1.py
LEG = SPEED * DT / 4
RADIUS = LEG / math.pi
L = LEG + 2 * RADIUS                 # racetrack length, about 17,681 m
ENV = gp.Env(params={"OutputFlag": 0})


def scenario(hold_box=None, heading_deg=30.0):
    along = np.array([math.cos(math.radians(heading_deg)), math.sin(math.radians(heading_deg))])
    result = {
        "hold_speed_mps": SPEED, "time_step_seconds": DT, "horizon_intervals": 1,
        "basis": np.column_stack([along, [-along[1], along[0]]]).tolist(),
        "horizontal_separation_m": SEP_HOR, "vertical_separation_m": SEP_VERT,
        "aircraft": [{"entry_seconds": 0.0}, {"entry_seconds": 0.0}],
    }
    if hold_box is not None:
        result["hold_box"] = hold_box
    return result


def lap(heading_rad, samples=2000):
    """Points of one constant-speed racetrack lap that starts at the origin."""
    s = np.linspace(0, 4 * LEG, samples, endpoint=False)
    phase = s / LEG
    u = np.select([phase < 1, phase < 2, phase < 3],
                  [s, LEG + RADIUS * np.sin(np.pi * (phase - 1)), LEG * (3 - phase)],
                  default=-RADIUS * np.sin(np.pi * (phase - 3)))
    v = np.select([phase < 1, phase < 2, phase < 3],
                  [0 * s, RADIUS * (1 - np.cos(np.pi * (phase - 1))), 2 * RADIUS + 0 * s],
                  default=RADIUS * (1 + np.cos(np.pi * (phase - 3))))
    c, s_ = math.cos(heading_rad), math.sin(heading_rad)
    return np.column_stack([u * c - v * s_, u * s_ + v * c])


def separation_status(box, a_xyz, b_xyz, hold_a, hold_b, heading_deg=30.0):
    """Both aircraft stay put over one interval (holding or not); solve add_separation."""
    model = gp.Model(env=ENV)
    variables = []
    for xyz, held in ((a_xyz, hold_a), (b_xyz, hold_b)):
        axes = [[model.addVar(lb=value, ub=value, name=f"p{len(variables)}_{axis}_{k}") for k in range(2)]
                for axis, value in enumerate(xyz)]
        variables.append((axes, {0: 0, 1: 0}, {1: held}, None, None))
    add_separation(model, scenario(box, heading_deg), variables)
    model.optimize()
    return model.Status


def cell_status(bounds, anchor, cell, held=1, margin=1000.0):
    model = gp.Model(env=ENV)
    east = model.addVar(lb=anchor[0], ub=anchor[0])
    north = model.addVar(lb=anchor[1], ub=anchor[1])
    add_hold_cell_clearance(model, (east, north), held, [cell], *bounds, margin, "hold_wx")
    model.optimize()
    return model.Status


class HoldBoxChoice(unittest.TestCase):
    def test_square_is_half_width_racetrack_length(self):
        lower, upper = hold_bounds_xy(scenario("square"))
        np.testing.assert_allclose(lower, [-L, -L])
        np.testing.assert_allclose(upper, [L, L])
        self.assertAlmostEqual(L, 17_681, delta=1)

    def test_scenarios_without_hold_box_keep_the_racetrack(self):
        np.testing.assert_allclose(hold_bounds_xy(scenario()), hold_bounds_xy(scenario("racetrack")))

    def test_unknown_hold_box_is_rejected(self):
        with self.assertRaises(ValueError):
            hold_bounds_xy(scenario("circle"))

    def test_square_covers_the_lap_at_any_heading_from_any_anchor_point(self):
        lower, upper = square_hold_bounds(SPEED, DT)
        for heading in np.linspace(0, 2 * math.pi, 73):
            points = lap(heading)
            for anchor in points[::50]:
                offsets = points - anchor
                self.assertTrue((offsets >= lower - 1e-6).all() and (offsets <= upper + 1e-6).all(),
                                f"lap escapes the square at heading {math.degrees(heading):.0f} deg")


class SquareSeparation(unittest.TestCase):
    """add_separation with the square box reproduces v15_holding's single and double boxes."""

    def test_passing_aircraft_must_stay_L_plus_delta_from_a_hold_anchor(self):
        clear, short = L + SEP_HOR + 1, L + SEP_HOR - 1
        self.assertEqual(separation_status("square", (0, 0, 3000), (clear, 0, 3000), 1, 0), gp.GRB.OPTIMAL)
        self.assertEqual(separation_status("square", (0, 0, 3000), (short, 0, 3000), 1, 0), gp.GRB.INFEASIBLE)

    def test_two_holds_need_anchors_2L_plus_delta_apart(self):
        clear, short = 2 * L + SEP_HOR + 1, 2 * L + SEP_HOR - 1
        self.assertEqual(separation_status("square", (0, 0, 3000), (0, clear, 3000), 1, 1), gp.GRB.OPTIMAL)
        self.assertEqual(separation_status("square", (0, 0, 3000), (0, short, 3000), 1, 1), gp.GRB.INFEASIBLE)

    def test_holds_may_stack_vertically(self):
        self.assertEqual(separation_status("square", (0, 0, 3000), (0, 0, 3000 + SEP_VERT + 1), 1, 1),
                         gp.GRB.OPTIMAL)

    def test_square_blocks_what_the_racetrack_allows_behind_the_anchor(self):
        # Route due east: the racetrack box reaches only r behind its anchor; the square reaches L.
        behind = (-(RADIUS + SEP_HOR + 1), 0, 3000)
        self.assertEqual(separation_status("racetrack", (0, 0, 3000), behind, 1, 0, 0.0), gp.GRB.OPTIMAL)
        self.assertEqual(separation_status("square", (0, 0, 3000), behind, 1, 0, 0.0), gp.GRB.INFEASIBLE)


class CwamHoldWeather(unittest.TestCase):
    T0 = datetime(2023, 12, 22, 8, 10)
    CELL = (100_000.0, 116_000.0, 50_000.0, 66_000.0)   # min_x, max_x, min_y, max_y

    def frames(self):
        return [(self.T0 + timedelta(minutes=5 * n), ((float(n), 0.0, 0.0, 0.0),)) for n in range(3)]

    def test_hold_uses_every_snapshot_it_overlaps(self):
        cells = cells_overlapping(self.frames(), self.T0 + timedelta(minutes=3), self.T0 + timedelta(minutes=7), 5)
        self.assertEqual([cell[0] for cell in cells], [0.0, 1.0])

    def test_hold_outside_weather_coverage_is_rejected(self):
        with self.assertRaises(ValueError):
            cells_overlapping(self.frames(), self.T0, self.T0 + timedelta(minutes=16), 5)
        with self.assertRaises(ValueError):
            cells_overlapping(self.frames(), self.T0 - timedelta(minutes=1), self.T0 + timedelta(minutes=4), 5)

    def test_square_hold_box_must_clear_the_cell_by_the_margin(self):
        bounds, margin = square_hold_bounds(SPEED, DT), 1000.0
        x_min, _, y_min, y_max = self.CELL
        y_mid = (y_min + y_max) / 2
        self.assertEqual(cell_status(bounds, (x_min - L - margin - 1, y_mid), self.CELL), gp.GRB.OPTIMAL)
        self.assertEqual(cell_status(bounds, (x_min - L - margin + 1, y_mid), self.CELL), gp.GRB.INFEASIBLE)

    def test_no_hold_no_weather_rule(self):
        center = ((self.CELL[0] + self.CELL[1]) / 2, (self.CELL[2] + self.CELL[3]) / 2)
        self.assertEqual(cell_status(square_hold_bounds(SPEED, DT), center, self.CELL, held=0), gp.GRB.OPTIMAL)

    def test_racetrack_box_reaches_less_far_west_than_the_square(self):
        lower, upper = racetrack_bounds(SPEED, DT)   # heading east: reaches r west of the anchor
        x_min, x_max, y_min, y_max = self.CELL
        anchor = (x_max + RADIUS + 1000.0 + 1, (y_min + y_max) / 2)
        self.assertEqual(cell_status((lower, upper), anchor, self.CELL), gp.GRB.OPTIMAL)
        self.assertEqual(cell_status(square_hold_bounds(SPEED, DT), anchor, self.CELL), gp.GRB.INFEASIBLE)


if __name__ == "__main__":
    unittest.main()
