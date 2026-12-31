"""Tests for v18.1's FAA hold box (holding pattern 16) and CWAM hold-vs-weather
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
    HOLDING_PATTERNS_NM, NM_TO_M, add_hold_cell_clearance, add_separation, cells_overlapping,
    faa_hold_bounds, hold_bounds_uv, hold_bounds_xy, racetrack_bounds,
)

SPEED = 210.0 * 1852.0 / 3600.0      # hold speed in main_v18.1.py, m/s
DT = 400.0                           # time step in main_v18.1.py, s
SEP_HOR, SEP_VERT = 152.4, 30.48     # 500 ft / 100 ft, as in main_v18.1.py
LEG = SPEED * DT / 4
RADIUS = LEG / math.pi
PATTERN = 16                         # as in main_v18.1.py
WEST, SOUTH, EAST, NORTH = 11.1 * NM_TO_M, 8.2 * NM_TO_M, 23.6 * NM_TO_M, 12.8 * NM_TO_M  # pattern 16 box
ENV = gp.Env(params={"OutputFlag": 0})


def scenario(pattern=PATTERN, heading_deg=30.0):
    along = np.array([math.cos(math.radians(heading_deg)), math.sin(math.radians(heading_deg))])
    result = {
        "hold_speed_mps": SPEED, "time_step_seconds": DT, "horizon_intervals": 1,
        "basis": np.column_stack([along, [-along[1], along[0]]]).tolist(),
        "horizontal_separation_m": SEP_HOR, "vertical_separation_m": SEP_VERT,
        "aircraft": [{"entry_seconds": 0.0}, {"entry_seconds": 0.0}],
    }
    if pattern is not None:
        result["holding_pattern"] = pattern
    return result


def basic_area_nm(size, samples=5001):
    """Outline of the basic area, built step by step as in 8260.3G Figure 16-6-1.

    East/north NM from the fix L, inbound course due west (A west of L, G east),
    holding side north (E north of M). A-B = G-F (the table's J-K column) only
    places B and F; for pattern 16 it is 4.0 NM.
    """
    L, A = np.zeros(2), np.array([-size["A-L"], 0.0])
    M, G = np.array([size["L-M"], 0.0]), np.array([size["L-M"] + size["M-G"], 0.0])
    B, F = A + [0, 4.0], G + [0, 4.0]
    E, H, I = M + [0, size["M-E"]], M - [0, size["L-I"]], L - [0, size["L-I"]]

    def centre(p, q, radius, near):  # centre of the circle of this radius through p and q, nearer `near`
        mid, chord = (p + q) / 2, q - p
        normal = np.array([-chord[1], chord[0]]) / np.linalg.norm(chord)
        offset = math.sqrt(radius ** 2 - chord @ chord / 4) * normal
        return min((mid + offset, mid - offset), key=lambda c: np.linalg.norm(c - near))

    def arc(c, p, q):  # the shorter arc from p to q around c
        start, end = (math.atan2(*(point - c)[::-1]) for point in (p, q))
        end += 2 * math.pi * round((start - end) / (2 * math.pi))
        t = np.linspace(start, end, samples)
        return c + np.linalg.norm(p - c) * np.column_stack([np.cos(t), np.sin(t)])

    lb, fm = np.linalg.norm(B - L), np.linalg.norm(F - M)
    tangent = math.atan2(E[1], E[0]) + math.acos(lb / np.linalg.norm(E))  # C: E's tangent point on arc B-C
    C = lb * np.array([math.cos(tangent), math.sin(tangent)])
    return np.vstack([arc(L, B, C), np.linspace(C, E, 100), arc(centre(E, F, fm, M), E, F),
                      arc(centre(F, H, fm, M), F, H), np.linspace(H, I, 100), arc(centre(I, B, lb, L), I, B)])


def separation_status(a_xyz, b_xyz, hold_a, hold_b, pattern=PATTERN, heading_deg=30.0):
    """Both aircraft stay put over one interval (holding or not); solve add_separation."""
    model = gp.Model(env=ENV)
    variables = []
    for xyz, held in ((a_xyz, hold_a), (b_xyz, hold_b)):
        axes = [[model.addVar(lb=value, ub=value, name=f"p{len(variables)}_{axis}_{k}") for k in range(2)]
                for axis, value in enumerate(xyz)]
        variables.append((axes, {0: 0, 1: 0}, {1: held}, None, None))
    add_separation(model, scenario(pattern, heading_deg), variables)
    model.optimize()
    return model.Status


def cell_status(bounds, anchor, cell, held=1, margin=1000.0):
    model = gp.Model(env=ENV)
    east = model.addVar(lb=anchor[0], ub=anchor[0])
    north = model.addVar(lb=anchor[1], ub=anchor[1])
    add_hold_cell_clearance(model, (east, north), held, [cell], *bounds, margin, "hold_wx")
    model.optimize()
    return model.Status


class FaaHoldBox(unittest.TestCase):
    def test_pattern_16_box_sides_come_from_the_right_segments(self):
        lower, upper = faa_hold_bounds(PATTERN)
        np.testing.assert_allclose(lower, [-WEST, -SOUTH])
        np.testing.assert_allclose(upper, [EAST, NORTH])

    def test_box_tightly_bounds_the_basic_area_of_figure_16_6_1(self):
        outline = basic_area_nm(HOLDING_PATTERNS_NM[PATTERN]) * NM_TO_M
        lower, upper = faa_hold_bounds(PATTERN)
        rounding = 0.01 * NM_TO_M  # the table's arcs cross the box by this much at most
        np.testing.assert_allclose(outline.min(axis=0), lower, atol=rounding)
        np.testing.assert_allclose(outline.max(axis=0), upper, atol=rounding)

    def test_the_modelled_lap_fits_inside_the_box(self):
        # Right-hand lap from the fix, inbound due west: it reaches r west of the
        # fix in the turn there, and spans the leg plus r east, 2r north.
        lower, upper = faa_hold_bounds(PATTERN)
        self.assertTrue((lower <= [-RADIUS, 0.0]).all() and (upper >= [LEG + RADIUS, 2 * RADIUS]).all())

    def test_box_is_fixed_to_compass_directions_whatever_the_route_heading(self):
        for heading in (0.0, 30.0, 135.0):
            np.testing.assert_allclose(hold_bounds_xy(scenario(heading_deg=heading)), faa_hold_bounds(PATTERN))

    def test_route_frame_box_covers_the_compass_box(self):
        # Route due north: along = north, across = west.
        lower, upper = hold_bounds_uv(scenario(heading_deg=90.0))
        np.testing.assert_allclose(lower, [-SOUTH, -EAST], atol=1e-6)
        np.testing.assert_allclose(upper, [NORTH, WEST], atol=1e-6)

    def test_scenarios_without_a_pattern_keep_the_racetrack(self):
        # v18.2-v18.5 build scenarios without "holding_pattern".
        np.testing.assert_allclose(hold_bounds_xy(scenario(None, heading_deg=0.0)), racetrack_bounds(SPEED, DT))
        np.testing.assert_allclose(hold_bounds_uv(scenario(None)), racetrack_bounds(SPEED, DT))


class FaaSeparation(unittest.TestCase):
    """A passing aircraft stays delta from the box; two holds' boxes stay delta apart."""

    def test_passing_aircraft_must_stay_delta_from_each_side_of_the_box(self):
        for side, direction, reach in (("east", (1, 0), EAST), ("west", (-1, 0), WEST),
                                       ("north", (0, 1), NORTH), ("south", (0, -1), SOUTH)):
            for gap, expected in ((reach + SEP_HOR + 1, gp.GRB.OPTIMAL), (reach + SEP_HOR - 1, gp.GRB.INFEASIBLE)):
                with self.subTest(side=side, gap=gap):
                    passer = (gap * direction[0], gap * direction[1], 3000)
                    self.assertEqual(separation_status((0, 0, 3000), passer, 1, 0), expected)

    def test_two_holds_side_by_side_need_boxes_delta_apart(self):
        clear, short = EAST + WEST + SEP_HOR + 1, EAST + WEST + SEP_HOR - 1
        self.assertEqual(separation_status((0, 0, 3000), (clear, 0, 3000), 1, 1), gp.GRB.OPTIMAL)
        self.assertEqual(separation_status((0, 0, 3000), (short, 0, 3000), 1, 1), gp.GRB.INFEASIBLE)

    def test_two_holds_one_north_of_the_other_need_boxes_delta_apart(self):
        clear, short = NORTH + SOUTH + SEP_HOR + 1, NORTH + SOUTH + SEP_HOR - 1
        self.assertEqual(separation_status((0, 0, 3000), (0, clear, 3000), 1, 1), gp.GRB.OPTIMAL)
        self.assertEqual(separation_status((0, 0, 3000), (0, short, 3000), 1, 1), gp.GRB.INFEASIBLE)

    def test_holds_may_stack_vertically(self):
        self.assertEqual(separation_status((0, 0, 3000), (0, 0, 3000 + SEP_VERT + 1), 1, 1), gp.GRB.OPTIMAL)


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

    def test_hold_box_must_clear_the_cell_by_the_margin_on_both_sides(self):
        bounds, margin = faa_hold_bounds(PATTERN), 1000.0
        x_min, x_max, y_min, y_max = self.CELL
        y_mid = (y_min + y_max) / 2
        # West of the cell the box reaches EAST toward it; east of the cell it reaches WEST.
        for edge, reach, sign in ((x_min, EAST, -1), (x_max, WEST, 1)):
            for extra, expected in ((1, gp.GRB.OPTIMAL), (-1, gp.GRB.INFEASIBLE)):
                with self.subTest(edge=edge, extra=extra):
                    anchor = (edge + sign * (reach + margin + extra), y_mid)
                    self.assertEqual(cell_status(bounds, anchor, self.CELL), expected)

    def test_no_hold_no_weather_rule(self):
        center = ((self.CELL[0] + self.CELL[1]) / 2, (self.CELL[2] + self.CELL[3]) / 2)
        self.assertEqual(cell_status(faa_hold_bounds(PATTERN), center, self.CELL, held=0), gp.GRB.OPTIMAL)


if __name__ == "__main__":
    unittest.main()
