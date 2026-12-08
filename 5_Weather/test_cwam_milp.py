"""Offline regression tests; no downloads or Gurobi license required."""

import ast
import argparse
from bisect import bisect_right
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import numpy as np

# The debug script builds and solves its model at module scope. Load only its
# argument parser so these offline checks never execute the optimization.
_milp_path = (Path(__file__).resolve().parents[1] / "3_MILP_Serra" /
              "2.1_MILP" / "2.1.2_MILP" / "milp_multiple_Debug.py")
_weather_names = {"build_arg_parser"}
_tree = ast.parse(_milp_path.read_text(), filename=str(_milp_path))
_functions = [node for node in _tree.body
              if isinstance(node, ast.FunctionDef) and node.name in _weather_names]
assert {node.name for node in _functions} == _weather_names
_namespace = {"bisect_right": bisect_right, "timedelta": timedelta,
              "timezone": timezone, "math": math, "Path": Path,
              "np": np, "argparse": argparse}
exec(compile(ast.Module(body=_functions, type_ignores=[]), str(_milp_path), "exec"),
     _namespace)
from cwam_milp import add_weather_constraints, load_weather_frames, plot_weather_results
_namespace["plot_weather_results"] = plot_weather_results


class FixedTrajectoryModel:
    """Evaluate generated indicator disjunctions for fixed numeric positions."""

    def __init__(self):
        self.groups = []

    def addVars(self, count, **kwargs):
        group = [[] for _ in range(count)]
        self.groups.append(group)

        class Sides(dict):
            def sum(self):
                # addConstr's OR requires at least one of these sides.
                return 1

        return Sides(enumerate(group))

    def addConstr(self, condition, **kwargs):
        assert condition

    def addGenConstrIndicator(self, side, enabled, condition, **kwargs):
        assert enabled is True
        side.append(bool(condition))

    def feasible(self):
        return all(any(all(side) for side in group) for group in self.groups)


class WeatherTests(unittest.TestCase):
    start = datetime(2023, 12, 22, 18, 9, 12)
    square = (0.0, 1.0, 0.0, 1.0)

    def test_square_scenario_command(self):
        args = _namespace["build_arg_parser"]().parse_args([
            "--shape", "square", "--horizon-minutes", "60", "--plot",
            "--weather-start", "2026-09-03T19:00:00Z", "--time-limit", "300",
            "--reuse-weather"])
        self.assertEqual(args.shape, "square")
        self.assertEqual(args.horizon_minutes, 60)
        self.assertTrue(args.plot)
        self.assertEqual(args.time_limit, 300)
        self.assertTrue(args.reuse_weather)

    def test_weather_plot_artifacts(self):
        solution = pd.DataFrame({"t": [0, 300, 600],
            "f1_lon": [-2, -1, -1], "f1_lat": [0.5, 0.5, 1.5],
            "f1_alt_ft": [30000, 25000, 20000],
            "f2_lon": [-2, -2, -1], "f2_lat": [2, 2, 2],
            "f2_alt_ft": [31000, 31000, 26000]})
        frames = [(self.start - timedelta(seconds=252), (self.square,)),
                  (self.start + timedelta(seconds=48), ()),
                  (self.start + timedelta(seconds=348), (self.square,))]
        with tempfile.TemporaryDirectory() as tmp:
            _namespace["plot_weather_results"](solution, [["Flight A"], ["Flight B"]],
                [0, 1], frames, self.start, tmp, "square", 0.05,
                tracon_polygon=[(-0.5, -0.5), (0.5, -0.5), (0, 0.5)])
            self.assertEqual((Path(tmp) / "trajectories.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual((Path(tmp) / "weather_trajectories.gif").read_bytes()[:6], b"GIF89a")

    def evaluate(self, lat, lon, frames=None, times=None, entry=0):
        model = FixedTrajectoryModel()
        add_weather_constraints(
            model, [lat], [lon], [entry], times or [0, 300], self.start,
            frames or [(self.start, (self.square,)),
                       (self.start + timedelta(minutes=5), (self.square,))])
        return model.feasible()

    def test_all_four_exterior_sides(self):
        for lat, lon in [([-1, -1], [0, 1]), ([2, 2], [0, 1]),
                         ([0, 1], [-1, -1]), ([0, 1], [2, 2])]:
            with self.subTest(lat=lat, lon=lon):
                self.assertTrue(self.evaluate(lat, lon))

    def test_inside_and_boundary_rejected(self):
        self.assertFalse(self.evaluate([0.5, 0.5], [0.5, 0.5]))
        self.assertFalse(self.evaluate([0, 0], [0.5, 0.5]))

    def test_clear_endpoints_crossing_square_rejected(self):
        self.assertFalse(self.evaluate([-1, 2], [0.5, 0.5]))

    def test_narrow_crossing_between_old_sample_points_rejected(self):
        rect = (0.1, 0.11, 0.0, 1.0)
        self.assertFalse(self.evaluate([0, 1], [0.5, 0.5],
                                      frames=[(self.start, (rect,))], times=[0, 299]))

    def test_clear_weather_has_no_constraints(self):
        self.assertTrue(self.evaluate([0.5, 0.5], [0.5, 0.5],
                                     frames=[(self.start, ())], times=[0, 299]))

    def test_pre_entry_positions_ignored(self):
        self.assertTrue(self.evaluate([0.5, 2], [0.5, 2], entry=1))

    def test_non_aligned_weather_boundary_splits_segment(self):
        # Clear frame first; storm starts after the aircraft has passed it.
        frames = [(self.start - timedelta(seconds=252), ()),
                  (self.start + timedelta(seconds=48), (self.square,))]
        self.assertTrue(self.evaluate([0.5, 0.5], [0.5, 10], frames=frames))
        # Reversing the trip now intersects weather during the storm frame.
        self.assertFalse(self.evaluate([0.5, 0.5], [10, 0.5], frames=frames))

    def test_no_holding_stale_weather_forever(self):
        with self.assertRaisesRegex(ValueError, "does not cover"):
            self.evaluate([2, 2], [2, 2], frames=[(self.start, ())])

    def test_gapped_frames_rejected(self):
        with self.assertRaisesRegex(ValueError, "consecutive"):
            self.evaluate([2, 2], [2, 2], frames=[(self.start, ()),
                (self.start + timedelta(minutes=10), ())])

    def runner(self, **kwargs):
        self.calls.append(kwargs)
        start = datetime.fromisoformat(kwargs["date"] + "T" + kwargs["start_time"])
        end = datetime.fromisoformat(kwargs["date"] + "T" + kwargs["end_time"])
        data = {}
        while start <= end:
            for level, flag in [("FL110", True), ("FL350", False), ("FL390", True)]:
                data[start, level] = pd.DataFrame([dict(zip(
                    ["infeasible", "min_lat", "max_lat", "min_lon", "max_lon"],
                    [flag, *self.square]))])
            start += timedelta(minutes=kwargs["step_minutes"])
        return {"flight_levels": ["FL110", "FL350", "FL390"], "data": data}

    def test_load_midnight_union_deduplication_and_alignment(self):
        self.calls = []
        frames = load_weather_frames(datetime(2023, 12, 22, 23, 58, 12),
                                     datetime(2023, 12, 23, 0, 6), runner=self.runner)
        self.assertEqual([f[0] for f in frames], [datetime(2023, 12, 22, 23, 55),
            datetime(2023, 12, 23), datetime(2023, 12, 23, 0, 5)])
        self.assertTrue(all(rects == (self.square,) for _, rects in frames))
        self.assertEqual(len(self.calls), 2)
        self.assertTrue(all(call["return_data"] for call in self.calls))

    def test_timezone_is_normalized_to_utc(self):
        self.calls = []
        local = self.start.replace(tzinfo=timezone(timedelta(hours=-5)))
        frames = load_weather_frames(local, local, runner=self.runner)
        self.assertEqual(frames[0][0], datetime(2023, 12, 22, 23, 5))

    def test_missing_level_fails_closed(self):
        self.calls = []

        def incomplete(**kwargs):
            result = self.runner(**kwargs)
            result["data"].pop(next(iter(result["data"])))
            return result

        with self.assertRaisesRegex(ValueError, "Missing CWAM weather"):
            load_weather_frames(self.start, self.start, runner=incomplete)


class SavedWeatherTests(unittest.TestCase):
    """Saved results must cover every requested snapshot/level without CWAM."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.start = datetime(2023, 12, 22, 23, 55)
        self.end = datetime(2023, 12, 23, 0, 5)
        self.tag = "r300km_c16km_35dBZ_p90_pt060_infeas"
        self.polygon = [(-84, 41), (-82, 41), (-83, 43), (-84, 41)]
        from types import SimpleNamespace
        roi = {"tracon": SimpleNamespace(exterior=SimpleNamespace(coords=self.polygon))}
        self.roi = patch("cwam_weather.get_roi_data", return_value=(
            42.2, -83.3, 300, {}, ["A", "B", "C"], roi)).start()
        self.addCleanup(patch.stopall)
        self.run = patch("cwam_weather.run_cwam", autospec=True,
                         side_effect=AssertionError("CWAM must not run")).start()
        self.manifests = []
        stamp = self.start
        while stamp <= self.end:
            date = stamp.date().isoformat()
            path = self.folder / f"manifest_DTW_{date.replace('-', '')}_{self.tag}.json"
            if path.exists():
                manifest = json.loads(path.read_text())
            else:
                self.manifests.append(path)
                manifest = dict(params=dict(
                    date=date, apt_code="DTW", step_minutes=5, radius_km=300,
                    cell_size_km=16, min_cell_area_fraction=0.05, dbz_threshold=35.0,
                    echo_top_stat="p90", altitude_min_ft=11000, altitude_max_ft=40000,
                    altitude_step_ft=2000, altitudes_ft=[11000, 35000],
                    mask_probability_threshold=0.6, missing_data_policy="infeasible",
                    echo_top_time_tolerance_min=5, prob_table_csv=None),
                    center_lat=42.2, center_lon=-83.3, star_fixes_on_hull=["A", "B", "C"],
                    n_cells=2, timestamps_utc=[], timestamps_skipped=[],
                    flight_levels=["FL110", "FL350"], csv_files=[])
            manifest["timestamps_utc"].append(stamp.strftime("%Y-%m-%d %H:%M"))
            for level in manifest["flight_levels"]:
                name = f"DTW_{stamp:%Y%m%dT%H%M}Z_{level}_{self.tag}.csv"
                frame = pd.DataFrame([
                    dict(apt_code="DTW", timestamp_utc=stamp.strftime("%Y-%m-%d %H:%M:%S"),
                         flight_level=level, cell_id=cell, infeasible=cell == 1 and level == "FL110",
                         min_lat=cell, max_lat=cell+1, min_lon=0, max_lon=1)
                    for cell in (1, 2)])
                frame.to_csv(self.folder / name, index=False)
                manifest["csv_files"].append(name)
            path.write_text(json.dumps(manifest))
            stamp += timedelta(minutes=5)

    def load(self, **kwargs):
        options = dict(output_dir=self.folder, altitudes_ft=[11000, 35000])
        options.update(kwargs.pop("options", {}))
        return load_weather_frames(self.start, kwargs.pop("end", self.end),
                                   cwam_options=options, reuse_existing=True, **kwargs)

    def first_csv(self):
        return self.folder / json.loads(self.manifests[0].read_text())["csv_files"][0]

    def test_reuse_across_midnight_and_boolean_flags_without_running_cwam(self):
        frames, tracon = self.load(return_tracon=True)
        self.assertEqual([stamp for stamp, _ in frames], [self.start,
                         self.start + timedelta(minutes=5), self.end])
        # In CSV, "False" must not become a truthy string that blocks cell 2.
        self.assertTrue(all(rectangles == ((1., 2., 0., 1.),) for _, rectangles in frames))
        self.assertEqual(tracon, tuple(self.polygon))
        self.run.assert_not_called()

    def test_missing_csv_rejected_without_rebuilding(self):
        self.first_csv().unlink()
        with self.assertRaisesRegex(ValueError, "cannot read.*FL110"):
            self.load()
        self.run.assert_not_called()

    def test_missing_manifest_rejected_without_rebuilding(self):
        self.manifests[0].unlink()
        with self.assertRaisesRegex(ValueError, "cannot read.*manifest"):
            self.load()
        self.run.assert_not_called()

    def test_uncovered_horizon_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing snapshot.*00:10"):
            self.load(end=self.end + timedelta(minutes=5))
        self.run.assert_not_called()

    def test_settings_not_encoded_in_filename_are_checked(self):
        with self.assertRaisesRegex(ValueError, "settings differ.*min_cell_area_fraction"):
            self.load(options={"min_cell_area_fraction": 0.1})
        with self.assertRaisesRegex(ValueError, "settings differ.*altitudes_ft"):
            self.load(options={"altitudes_ft": [11000]})
        self.run.assert_not_called()

    def test_truncated_csv_rejected(self):
        path = self.first_csv()
        pd.read_csv(path).iloc[:1].to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "incomplete or inconsistent"):
            self.load()

    def test_invalid_boolean_rejected(self):
        path = self.first_csv()
        frame = pd.read_csv(path)
        frame["infeasible"] = ["broken", "False"]
        frame.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "cannot read"):
            self.load()

    def test_different_local_roi_rejected(self):
        result = list(self.roi.return_value)
        result[0] += 0.1
        self.roi.return_value = tuple(result)
        with self.assertRaisesRegex(ValueError, "reference data differs"):
            self.load(return_tracon=True)


if __name__ == "__main__":
    unittest.main()
