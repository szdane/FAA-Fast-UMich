"""SI weather projection, solver integration, and CLI checks without downloads."""
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from gurobipy import GRB, Model

import milp_multiple_Debug_SI as si
from cwam_milp import add_weather_constraints, project_weather_frames


class SIWeatherTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.block_entry = False
        self.flights = pd.DataFrame([dict(
            acId='weather-test', entry_lat=si.DTW_LAT0, entry_lon=si.DTW_LON0,
            entry_alt=10000, entry_rectime='2023-12-22 12:00:00',
            exit_rectime='2023-12-22 12:05:00')])
        self.star_patch = patch.object(si, 'STAR_FIXES',
            {'TEST': (si.DTW_LAT0, si.DTW_LON0, (10000, 10000))})
        self.star_patch.start()
        self.addCleanup(self.star_patch.stop)

    def runner(self, **kwargs):
        self.calls.append(kwargs)
        stamp = datetime.fromisoformat(kwargs['date'] + 'T' + kwargs['start_time'])
        end = datetime.fromisoformat(kwargs['date'] + 'T' + kwargs['end_time'])
        data = {}
        while stamp <= end:
            for level in ('FL110', 'FL350'):
                data[stamp, level] = pd.DataFrame([dict(
                    infeasible=self.block_entry and level == 'FL350',
                    min_lat=si.DTW_LAT0-0.01, max_lat=si.DTW_LAT0+0.01,
                    min_lon=si.DTW_LON0-0.01, max_lon=si.DTW_LON0+0.01)])
            stamp += timedelta(minutes=kwargs['step_minutes'])
        polygon = ((-83.4, 42.1), (-83.2, 42.1), (-83.3, 42.3), (-83.4, 42.1))
        return dict(flight_levels=['FL110', 'FL350'], data=data,
                    roi={'tracon': SimpleNamespace(exterior=SimpleNamespace(coords=polygon))})

    def build(self, mode='discrete-validation', **kwargs):
        model, result, context = si.build_model(
            self.flights, horizon_seconds=600, shape='square',
            separation_mode=mode, return_context=True, **kwargs)
        self.addCleanup(model.dispose)
        model.Params.OutputFlag = 0
        model.Params.TimeLimit = 5
        return model, result, context

    def test_projection_encloses_edges_and_interiors_with_correct_axes(self):
        # Include a wide cell with curved edges, a cell containing the origin,
        # and cells on each side of DTW. Interior probes are independent of
        # the edge subdivisions used by the projection routine.
        rectangles = [(42.0, 42.2, -86, -80), (42.2, 42.3, -83.4, -83.3),
                      (40, 40.2, -84, -83.8), (44, 44.2, -81, -80.8)]
        frames = [(datetime(2026, 9, 3), tuple(rectangles))]
        boxes = project_weather_frames(frames, si.latlon_to_xy,
                                        origin=(si.DTW_LAT0, si.DTW_LON0))[0][1]
        for rect, (xmin, xmax, ymin, ymax) in zip(rectangles, boxes):
            lat, lon = np.meshgrid(np.linspace(rect[0], rect[1], 83),
                                   np.linspace(rect[2], rect[3], 97))
            east, north = si.latlon_to_xy(lat, lon)
            self.assertTrue(np.all((east >= xmin) & (east <= xmax)))
            self.assertTrue(np.all((north >= ymin) & (north <= ymax)))
        self.assertGreater(boxes[-1][0], 0)  # east
        self.assertGreater(boxes[-1][2], 0)  # north

    def test_full_rounded_horizon_midnight_and_replay_fingerprint(self):
        model, result, context = self.build(dt=450)
        weather = si.add_weather_to_model(model, result, context,
            weather_start='2026-09-03T23:58:12Z', runner=self.runner)
        self.assertEqual([call['date'] for call in self.calls], ['2026-09-03', '2026-09-04'])
        self.assertEqual(self.calls[-1]['end_time'], '00:10')  # horizon rounds to 900 s
        self.assertTrue(all(call['return_data'] for call in self.calls))
        self.assertEqual(weather['reference'], datetime(2026, 9, 3, 23, 58, 12))
        other, other_result, other_context = self.build(dt=450)
        replay = si.add_weather_to_model(other, other_result, other_context,
            weather_start='2026-09-04T00:58:12Z', runner=self.runner)
        self.assertNotEqual(weather['metadata']['frames_sha256'], replay['metadata']['frames_sha256'])

    def test_both_separation_modes_block_entry_at_any_flight_level(self):
        for mode in ('capsule', 'discrete-validation'):
            for blocked in (False, True):
                with self.subTest(mode=mode, blocked=blocked):
                    self.block_entry = blocked
                    model, result, context = self.build(mode)
                    weather = si.add_weather_to_model(model, result, context, runner=self.runner)
                    model.optimize()
                    self.assertEqual(model.Status, GRB.INFEASIBLE if blocked else GRB.OPTIMAL)
                    self.assertEqual(weather['metadata']['constraint_groups'] > 0, blocked)

    def test_crossing_si_box_rejected_even_when_waypoints_are_clear(self):
        start = datetime(2026, 9, 3)
        with Model() as model:
            model.Params.OutputFlag = 0
            x = [model.addVar(lb=v, ub=v) for v in (-1000, 1000)]
            y = [model.addVar(lb=0, ub=0) for _ in x]
            add_weather_constraints(model, [x], [y], [0], [0, 299], start,
                [(start, ((-100, 100, -100, 100),))], epsilon=si.WEATHER_EPS_M)
            model.optimize()
            self.assertEqual(model.Status, GRB.INFEASIBLE)

    def test_missing_snapshot_stops_model_setup(self):
        def incomplete(**kwargs):
            result = self.runner(**kwargs)
            result['data'].pop(next(iter(result['data'])))
            return result
        model, result, context = self.build()
        with self.assertRaisesRegex(ValueError, 'Missing CWAM weather'):
            si.add_weather_to_model(model, result, context, runner=incomplete)

    def test_cli_weather_artifacts_and_no_weather_bypass(self):
        # Exercise the default-enabled weather CLI, metadata, CSV and metre
        # plot path. The CWAM runner is mocked; Gurobi solves a tiny model.
        loader = si.load_weather_frames
        reuse_requests = []
        self.block_entry = True
        def distant_weather(**kwargs):
            result = self.runner(**kwargs)
            for frame in result['data'].values():
                frame['min_lat'] += 1
                frame['max_lat'] += 1
            return result
        def offline_loader(*args, **kwargs):
            reuse_requests.append(kwargs.pop('reuse_existing', False))
            kwargs['runner'] = distant_weather
            return loader(*args, **kwargs)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            flights = root / 'input.csv'
            self.flights.to_csv(flights, index=False)
            output = root / 'weather'
            command = ['si', '--input', str(flights), '--output-dir', str(output),
                       '--flights', '1', '--horizon-minutes', '5', '--shape', 'square',
                       '--separation-mode', 'discrete-validation', '--time-limit', '5',
                       '--weather-start', '2026-09-03T19:00:00Z', '--plot', '--reuse-weather',
                       '--export-warm-start', str(root / 'start.json')]
            with patch.object(sys, 'argv', command), patch.object(si, 'load_weather_frames', offline_loader):
                si.main()
            self.assertTrue(reuse_requests[-1])
            summary = json.loads((output / 'summary.json').read_text())
            self.assertTrue(summary['weather'])
            self.assertEqual(summary['weather_scenario']['reference_utc'], '2026-09-03T19:00:00')
            self.assertEqual((output / 'trajectories.png').read_bytes()[:8], b'\x89PNG\r\n\x1a\n')
            self.assertEqual((output / 'weather_trajectories.gif').read_bytes()[:6], b'GIF89a')
            self.assertIn('f1_x_m', pd.read_csv(output / 'solution.csv').columns)
            frames = json.loads((output / 'weather_frames.json').read_text())
            self.assertEqual(frames['units'], 'm')
            self.assertTrue(frames['frames'][0]['rectangles'])
            self.assertIn('weather_scenario', json.loads((root / 'start.json').read_text())['metadata'])
            # A start from identical weather transfers between the methods;
            # a different replay timestamp must be rejected.
            target = ['si', '--input', str(flights), '--output-dir', str(root / 'target'),
                      '--flights', '1', '--horizon-minutes', '5', '--shape', 'square',
                      '--time-limit', '5', '--warm-start', str(root / 'start.json'),
                      '--weather-start', '2026-09-03T19:00:00Z']
            with patch.object(sys, 'argv', target), patch.object(si, 'load_weather_frames', offline_loader):
                si.main()
            self.assertTrue(json.loads((root / 'target' / 'summary.json').read_text())['warm_start'])
            target[-1] = '2026-09-03T20:00:00Z'
            with patch.object(sys, 'argv', target), patch.object(si, 'load_weather_frames', offline_loader):
                with self.assertRaisesRegex(ValueError, 'do not match'):
                    si.main()
            with patch.object(sys, 'argv', command[:1] + [
                    '--input', str(flights), '--flights', '1', '--horizon-minutes', '5',
                    '--build-only', '--no-weather']), patch.object(si, 'load_weather_frames') as fetch:
                si.main()
                fetch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
