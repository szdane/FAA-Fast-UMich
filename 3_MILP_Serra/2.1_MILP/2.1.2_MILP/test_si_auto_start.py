"""Automatic SI discrete-to-capsule starts, caching, and failure behavior."""
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

import milp_multiple_Debug_SI as si
from square_validation import solve_and_validate


class SIAutomaticStartTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name).resolve()
        self.output = self.root / 'output'
        self.input = self.root / 'flights.csv'
        pd.DataFrame([dict(acId='auto-start', entry_lat=si.DTW_LAT0, entry_lon=si.DTW_LON0,
            entry_alt=10000, entry_rectime='2023-12-22 12:00:00',
            exit_rectime='2023-12-22 12:05:00')]).to_csv(self.input, index=False)
        star = patch.object(si, 'STAR_FIXES', {'TEST': (si.DTW_LAT0, si.DTW_LON0, (10000, 10000))})
        star.start()
        self.addCleanup(star.stop)

    def run_cli(self, extra=(), *, weather=False):
        command = ['si', '--input', str(self.input), '--output-dir', str(self.output),
                   '--flights', '1', '--shape', 'square', '--horizon-minutes', '5',
                   '--time-limit', '5', '--warm-start-time-limit', '5', *extra]
        if not weather:
            command.append('--no-weather')
        with patch.object(sys, 'argv', command):
            si.main()
        summary = self.output / 'summary.json'
        return json.loads(summary.read_text()) if summary.exists() else None

    def test_bare_flag_generates_valid_start_and_reuses_it(self):
        summary = self.run_cli(['--warm-start'])
        warm = summary['warm_start']
        self.assertTrue(warm['generated'])
        self.assertTrue(warm['applied'])
        start = Path(warm['source'])
        self.assertEqual(start.name, 'start.json')
        self.assertEqual(start.parents[1], self.output / 'warm_starts')
        payload = json.loads(start.read_text())
        self.assertEqual(payload['metadata']['units'], 'metres_seconds')
        self.assertTrue(payload['validation']['passed'])
        with patch.object(si, 'generate_warm_start', side_effect=AssertionError('Must use cache')):
            reused = self.run_cli(['--warm-start'])
        self.assertEqual(reused['warm_start']['source'], str(start))
        self.assertFalse(reused['warm_start']['generated'])
        self.assertTrue(reused['warm_start']['applied'])

    def test_missing_explicit_path_generates_start_for_fixed_probe(self):
        start = self.root / 'custom' / 'start.json'
        summary = self.run_cli(['--warm-start', str(start), '--fix-trajectory'])
        self.assertTrue(start.exists())
        self.assertTrue(summary['warm_start']['generated'])
        self.assertEqual(summary['warm_start']['fixed_positions'], 6)
        self.assertAlmostEqual(summary['objective'], 0)

    def test_new_time_grid_gets_a_separate_cache(self):
        first = self.run_cli(['--warm-start'])
        first_path = Path(first['warm_start']['source'])
        original = first_path.read_bytes()
        second = self.run_cli(['--dt', '150', '--warm-start'])
        second_path = Path(second['warm_start']['source'])
        self.assertNotEqual(first_path, second_path)
        self.assertEqual(first_path.read_bytes(), original)
        self.assertEqual(json.loads(second_path.read_text())['metadata']['dt'], 150)

    def test_weather_is_loaded_once_and_constrains_both_models(self):
        start = datetime(2023, 12, 22, 12)
        rectangle = (43.0, 43.1, -83.4, -83.3)
        frames = [(start, (rectangle,)), (start + timedelta(minutes=5), (rectangle,))]
        polygon = ((-83.4, 42.1), (-83.2, 42.1), (-83.3, 42.3), (-83.4, 42.1))
        constrained = []
        def inspect_weather(model, *args, **kwargs):
            model.update()
            constrained.append(any(v.GenConstrName.startswith('weather_') for v in model.getGenConstrs()))
            return solve_and_validate(model, *args, **kwargs)
        with patch.object(si, 'load_weather_frames', return_value=(frames, polygon)) as load:
            with patch('square_validation.solve_and_validate', side_effect=inspect_weather):
                summary = self.run_cli(['--warm-start'], weather=True)
        load.assert_called_once()
        self.assertEqual(constrained, [True, True])
        generated = json.loads(Path(summary['warm_start']['source']).read_text())
        self.assertEqual(generated['metadata']['weather_scenario'], summary['weather_scenario'])

    def test_existing_incompatible_explicit_file_is_not_overwritten(self):
        start = self.root / 'old.json'
        content = json.dumps(dict(metadata={'units': 'degrees_feet'}, validation={'passed': True}))
        start.write_text(content)
        with patch.object(si, 'generate_warm_start') as generate:
            with self.assertRaisesRegex(ValueError, 'do not match'):
                self.run_cli(['--warm-start', str(start)])
            generate.assert_not_called()
        self.assertEqual(start.read_text(), content)

    @staticmethod
    def fail_discrete(model, *args, **kwargs):
        if args[5] == 'discrete-validation':
            return dict(solve_wall_seconds=0, cuts=0, rounds=[], validation=None)
        return solve_and_validate(model, *args, **kwargs)

    def test_no_valid_start_records_failure_and_continues_without_one(self):
        with patch('square_validation.solve_and_validate', side_effect=self.fail_discrete):
            summary = self.run_cli(['--warm-start'])
        warm = summary['warm_start']
        self.assertFalse(warm['applied'])
        self.assertFalse(warm['generation']['saved'])
        self.assertFalse(Path(warm['source']).exists())
        self.assertGreater(summary['solutions'], 0)

    def test_fixed_probe_requires_successful_generation(self):
        with patch('square_validation.solve_and_validate', side_effect=self.fail_discrete):
            with self.assertRaisesRegex(RuntimeError, 'Cannot fix a trajectory'):
                self.run_cli(['--warm-start', '--fix-trajectory'])
        self.assertFalse(list(self.output.rglob('start.json')))

    def test_unvalidated_incumbent_is_never_saved_or_applied(self):
        def failed_validation(model, *args, **kwargs):
            result = solve_and_validate(model, *args, **kwargs)
            if args[5] == 'discrete-validation':
                result['validation']['passed'] = False
            return result
        with patch('square_validation.solve_and_validate', side_effect=failed_validation):
            summary = self.run_cli(['--warm-start'])
        warm = summary['warm_start']
        self.assertFalse(warm['applied'])
        self.assertIn('did not pass', warm['generation']['reason'])
        self.assertFalse(Path(warm['source']).exists())

    def test_build_only_never_generates_or_solves(self):
        with patch.object(si, 'generate_warm_start') as generate:
            with patch('square_validation.solve_and_validate') as solve:
                self.run_cli(['--warm-start', '--build-only'])
            generate.assert_not_called()
            solve.assert_not_called()
        self.assertFalse(list(self.output.rglob('start.json')))


if __name__ == '__main__':
    unittest.main()
