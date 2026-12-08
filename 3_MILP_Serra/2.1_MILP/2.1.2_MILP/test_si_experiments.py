"""SI mode parity, physical separation, and shared-start transfer checks."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from gurobipy import GRB

from capsule_warm_start import apply_start, save_start
import milp_multiple_Debug_SI as si
from square_validation import solve_and_validate


class SIExperimentTests(unittest.TestCase):
    def setUp(self):
        self.star_patch = patch.object(si, 'STAR_FIXES',
                                       {'TEST': (si.DTW_LAT0, si.DTW_LON0, (10000, 10000))})
        self.star_patch.start()
        self.addCleanup(self.star_patch.stop)

    def flights(self, count=1):
        return pd.DataFrame([dict(acId=f'test{i}', entry_lat=si.DTW_LAT0,
                                  entry_lon=si.DTW_LON0, entry_alt=10000,
                                  entry_rectime='2023-12-22 12:00:00',
                                  exit_rectime='2023-12-22 12:05:00') for i in range(count)])

    def build(self, mode, count=1):
        model, result, context = si.build_model(self.flights(count), horizon_seconds=300,
                                                shape='square', separation_mode=mode,
                                                return_context=True)
        self.addCleanup(model.dispose)
        model.Params.OutputFlag = 0
        model.Params.TimeLimit = 5
        model.update()
        return model, result[3:], context

    def test_both_modes_enforce_si_entry_clearance(self):
        for mode in ('capsule', 'discrete-validation'):
            with self.subTest(mode=mode):
                model, _, _ = self.build(mode, count=2)
                model.optimize()
                self.assertEqual(model.Status, GRB.INFEASIBLE)
        self.assertAlmostEqual(si.SEP_HOR_M, 152.4)
        self.assertAlmostEqual(si.SEP_VERT_M, 30.48)

    def test_discrete_is_linear_and_positions_are_metres(self):
        discrete, axes, _ = self.build('discrete-validation')
        capsule, _, _ = self.build('capsule')
        self.assertEqual(discrete.NumQConstrs, 0)
        self.assertGreater(capsule.NumQConstrs, 0)
        self.assertAlmostEqual(axes[2][0][0].LB, 3048)
        self.assertIn('_x_m', axes[0][0][0].VarName)

    def test_tupledict_start_transfer_and_degree_rejection(self):
        discrete, axes, context = self.build('discrete-validation')
        experiment = solve_and_validate(discrete, axes, context['ends'], context['entry_indices'],
                                        si.SEP_HOR_M, si.SEP_VERT_M, 'discrete-validation', 5)
        self.assertTrue(experiment['validation']['passed'])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'start.json'
            metadata = dict(units='metres_seconds', formulation='si-unit-vector-v1')
            save_start(path, metadata, axes, context['ends'], context['fixes'], experiment['validation'])
            capsule, target, target_context = self.build('capsule')
            transfer = apply_start(capsule, path, metadata, target, target_context['ends'],
                                   target_context['fixes'], fixed_trajectory=True)
            self.assertEqual(transfer['fixed_positions'], 6)
            capsule.optimize()
            self.assertEqual(capsule.Status, GRB.OPTIMAL)
            self.assertAlmostEqual(capsule.ObjVal, 0)
            source = json.loads(path.read_text())
            source['metadata']['units'] = 'degrees_feet'
            path.write_text(json.dumps(source))
            with self.assertRaisesRegex(ValueError, 'do not match'):
                apply_start(capsule, path, metadata, target, target_context['ends'], target_context['fixes'])


if __name__ == '__main__':
    unittest.main()
