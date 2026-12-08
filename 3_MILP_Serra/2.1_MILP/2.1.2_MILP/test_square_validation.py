import unittest

import numpy as np

from square_validation import active_corner_minimum, validate, add_square_sample, solve_and_validate


class SquareValidationTests(unittest.TestCase):
    def test_crossing_with_safe_endpoints(self):
        margin, alpha = active_corner_minimum([-2, 0, 0], [2, 0, 0], 1, 1)
        self.assertEqual(margin, 0)
        self.assertEqual(alpha, .5)

    def test_corner_and_vertical_events(self):
        self.assertAlmostEqual(active_corner_minimum([2, 0, 0], [0, 2, 0], 1, 1)[0], 1)
        self.assertAlmostEqual(active_corner_minimum([2, 0, 0], [0, 0, 2], 1, 1)[0], 1)
        self.assertLess(active_corner_minimum([1.5, 0, 0], [0, 0, 1.5], 1, 1)[0], 1)

    def test_stationary_and_anisotropic_units(self):
        self.assertEqual(active_corner_minimum([0, 0, 100], [0, 0, 100], .08, 100)[0], 1)
        self.assertEqual(active_corner_minimum([0, 0, 0], [0, 0, 0], 1, 1)[0], 0)

    def test_arrival_interval_checked_and_preentry_ignored(self):
        xyz = np.array([[[0, 0, 0], [0, 0, 0]], [[-2, 0, 0], [2, 0, 0]]])
        ends = np.array([[0, 1], [0, 1]])
        result = validate(xyz, ends, [0, 0], 1, 1)
        self.assertEqual(len(result['conflicts']), 1)
        self.assertTrue(validate(xyz, ends*0, [0, 1], 1, 1)['passed'])

    def test_exact_envelope_agrees_with_dense_upper_bound(self):
        rng = np.random.default_rng(412)
        times = np.linspace(0, 1, 10001)
        for _ in range(100):
            near, far = rng.uniform(-3, 3, (2, 3))
            exact, _ = active_corner_minimum(near, far, 1, 1)
            dense = np.max(np.abs(near + times[:, None]*(far-near)), axis=1).min()
            self.assertLessEqual(exact, dense+1e-12)
            self.assertLess(dense-exact, .001)

    def test_solver_refines_a_crossing_into_a_safe_trajectory(self):
        from gurobipy import Model
        model = Model()
        model.Params.OutputFlag = 0
        axes = [[model.addVars(2, lb=-10, ub=10) for _ in range(2)] for _ in range(3)]
        ends = [[model.addVar(lb=0, ub=0) for _ in range(2)] for _ in range(2)]
        for a in range(3):
            for k in range(2):
                model.addConstr(axes[a][0][k] == 0)
        model.addConstr(axes[0][1][0] == -2)
        model.addConstr(axes[0][1][1] == 2)
        model.addConstr(axes[1][1][0] == 0)
        model.addConstr(axes[1][1][1] >= 0)
        for k in range(2):
            model.addConstr(axes[2][1][k] == 0)
            add_square_sample(model, axes, ends, 0, 1, k, 1, 1, 1, f'test_{k}', True)
        model.setObjective(axes[1][1][1])
        result = solve_and_validate(model, axes, ends, [0, 0], 1, 1, 'discrete-validation', 10)
        self.assertGreater(result['cuts'], 0)
        self.assertTrue(result['validation']['passed'])
        self.assertAlmostEqual(axes[1][1][1].X, 4, delta=.01)


if __name__ == '__main__':
    unittest.main()
