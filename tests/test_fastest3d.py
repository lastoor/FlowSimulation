"""Regression tests for multiresolution passive first arrivals."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from simulation.flow3d import generate_logk, solve_flow
from simulation.flow3d.fastest import fastest_inlet


class Fastest3DTests(unittest.TestCase):
    def test_uniform_and_unavailable_alternative(self):
        case = solve_flow(np.ones((2, 3, 4)), spacing=(.5, 2., 3.), porosity=.25)
        pt = fastest_inlet(case, factors=(1, 2), basins=3, refinements=0)
        self.assertEqual(pt["n_launched"], 30)
        self.assertEqual(pt["n_arrived"], 30)
        self.assertFalse(pt["has_alternative"])
        self.assertNotIn("alternative_path_time", pt)
        np.testing.assert_allclose(pt["grid_times"], 1.)
        np.testing.assert_allclose(pt["fastest_path_speed"], 2.)
        np.testing.assert_allclose(pt["fastest_path_xyz"][:, 0], 2 * pt["fastest_path_time"])
        self.assertEqual(len(pt["refinement_times"]), 0)

    def test_analytic_intermediate_points(self):
        case = solve_flow(np.ones((2, 2, 2)), porosity=.5)
        # dx/dt = 1+x, dy/dt = -y, dz/dt = 0.
        case["vx"][:] = [1., 2., 3.]
        case["vy"][:] = -np.arange(3.)[None, :, None]
        pt = fastest_inlet(case, factors=(1,), refinements=0)
        t = pt["fastest_path_time"]
        x, y, z = pt["fastest_path_xyz"].T
        np.testing.assert_allclose(x, np.expm1(t))
        np.testing.assert_allclose(y, y[0] * np.exp(-t))
        np.testing.assert_allclose(z, z[0])
        np.testing.assert_allclose(pt["fastest_path_speed"], np.hypot(1+x, y))
        np.testing.assert_allclose(pt["fastest_path_xyz"][::8], pt["fastest_crossing_xyz"])

    def test_refinement_retains_all_grid_winners(self):
        k = np.exp(generate_logk((6, 7, 10), seed=42, std=.55, correlation_length=1.8))
        case = solve_flow(k)
        pt = fastest_inlet(case, factors=(1, 2, 4), basins=8, refinements=5, separation=3.)
        self.assertEqual(pt["n_arrived"], pt["n_launched"])
        self.assertGreater(pt["n_launched"], 6 * 7 * (1 + 4 + 16))
        self.assertTrue(pt["has_alternative"])
        self.assertGreaterEqual(np.linalg.norm(pt["alternative_path_xyz"][0]
                                               - pt["fastest_path_xyz"][0]), 3.)
        self.assertLessEqual(pt["fastest_path_time"][-1], min(pt["grid_times"]))
        self.assertTrue((np.diff(pt["refinement_times"]) <= 0).all())
        self.assertAlmostEqual(pt["fastest_path_time"][-1], pt["refinement_times"][-1])
        self.assertLess(pt["reverse_relative_time_error"], 1e-10)
        self.assertLess(pt["reverse_start_error"], 1e-9)
        self.assertLess(pt["replay_relative_time_error"], 1e-12)

    def test_invalid_search(self):
        case = solve_flow(np.ones((2, 3, 5)))
        for bad in (dict(factors=()), dict(factors=(1, 0)), dict(basins=2),
                    dict(refinements=-1), dict(separation=np.inf)):
            with self.assertRaises(ValueError):
                fastest_inlet(case, **bad)

    def test_ensemble_cli(self):
        script = Path(__file__).resolve().parents[1] / "scripts/run_3d_ensemble.py"
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, str(script), "--shape", "4", "5", "8",
                            "--seed", "10", "--count", "2", "--output-dir", tmp,
                            "--factors", "1", "2", "--refinements", "2"],
                           cwd=tmp, check=True, capture_output=True)
            for seed in (10, 11):
                with np.load(Path(tmp) / f"flow_{seed}.npz", allow_pickle=False) as case:
                    self.assertEqual(case["seed"], seed)
                    self.assertEqual(case["vx"].shape, (4, 5, 9))
                    self.assertLess(case["relative_imbalance"], 1e-9)
                with np.load(Path(tmp) / f"pt_{seed}.npz", allow_pickle=False) as pt:
                    self.assertEqual(pt["seed"], seed)
                    np.testing.assert_array_equal(pt["grid_counts"], [20, 80])
                    np.testing.assert_allclose(pt["fastest_path_xyz"][[0, -1], 0], [0, 8])


if __name__ == "__main__":
    unittest.main()
