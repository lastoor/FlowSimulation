"""CPU 3-D regression and analytic checks. No PETSc/GPU runtime required."""

import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from simulation.flow3d import generate_logk, run_case, solve_flow, track_particles, travel_time_grid
from simulation.flow3d.pollock import LIMIT, OUTSIDE, SOURCE_INITIAL, STAGNANT, SUCCESS


class Flow3DTests(unittest.TestCase):
    def test_uniform_full_length_and_half_cells(self):
        # Unit K, length 6, head drop 3, porosity 1/4: q=1/2, v=2.
        case = run_case((3, 4, 12), spacing=(.5, 1.3, 2.1), std=0, porosity=.25,
                        head_left=4., head_right=1.)
        x = (np.arange(12) + .5) * .5
        self.assertEqual(case["head"].shape, (3, 4, 12))
        np.testing.assert_allclose(case["head"][0, 0], 4 - x / 2)
        np.testing.assert_allclose(case["qx"], .5)
        np.testing.assert_allclose(case["vx"], 2.)
        np.testing.assert_allclose(case["vy"], 0., atol=1e-13)
        np.testing.assert_allclose(case["vz"], 0., atol=1e-13)
        np.testing.assert_allclose(case["arrival_time"][2, 3], x / 2)
        np.testing.assert_allclose(case["exit_time"][1, 0], (6 - x) / 2)
        np.testing.assert_allclose(case["travel_time"], 3.)
        np.testing.assert_allclose(case["inflow"], .5 * 4 * 1.3 * 3 * 2.1)
        self.assertTrue(case["all_vx_positive"])

    def test_series_resistance_and_single_cell_axis(self):
        k = np.array([1., 3., .1, 8.])
        dx = 2.
        q = 1. / np.sum(dx / k)
        case = run_case(k_field=k[None, None, :], spacing=(dx, 3., 1.), porosity=.4)
        np.testing.assert_allclose(case["qx"], q, rtol=1e-11)
        np.testing.assert_allclose(case["travel_time"], .4 * k.size * dx / q)
        one = run_case(k_field=np.full((2, 3, 1), 1.5), spacing=(3., 1., 1.))
        np.testing.assert_allclose(one["qx"], .5)
        np.testing.assert_allclose(one["head"], .5)

    def test_parallel_layers(self):
        k = np.broadcast_to(np.array([[.5, 1.], [2., 4.]])[:, :, None], (2, 2, 5))
        case = run_case(k_field=k, porosity=.25)
        np.testing.assert_allclose(case["travel_time"], (.25 * 25 / k[:, :, 0]).ravel())
        self.assertEqual(case["fastest_id"], 3)
        np.testing.assert_allclose(case["fastest_path_xyz"][:, 1:], 1.5)
        self.assertAlmostEqual(case["fastest_path_time"][-1], .25 * 25 / 4)

    def test_heterogeneous_conservation_and_round_trip(self):
        case = run_case((6, 7, 13), spacing=(.9, .5, 1.3), seed=5,
                        correlation_length=1.1, std=.9)
        self.assertLess(case["relative_imbalance"], 1e-10)
        self.assertTrue(np.all((case["head"] > 0.) & (case["head"] < 1.)))
        div = sum(np.diff(case["q" + axis], axis=dim) / width
                  for axis, dim, width in zip("xyz", (2, 1, 0), case["spacing"]))
        self.assertLess(np.max(np.abs(div)), 1e-10)
        self.assertGreater(np.abs(case["vz"]).max(), 1e-3)
        self.assertGreater(np.abs(case["vy"]).max(), 1e-3)
        np.testing.assert_array_equal(case["qy"][:, [0, -1], :], 0.)
        np.testing.assert_array_equal(case["qz"][[0, -1], :, :], 0.)
        for key in ("status", "arrival_status", "exit_status"):
            np.testing.assert_array_equal(case[key], SUCCESS)
        reverse = track_particles(case, case["outlet_xyz"], reverse=True)
        np.testing.assert_allclose(reverse["end_xyz"], case["release_xyz"], atol=2e-9)
        np.testing.assert_allclose(reverse["travel_time"], case["travel_time"], rtol=2e-10)
        offsets = case["trajectory_offsets"]
        np.testing.assert_allclose(case["trajectory_xyz"][offsets[:-1]], case["release_xyz"])
        np.testing.assert_allclose(case["trajectory_xyz"][offsets[1:] - 1], case["outlet_xyz"])
        np.testing.assert_allclose(case["trajectory_time"][offsets[1:] - 1], case["travel_time"])

    def test_generator_scaling_and_validation(self):
        params = dict(shape=(6, 5, 8), seed=44, std=1.5, correlation_length=1.2)
        logk = generate_logk(**params)
        np.testing.assert_array_equal(generate_logk(**params), logk)
        self.assertAlmostEqual(logk.std(), 1.5)
        self.assertAlmostEqual(logk.mean(), 0.)
        for axis in range(3):
            self.assertGreater(np.abs(np.diff(logk, axis=axis)).max(), 0.)
        for invalid in (np.ones((2, 4)), np.array([[[0.]]]), np.array([[[np.nan]]])):
            with self.assertRaises(ValueError):
                solve_flow(invalid)
        with self.assertRaises(ValueError):
            solve_flow(np.ones((2, 3, 4)), porosity=0.)
        with self.assertRaises(ValueError):
            generate_logk((2, 3, 4), spacing=(1, 0, 1))

    def test_dense_summary_matches_full_paths(self):
        params = dict(shape=(3, 4, 6), std=.8, seed=55, launch_factor=3)
        full = run_case(**params)
        summary = run_case(**params, save_paths=False)
        self.assertEqual(summary["release_xyz"].shape, (3 * 4 * 9, 3))
        self.assertNotIn("trajectory_xyz", summary)
        for key in ("release_xyz", "outlet_xyz", "travel_time", "status",
                    "fastest_id", "fastest_path_xyz", "fastest_path_time"):
            np.testing.assert_allclose(summary[key], full[key])
        with self.assertRaises(ValueError):
            run_case(shape=(2, 2, 2), launch_factor=0)

    def test_cli_npz(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "run_3d.py"
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "grid.npz"
            source = Path(tmp) / "k.npy"
            np.save(source, np.ones((2, 3, 7)))
            subprocess.run([sys.executable, str(script), "--k-field", str(source),
                            "--output", str(output)], cwd=tmp, check=True, capture_output=True)
            with np.load(output, allow_pickle=False) as data:
                self.assertEqual(data["vx"].shape, (2, 3, 8))
                self.assertEqual(data["vy"].shape, (2, 4, 7))
                self.assertEqual(data["vz"].shape, (3, 3, 7))
                np.testing.assert_allclose(data["travel_time"], .3 * 49)
                for key in data.files:
                    self.assertFalse(data[key].dtype.hasobject)


class Pollock3DTests(unittest.TestCase):
    def setUp(self):
        self.case = solve_flow(np.ones((2, 2, 2)), porosity=.5)

    def test_affine_velocity(self):
        # dx/dt = 1+x, dy/dt = -y, dz/dt = 0. Face crossing at ln 2.
        case = self.case
        case["vx"][:] = [1., 2., 3.]
        case["vy"][:] = -np.arange(3.)[None, :, None]
        res = track_particles(case, [[0., .9, .3]], save_paths=True)
        np.testing.assert_allclose(res["end_xyz"], [[2., .3, .3]])
        np.testing.assert_allclose(res["trajectory_time"], [0., np.log(2.), np.log(3.)])

    def test_corner_crossing(self):
        case = self.case
        case["vy"][:] = case["vz"][:] = 1.
        res = track_particles(case, [[.5, .5, .5]], save_paths=True)
        np.testing.assert_allclose(res["trajectory_time"], [0., .5, 1.5])
        np.testing.assert_allclose(res["end_xyz"], [[2., 2., 2.]])
        np.testing.assert_array_equal(res["status"], SUCCESS)

    def test_limits_and_nonarrivals(self):
        case = self.case
        res = track_particles(case, [[0., .5, .5], [-1., 1., 1.], [2., 1., 1.]], max_steps=1)
        np.testing.assert_array_equal(res["status"], [LIMIT, OUTSIDE, SUCCESS])
        np.testing.assert_array_equal(res["travel_time"], [np.inf, np.inf, 0.])
        case["vx"][:] = 0.
        res = track_particles(case, [[0., .5, .5]])
        np.testing.assert_array_equal(res["status"], STAGNANT)
        case["vz"][:] = 3.
        res = track_particles(case, [[0., .5, .5]])
        np.testing.assert_array_equal(res["status"], OUTSIDE)
        np.testing.assert_array_equal(res["travel_time"], np.inf)

    def test_source_mask_is_distinct_from_physical_boundary(self):
        mask = np.zeros((2, 2, 2), dtype=bool)
        mask[0, 0, 0] = True
        t, st = travel_time_grid(self.case, reverse=True, source_mask=mask)
        np.testing.assert_array_equal(st[0, 0], [SOURCE_INITIAL, SUCCESS])
        np.testing.assert_allclose(t[0, 0], [0., .5])
        self.assertTrue(np.isinf(t[1]).all())

    @unittest.skipUnless(importlib.util.find_spec("numba"), "legacy tracking API imports numba")
    def test_existing_grid_dispatch(self):
        from simulation.particle_tracking import first_arrival_time_grid

        mask = np.zeros((2, 2, 2), dtype=bool)
        mask[:, :, 0] = True
        params = dict(self.case, source_mask=mask)
        res = first_arrival_time_grid(params)
        np.testing.assert_allclose(res["arrival_time"][:, :, 1], .5)
        with self.assertRaises(ValueError):
            first_arrival_time_grid(dict(params, backend="gpu"))


if __name__ == "__main__":
    unittest.main()
