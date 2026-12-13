"""3-D CPU reference case: log conductivity, Darcy flow and Pollock particles."""

import numpy as np

from .hydraulic import generate_logk, solve_flow
from .pollock import track_particles, travel_time_grid

__all__ = ["generate_logk", "solve_flow", "track_particles", "travel_time_grid", "run_case"]


def _inlet_tracking(case, launch_factor, save_paths):
    """Use an area-uniform subgrid of each inlet face, not flux-weighted seeds."""
    if not isinstance(launch_factor, (int, np.integer)) or launch_factor < 1:
        raise ValueError("launch_factor must be a positive integer")
    nz, ny, _ = case["head"].shape
    y = (np.arange(ny * launch_factor) + .5) * (case["spacing"][1] / launch_factor)
    z = (np.arange(nz * launch_factor) + .5) * (case["spacing"][2] / launch_factor)
    yy, zz = np.meshgrid(y, z, indexing="xy")
    releases = np.column_stack([np.zeros(zz.size), yy.ravel(), zz.ravel()])
    if save_paths:
        tracks = track_particles(case, releases, save_paths=True)
    else:
        # Bound scratch memory independently of the total number of launches.
        tracks = dict(end_xyz=np.empty_like(releases), travel_time=np.empty(len(releases)),
                      status=np.empty(len(releases), dtype=np.int32))
        for start in range(0, len(releases), 32768):
            chunk = slice(start, start + 32768)
            group = track_particles(case, releases[chunk])
            for key, out in tracks.items():
                out[chunk] = group[key]
    t = tracks["travel_time"]
    fastest = int(np.argmin(t)) if np.isfinite(t).any() else -1
    if fastest < 0:
        path, times = np.empty((0, 3)), np.empty(0)
    elif save_paths:
        offsets = tracks["trajectory_offsets"]
        sl = slice(offsets[fastest], offsets[fastest + 1])
        path, times = tracks["trajectory_xyz"][sl], tracks["trajectory_time"][sl]
    else:
        winner = track_particles(case, releases[[fastest]], save_paths=True)
        path, times = winner["trajectory_xyz"], winner["trajectory_time"]
    tracks["outlet_xyz"] = tracks.pop("end_xyz")
    tracks.update(launch_factor=launch_factor, release_xyz=releases, fastest_id=fastest,
                  fastest_path_xyz=path, fastest_path_time=times)
    return tracks


def run_case(shape=(8, 12, 20), spacing=(1., 1., 1.), *, seed=123, std=0.8,
             correlation_length=2., porosity=0.3, head_left=1., head_right=0.,
             k_field=None, launch_factor=1, save_paths=True):
    """Produce a self-contained, pickle-free benchmark on the physical x faces.

    Supply k_field to bypass the synthetic logK generator (shape inferred).
    Each center is tracked both to the outlet and backward to the inlet.
    Each inlet face gets launch_factor**2 particles. With save_paths=False,
    only the fastest of these sampled paths is replayed and stored.
    """
    if k_field is None:
        k_field = np.exp(generate_logk(shape, spacing, seed=seed, std=std,
                                      correlation_length=correlation_length))
        meta = dict(seed=seed, std=std, correlation_length=correlation_length,
                    field_model="smoothed_gaussian_logk")
    else:
        meta = dict(field_model="provided")
    case = solve_flow(k_field, spacing, porosity=porosity, head_left=head_left,
                      head_right=head_right)
    case.update(meta, format_version=1)
    case.update(_inlet_tracking(case, launch_factor, save_paths))
    for key, reverse in (("arrival", True), ("exit", False)):
        times, status = travel_time_grid(case, reverse=reverse)
        case[key + "_time"] = times
        case[key + "_status"] = status
    return case
