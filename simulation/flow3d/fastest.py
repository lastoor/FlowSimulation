"""Search the 3-D inlet for early purely advective arrivals."""

import numpy as np
from scipy.ndimage import minimum_filter

from . import _inlet_tracking
from .pollock import track_particles


def _replay(case, start, name, subdivisions=8):
    """Report the analytic curve, including subcell motion, not a chain of chords."""
    winner = track_particles(case, start[None, :], save_paths=True)
    xyz, time = winner["trajectory_xyz"], winner["trajectory_time"]
    if winner["status"][0] != 0:
        raise RuntimeError("winner replay failed")
    dt = np.diff(time)
    midpoint = (xyz[1:] + xyz[:-1]) / 2
    faces = [case[a + "_faces"] for a in "xyz"]
    i, j, k = [np.clip(np.searchsorted(f, midpoint[:, a], side="right") - 1, 0, len(f) - 2)
               for a, f in enumerate(faces)]
    vx, vy, vz = [case["v" + a] for a in "xyz"]
    left = np.column_stack([vx[k, j, i], vy[k, j, i], vz[k, j, i]])
    right = np.column_stack([vx[k, j, i+1], vy[k, j+1, i], vz[k+1, j, i]])
    lo = np.column_stack([f[idx] for f, idx in zip(faces, (i, j, k))])
    hi = np.column_stack([f[idx+1] for f, idx in zip(faces, (i, j, k))])
    # Within each cell, v_a(t) = v_a(0) exp(slope_a t).
    slope = (right - left) / (hi - lo)
    vel = left + slope * (xyz[:-1] - lo)
    elapsed = dt[:, None] * (np.arange(subdivisions) / subdivisions)
    exponent = slope[:, None, :] * elapsed[:, :, None]
    scale = np.ones_like(exponent)
    np.divide(np.expm1(exponent), exponent, out=scale, where=exponent != 0)
    points = xyz[:-1, None, :] + vel[:, None, :] * elapsed[:, :, None] * scale
    speed = np.linalg.norm(vel[:, None, :] * np.exp(exponent), axis=2)
    final_speed = np.linalg.norm(vel[-1] * np.exp(slope[-1] * dt[-1]))
    return {
        name + "_path_xyz": np.vstack([points.reshape(-1, 3), xyz[-1]]),
        name + "_path_time": np.r_[(time[:-1, None] + elapsed).ravel(), time[-1]],
        name + "_path_speed": np.r_[speed.ravel(), final_speed],
        name + "_crossing_xyz": xyz,
        name + "_crossing_time": time,
    }


def _basins(groups, factors, ny, nz, pitch, count):
    """Keep every grid winner, then add fast local minima >= one cell apart."""
    candidates = []
    for group, factor in zip(groups, factors):
        times = group["travel_time"].reshape(nz * factor, ny * factor)
        minima = np.isfinite(times) & (times == minimum_filter(times, size=3))
        local = np.flatnonzero(minima)
        candidates.extend((times.ravel()[idx], factor, idx, pos)
                          for idx, pos in zip(local, group["release_xyz"][local]))
    chosen = []
    for g in groups:
        idx = g["fastest_id"]
        if idx >= 0:
            chosen.append((g["release_xyz"][idx], g["travel_time"][idx]))
    for t, _, _, xyz in sorted(candidates, key=lambda row: row[:3]):
        if len(chosen) >= count:
            break
        if all(np.linalg.norm((xyz[1:] - other[1:]) / pitch) >= 1 for other, _ in chosen):
            chosen.append((xyz, t))
    if not chosen:
        raise RuntimeError("no sampled launch reached the outlet")
    return np.array([p for p, _ in chosen]), np.array([t for _, t in chosen])


def _search(case, groups, factors, basins, refinements, separation):
    nz, ny, _ = case["head"].shape
    pitch = case["spacing"][1:]
    starts, times = _basins(groups, factors, ny, nz, pitch, basins)
    winners = [g["fastest_id"] for g in groups]
    if min(winners) < 0:
        raise RuntimeError("at least one inlet grid has no arrivals")
    info = dict(grid_factors=factors,
                grid_counts=[len(g["status"]) for g in groups],
                grid_times=[g["travel_time"][i] for g, i in zip(groups, winners)],
                grid_winners_xyz=[g["release_xyz"][i] for g, i in zip(groups, winners)],
                n_basins=len(starts), separation_cells=separation)
    all_starts = [g["release_xyz"] for g in groups]
    all_times = [g["travel_time"] for g in groups]
    steps = np.array([(a, b) for a in range(-2, 3) for b in range(-2, 3) if a or b])
    best = []
    for level in range(1, refinements + 1):
        # Keep the best original start at each level. Reject rather than clip
        # out-of-range points so no artificial wall launches are introduced.
        offsets = pitch * steps / (max(factors) * 3**level)
        yz = starts[:, None, 1:] + offsets
        valid = ((yz > 0) & (yz < pitch * [ny, nz])).all(axis=2)
        xyz = np.column_stack([np.zeros(valid.sum()), yz[valid]])
        tested = track_particles(case, xyz)["travel_time"]
        all_starts.append(xyz)
        all_times.append(tested)
        costs = np.full(valid.shape, np.inf)
        costs[valid] = tested
        rows = np.arange(len(starts))
        arg = np.argmin(costs, axis=1)
        faster = costs[rows, arg] < times
        starts[faster, 1:] = yz[rows, arg][faster]
        times[faster] = costs[rows, arg][faster]
        best.append(times.min())
    releases = np.vstack(all_starts)
    arrivals = np.concatenate(all_times)
    first = np.argmin(arrivals)
    distance = np.linalg.norm((releases[:, 1:] - releases[first, 1:]) / pitch, axis=1)
    far = np.isfinite(arrivals) & (distance >= separation)
    info.update(n_launched=len(arrivals), n_arrived=int(np.isfinite(arrivals).sum()),
                refinement_times=np.array(best), basin_final_times=times,
                basin_final_xyz=starts, has_alternative=bool(far.any()))
    info.update(_replay(case, releases[first], "fastest"))
    if far.any():
        alt = np.argmin(np.where(far, arrivals, np.inf))
        info.update(_replay(case, releases[alt], "alternative"))
    reverse = track_particles(case, info["fastest_path_xyz"][-1:], reverse=True)
    if reverse["status"][0] != 0:
        raise RuntimeError("reverse check failed")
    info["reverse_start_error"] = np.linalg.norm(reverse["end_xyz"][0] - releases[first])
    info["reverse_relative_time_error"] = abs(reverse["travel_time"][0] / arrivals[first] - 1)
    info["replay_relative_time_error"] = abs(info["fastest_path_time"][-1] / arrivals[first] - 1)
    return info


def fastest_inlet(case, *, factors=(1, 4, 8), basins=64, refinements=6, separation=5.):
    """Search the inlet of a solve_flow case for the fastest sampled trajectory.

    Each factor f tests f×f subface centers on every inlet face. Each
    refinement searches a 5×5 neighborhood around each selected launch.
    Alternative means at least 'separation' cell widths away on the inlet,
    not necessarily a distinct streamtube for the entire crossing.
    """
    factors = tuple(factors)
    if not factors or any(not isinstance(f, (int, np.integer)) or f <= 0 for f in factors):
        raise ValueError("factors must be positive integers")
    if not isinstance(basins, (int, np.integer)) or basins < len(factors):
        raise ValueError("basins must be an integer at least as large as len(factors)")
    if not isinstance(refinements, (int, np.integer)) or refinements < 0:
        raise ValueError("refinements must be a nonnegative integer")
    if not np.isfinite(separation) or separation <= 0:
        raise ValueError("separation must be positive and finite")
    groups = [_inlet_tracking(case, f, False) for f in factors]
    return _search(case, groups, factors, basins, refinements, separation)
