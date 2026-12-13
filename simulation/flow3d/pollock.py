"""Three-dimensional CPU Pollock tracker for full staggered pore velocities."""

import numpy as np

# Same status convention as the 2-D Pollock code. Only arrival at the chosen
# x face counts as success; a transverse or wrong-end exit is not an arrival.
SUCCESS, STAGNANT, OUTSIDE, LIMIT, SOURCE_INITIAL = 0, 1, 2, 4, 5


def _crossing_times(pos, lo, hi, vl, vr):
    """Analytic time to the outgoing face along each 1-D linear velocity."""
    slope = (vr - vl) / (hi - lo)
    v = vl + slope * (pos - lo)
    v = np.where(pos == hi, vr, np.where(pos == lo, vl, v))
    target = np.where(v > 0, hi, lo)
    out = np.where(v > 0, vr, vl)
    reaches = ((v > 0) & (out > 0)) | ((v < 0) & (out < 0))
    # Near-uniform velocities: form the log1p increment from displacement,
    # not from subtracting two nearly equal interpolated velocities.
    duration = np.full_like(pos, np.inf)
    span = np.zeros_like(pos)
    np.divide(target - pos, v, where=reaches, out=span)
    duration[reaches] = span[reaches]
    change = slope * span
    linear = reaches & (slope != 0) & (change != 0)
    near = linear & (np.abs(change) < .5)
    far = linear & ~near
    duration[near] = np.log1p(change[near]) / slope[near]
    duration[far] = (np.log(np.abs(out[far])) - np.log(np.abs(v[far]))) / slope[far]
    return duration, v, slope


def track_particles(case, starts_xyz, *, reverse=False, max_steps=None, save_paths=False,
                    source_mask=None):
    """Track an (n,3) array to the right x face, or to the left in reverse.

    `case` needs x/y/z_faces and vx/vy/vz in physical units. Array axes
    are z,y,x; particles are x,y,z. Times are infinite for failed paths.
    If source_mask is supplied, terminate at first entry into a marked cell
    instead of at an exterior plane (initial source cells have zero time).
    If save_paths, slice trajectory_xyz/time between successive offsets
    to recover each particle's cell crossings, including its starting point.
    """
    faces = [np.asarray(case[name + "_faces"], dtype=float) for name in "xyz"]
    for f in faces:
        if f.ndim != 1 or len(f) < 2 or not np.isfinite(f).all() or not np.all(np.diff(f) > 0):
            raise ValueError("each face axis must be finite and strictly increasing")
    size = np.array([len(f) - 1 for f in faces])
    nx, ny, nz = size
    velocity = [np.asarray(case["v" + name], dtype=float) for name in "xyz"]
    for vel, shape in zip(velocity, ((nz, ny, nx + 1), (nz, ny + 1, nx), (nz + 1, ny, nx))):
        if vel.shape != shape or not np.isfinite(vel).all():
            raise ValueError(f"expected finite staggered velocity of shape {shape}")
    vx, vy, vz = velocity
    points = np.array(starts_xyz, dtype=float, copy=True)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("starts_xyz must be a finite (n,3) array")
    if max_steps is None:
        max_steps = int(4 * size.prod() + 1)
    if not isinstance(max_steps, (int, np.integer)) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")

    low = np.array([f[0] for f in faces])
    high = np.array([f[-1] for f in faces])
    status = np.full(len(points), LIMIT, dtype=np.int32)
    elapsed = np.zeros(len(points))
    valid = ((points >= low) & (points <= high)).all(axis=1)
    status[~valid] = OUTSIDE
    cells = np.column_stack([
        np.minimum(np.searchsorted(f, points[:, d], side="right") - 1, size[d] - 1)
        for d, f in enumerate(faces)
    ])
    if source_mask is None:
        status[valid & (points[:, 0] == (low[0] if reverse else high[0]))] = SUCCESS
    else:
        source_mask = np.asarray(source_mask, dtype=bool)
        if source_mask.shape != (nz, ny, nx) or not source_mask.any():
            raise ValueError("source_mask must match the cell grid and contain a source")
        ids_inside = np.flatnonzero(valid)
        x, y, z = cells[ids_inside].T
        status[ids_inside[source_mask[z, y, x]]] = SOURCE_INITIAL
    active = np.flatnonzero(status == LIMIT)
    if save_paths:
        ids = [np.arange(len(points))]
        history = [points.copy()]
        times = [elapsed.copy()]

    for _ in range(max_steps):
        if not len(active):
            break
        cell = cells[active]
        x, y, z = cell.T
        lo = np.column_stack([f[cell[:, d]] for d, f in enumerate(faces)])
        hi = np.column_stack([f[cell[:, d] + 1] for d, f in enumerate(faces)])
        vl = np.column_stack([vx[z, y, x], vy[z, y, x], vz[z, y, x]])
        vr = np.column_stack([vx[z, y, x + 1], vy[z, y + 1, x], vz[z + 1, y, x]])
        if reverse:
            vl, vr = -vl, -vr
        pos = points[active]
        duration, v, slope = _crossing_times(pos, lo, hi, vl, vr)
        dt = duration.min(axis=1)
        moving = np.isfinite(dt)
        status[active[~moving]] = STAGNANT
        if not np.any(moving):
            break
        # Cross tied edges/corners in one step. Index the next cell
        # explicitly instead of adding a distance or time "nudge".
        dt[~moving] = 0.
        hit = (duration <= dt[:, None] * (1 + 32 * np.finfo(float).eps))
        scalar = slope * dt[:, None]
        factor = np.ones_like(scalar)
        use_exp = ~hit & (scalar != 0) & (v != 0)
        factor[use_exp] = np.expm1(scalar[use_exp]) / scalar[use_exp]
        updated = np.clip(pos + v * dt[:, None] * factor, lo, hi)
        updated = np.where(hit, np.where(v > 0, hi, lo), updated)
        cell += (hit * np.sign(v)).astype(int)
        points[active] = updated
        cells[active] = cell
        elapsed[active] += dt
        departed = ((cell < 0) | (cell >= size)).any(axis=1)
        if source_mask is None:
            reached = cell[:, 0] < 0 if reverse else cell[:, 0] >= nx
        else:
            reached = np.zeros(len(cell), dtype=bool)
            x, y, z = cell[~departed].T
            reached[~departed] = source_mask[z, y, x]
        status[active[departed]] = OUTSIDE
        status[active[reached]] = SUCCESS
        if save_paths:
            ids.append(active[moving])
            history.append(updated[moving])
            times.append(elapsed[active[moving]])
        active = active[moving & ~departed & ~reached]

    done = (status == SUCCESS) | (status == SOURCE_INITIAL)
    result = dict(travel_time=np.where(done, elapsed, np.inf),
                  end_xyz=points, status=status)
    if save_paths:
        paths = np.concatenate(ids)
        order = np.argsort(paths, kind="stable")
        result.update(
            trajectory_offsets=np.r_[0, np.bincount(paths, minlength=len(points)).cumsum()],
            trajectory_xyz=np.concatenate(history)[order],
            trajectory_time=np.concatenate(times)[order],
        )
    return result


def travel_time_grid(case, *, reverse=False, source_mask=None, max_steps=None):
    """Track cell centers to a plane or mask in batches, returning time and status grids."""
    centers = []
    for name in "xyz":
        f = np.asarray(case[name + "_faces"], dtype=float)
        if f.ndim != 1 or len(f) < 2:
            raise ValueError("each face axis must be a 1-D array with at least two values")
        centers.append((f[1:] + f[:-1]) / 2)
    x, y, z = centers
    times = np.empty((len(z), len(y), len(x)))
    status = np.empty(times.shape, dtype=np.int32)
    for start in range(0, times.size, 65536):
        chunk = slice(start, min(start + 65536, times.size))
        k, j, i = np.unravel_index(np.arange(chunk.start, chunk.stop), times.shape)
        seeds = np.column_stack([x[i], y[j], z[k]])
        res = track_particles(case, seeds, reverse=reverse,
                              source_mask=source_mask, max_steps=max_steps)
        times.ravel()[chunk] = res["travel_time"]
        status.ravel()[chunk] = res["status"]
    return times, status
