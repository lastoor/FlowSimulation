"""Conservative saturated single-phase flow on a uniform rectangular 3-D grid."""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg


def _grid_spacing(spacing):
    step = np.asarray(spacing, dtype=float)
    if step.shape != (3,) or not np.all(np.isfinite(step) & (step > 0)):
        raise ValueError("spacing must contain three finite positive values (dx, dy, dz)")
    return step


def generate_logk(shape, spacing=(1., 1., 1.), *, seed=123, std=0.8, correlation_length=2.):
    """Sample centered Gaussian-smoothed noise, not a 2-D field extruded along z.

    `shape` is (nz, ny, nx), `spacing` is (dx, dy, dz). Away from the
    reflecting edges the continuous smoothing kernel approximates a covariance
    proportional to exp(-r² / (2 correlation_length²)). The realized logK
    field is rescaled to the specified population standard deviation.
    """
    shape = np.asarray(shape)
    if shape.shape != (3,) or shape.dtype.kind not in "iu" or np.any(shape < 1):
        raise ValueError("shape must contain three positive integers (nz, ny, nx)")
    step = _grid_spacing(spacing)
    if not np.isfinite(std) or std < 0:
        raise ValueError("std must be finite and nonnegative")
    if not np.isfinite(correlation_length) or correlation_length < 0:
        raise ValueError("correlation_length must be finite and nonnegative")
    if std == 0:
        return np.zeros(shape)
    noise = np.random.default_rng(seed).standard_normal(shape)
    smooth = gaussian_filter(noise, sigma=correlation_length / (np.sqrt(2.) * step[::-1]))
    sigma = smooth.std()
    if sigma <= np.finfo(float).eps:
        raise ValueError("grid and correlation length give no resolvable variance")
    return (smooth - smooth.mean()) * (std / sigma)


def solve_flow(k_field, spacing=(1., 1., 1.), *, porosity=0.3, head_left=1., head_right=0.):
    """Return heads, Darcy flux densities and pore velocities on staggered faces.

    Cell arrays use (z,y,x) order. Boundary heads live on the *exterior*
    x faces. The other four faces have zero normal flux. Conductivity is
    scalar, piecewise constant per cell; porosity is a uniform scalar.
    """
    k = np.asarray(k_field, dtype=float)
    if k.ndim != 3 or not k.size or not np.all(np.isfinite(k) & (k > 0)):
        raise ValueError("k_field must be a nonempty finite positive (nz,ny,nx) array")
    step = _grid_spacing(spacing)
    if not np.isfinite(porosity) or not 0 < porosity <= 1:
        raise ValueError("porosity must be in (0, 1]")
    if not np.isfinite([head_left, head_right]).all() or head_left <= head_right:
        raise ValueError("require finite heads with head_left > head_right")
    nz, ny, nx = k.shape
    dx, dy, dz = step
    drop = head_left - head_right

    # Divide every conductance by the common cell volume. Each interior
    # face contributes a symmetric [g,-g;-g,g] block to the SPD matrix.
    ids = np.arange(k.size).reshape(k.shape)
    row, col, val = [], [], []
    diag = np.zeros_like(k)
    conductivities = []
    for axis, width in zip((2, 1, 0), step):
        left, right = [slice(None)] * 3, [slice(None)] * 3
        left[axis], right[axis] = slice(None, -1), slice(1, None)
        left, right = tuple(left), tuple(right)
        ka, kb = k[left], k[right]
        k_face = 2.0 / (1.0 / ka + 1.0 / kb)
        conductivities.append(k_face)
        g = k_face / width**2
        diag[left] += g
        diag[right] += g
        row.extend([ids[left].ravel(), ids[right].ravel()])
        col.extend([ids[right].ravel(), ids[left].ravel()])
        val.extend([-g.ravel(), -g.ravel()])

    # Half-cell transmissibilities at x=0 and x=L. Work in normalized
    # head so that adding a large constant datum does not change fluxes.
    rhs = np.zeros_like(k)
    rhs[:, :, 0] = 2 * k[:, :, 0] / dx**2
    diag[:, :, 0] += rhs[:, :, 0]
    diag[:, :, -1] += 2 * k[:, :, -1] / dx**2
    row.append(ids.ravel())
    col.append(ids.ravel())
    val.append(diag.ravel())
    mat = coo_matrix((np.concatenate(val), (np.concatenate(row), np.concatenate(col))),
                     shape=(k.size, k.size)).tocsr()

    initial = np.broadcast_to(1 - (np.arange(nx) + 0.5) / nx, k.shape)
    u, info = cg(mat, rhs.ravel(), x0=initial.ravel(), M=diags(1 / diag.ravel()),
                 rtol=1e-13, atol=0., maxiter=max(500, 20 * sum(k.shape)))
    if info != 0 or not np.isfinite(u).all():
        raise RuntimeError(f"3-D head solve failed to converge (CG info={info})")
    u = u.reshape(k.shape)
    qx = np.empty((nz, ny, nx + 1))
    qy = np.zeros((nz, ny + 1, nx))
    qz = np.zeros((nz + 1, ny, nx))
    qx[:, :, 0] = 2 * drop * k[:, :, 0] * (1 - u[:, :, 0]) / dx
    qx[:, :, -1] = 2 * drop * k[:, :, -1] * u[:, :, -1] / dx
    qx[:, :, 1:-1] = -drop * conductivities[0] * np.diff(u, axis=2) / dx
    qy[:, 1:-1, :] = -drop * conductivities[1] * np.diff(u, axis=1) / dy
    qz[1:-1, :, :] = -drop * conductivities[2] * np.diff(u, axis=0) / dz
    div = np.diff(qx, axis=2) / dx + np.diff(qy, axis=1) / dy + np.diff(qz, axis=0) / dz
    inflow = qx[:, :, 0].sum() * dy * dz
    outflow = qx[:, :, -1].sum() * dy * dz
    if not np.isfinite(div).all() or not inflow > 0:
        raise RuntimeError("invalid fluxes; check coefficient and grid scales")

    return dict(
        k_field=k, logk_field=np.log(k), head=head_right + drop * u,
        head_left=head_left, head_right=head_right, porosity=porosity,
        x_faces=np.arange(nx + 1) * dx, y_faces=np.arange(ny + 1) * dy,
        z_faces=np.arange(nz + 1) * dz, spacing=step,
        qx=qx, qy=qy, qz=qz, vx=qx / porosity, vy=qy / porosity, vz=qz / porosity,
        inflow=inflow, outflow=outflow, relative_imbalance=abs(inflow - outflow) / inflow,
        max_abs_divergence=np.abs(div).max(), all_vx_positive=bool(np.all(qx > 0)),
    )
