# FlowSimulation

FlowSimulation includes a 2-D flow and trajectory workflow and a CPU 3-D Darcy/Pollock reference solver for heterogeneous aquifers.

## 3-D Darcy flow and travel-time benchmark

Run from the repository root with NumPy and SciPy >= 1.12. The 3-D CLI
does not require PETSc, Numba, Taichi or a GPU. Coordinates start at zero.
Cell arrays use **(z, y, x)** order, while spacing and particle positions
use **(x, y, z)**. Use consistent length and time units throughout.

```bash
python scripts/run_3d.py --shape 8 10 18 --spacing 1 1 1 \
  --seed 123 --std 0.55 --correlation-length 1.8 --porosity 0.3 \
  --head-left 1 --head-right 0 --output output/reference3d.npz

# Same field, 64 x 64 subgrid per inlet face: 327,680 area-uniform launches.
# Retain all arrival data but only the fastest sampled trajectory.
python scripts/run_3d.py --shape 8 10 18 --seed 123 --std 0.55 \
  --correlation-length 1.8 --launch-factor 64 --summary-only \
  --output output/dense3d.npz

python -m unittest tests.test_flow3d
```

The generator smooths independent Gaussian noise along all three axes with
a Gaussian filter (reflecting extension); the specified correlation length
sets the target Gaussian covariance scale, not an exact finite-grid
covariance. It centers the sample and rescales its natural-log standard
deviation before exponentiation. Use `--std 0` for unit conductivity, or
`--k-field my_conductivity.npy` to supply a positive scalar K array instead.
This generator is **not** the legacy 2-D fBm generator.

The solver imposes fixed heads at the two **outer x faces** with half-cell
transmissibilities and zero normal flux on the other four boundaries. It
uses a seven-point finite-volume matrix with harmonic face conductivities
and Jacobi-preconditioned conjugate gradients. Flow must be from higher
left to lower right head. Reported `q` is Darcy flux density; `v=q/porosity`
is pore velocity with spatially constant porosity. Pollock trajectories
integrate a componentwise affine velocity inside each cell, crossing the
earliest face analytically. This is advection, not a model of dispersion.

```python
import numpy as np
from simulation.flow3d import run_case, track_particles, travel_time_grid

case = run_case(shape=(8, 10, 18), seed=123, std=.55, correlation_length=1.8)
sample = track_particles(case, [[0., 2.25, 3.1]], save_paths=True)
mask = np.zeros_like(case["head"], dtype=bool)
mask[:, :, 0] = True
times, status = travel_time_grid(case, reverse=True, source_mask=mask)
```

The CPU face-mode `simulation.particle_tracking.first_arrival_time_grid`
also accepts 3-D `logk_field`, `source_mask` and the face arrays below.
The legacy tracking package still imports Numba. A source-cell **mask**
returns zero inside its marked cells and stops on entry into the first
marked cell. It differs from tracking to the physical inlet plane, which
includes a half-cell transit for the first column in uniform flow.

### 3-D archive (NPZ, no pickle)

- `k_field`, `logk_field`, `head`, `arrival_time`, `exit_time`:
  `(nz, ny, nx)`. The times are from the x=0 plane to each center
  (backtracking) and from each center to the outlet, respectively.
- `x_faces`, `y_faces`, `z_faces`: increasing 1-D coordinates. The
  `qx/vx`, `qy/vy`, `qz/vz` pairs are full staggered arrays shaped
  `(nz, ny, nx+1)`, `(nz, ny+1, nx)`, `(nz+1, ny, nx)`.
- `release_xyz`, `outlet_xyz` (last position on failure), `travel_time`,
  `status`: one entry per launch, with y varying fastest. `fastest_id`
  indexes the earliest finite entry, or is -1 if none reached the outlet.
  `fastest_path_xyz/time` contain the corresponding cell crossings.
  Without `--summary-only`, slice `trajectory_xyz` and `trajectory_time`
  from `trajectory_offsets[i]` to `trajectory_offsets[i+1]` for launch i.
- Status codes in `status`, `arrival_status`, `exit_status`: 0 reached,
  1 stagnant, 2 outside or wrong boundary, 4 step limit, 5 initially
  in a source mask. Failed times are infinite.
- `inflow`, `outflow`, `relative_imbalance`, `max_abs_divergence` and
  `all_vx_positive` help check conservation and whether x is strictly
  increasing along each path. The tracker allows local flow reversal;
  an x-layered solver may not.

The fastest sampled path is not guaranteed to be the continuum minimum.
The releases are uniform in area, **not** a discharge-weighted population.
The reference solver is for moderate CPU grids; for a large launch count,
use `--summary-only` to process in batches. The output is not a
high-resolution continuum ground truth: compare trackers using the same
face interpolation, velocities, launch sites, and terminal planes.

### Comparing fastest sampled paths across realizations

For ten independent 80 × 80 × 100 cell fields, from the repository root:

```bash
OPENBLAS_NUM_THREADS=1 python scripts/run_3d_ensemble.py \
  --shape 80 80 100 --seed 123 --count 10 --std .55 --correlation-length 1.8 \
  --factors 1 4 8 --basins 64 --refinements 6 --separation 5 \
  --output-dir output/ensemble3d
python -m unittest tests.test_flow3d tests.test_fastest3d
```

This uses unit cells, boundary heads 1 and 0, and porosity 0.3. For seed
`s`, `flow_s.npz` holds the Darcy solution and generator parameters, not
center travel-time maps. The companion `pt_s.npz` holds the search results:

- `grid_factors`, `grid_counts`, `grid_times` and `grid_winners_xyz` describe
  each independent inlet subgrid. Factor f tests f × f subface centers on
  every inlet face. These grids are **not nested**: a finer one can miss
  a fast launch. The defaults test 6,400 + 102,400 + 409,600 positions.
- Start the local search at every grid winner, then add fast 3 × 3 local
  minima at least one inlet cell from previously selected points, up to
  64 starts. Test a 5 × 5 neighborhood at each step, retaining the current
  best and excluding out-of-domain and exact wall points. At refinement
  r = 1,…,6 the spacing is 1/(8 × 3^r) cells. `refinement_times` records
  the best time so far; `n_launched` and `n_arrived` count evaluations
  across the grids and refinements, excluding trajectory replay.
- `fastest_path_xyz`, `fastest_path_time` and `fastest_path_speed` use eight
  analytic time subintervals per face crossing; the final time is the
  fastest sampled arrival. Speed at a crossing uses the next cell, except
  at the outlet. `fastest_crossing_xyz` and `fastest_crossing_time` are the
  raw Pollock crossings. `reverse_start_error` and
  `reverse_relative_time_error` check backward replay.
- If `has_alternative`, the corresponding `alternative_*` arrays are for
  the fastest tested launch at least five cell widths away on the inlet.
  This diagnoses near ties between starts, not separation along the full
  trajectory. A small last refinement change does not exclude an untested,
  faster corridor elsewhere.

For an existing 3-D solution, use
`from simulation.flow3d.fastest import fastest_inlet` and call
`fastest_inlet(case)` with a `solve_flow` result. This reference is purely
advective; a Finsler path that can move across streamlines need not
coincide with any of these trajectories.

## What the 2-D workflow does
- Generates log-hydraulic conductivity fields with fractional Brownian motion (fBm)
- Solves hydraulic head using PETSc
- Computes face-centered Darcy velocity fields
- Computes least-resistance paths (LRP) with Dijkstra
- Computes fastest paths (FP) with particle tracking:
  - RK4 FP (Taichi) with cell/face velocity interpretation
  - RK45 on CPU/GPU with cell/face velocity interpretation
  - Pollock particle tracking on CPU with full face-centered velocity fields
- Runs Monte Carlo simulations in parallel across CPUs and GPUs

## Repository structure
- `simulation/`: core package (generation, flow solve, path finding, particle tracking)
- `scripts/run_gpu.py`: legacy monolithic runner (ancestor)
- `scripts/run.py`: current hybrid CPU+GPU Monte Carlo runner
- `tests/`: comparison and validation workflows

## Requirements
Typical runtime dependencies include:
- `numpy`, `scipy`
- `petsc4py`
- `numba`
- `taichi` (for RK4 GPU and Pollock GPU summary paths)
- Optional: CUDA-capable environment and `nvidia-smi`

Install the repository requirements with:

```bash
pip install -r requirements.txt
```

`requirements.txt` includes the core runtime packages plus comparison / visualization dependencies that are imported by scripts and tests. GPU-oriented packages such as `cupy` and `taichi` are included for environments that use those paths.

## Ergodicity concentration snapshots (macOS)
Run the local ensemble and four-figure PDF analysis with:

```bash
bash scripts/run_ergodicity_mac.sh
```

To regenerate only the four analysis PDFs from an existing `OUTPUT_DIR`, use `ANALYSIS_ONLY=1 bash scripts/run_ergodicity_mac.sh`. Set `CELL_X`, `CELL_Y`, `WINDOW_SIZE`, and `HIST_BINS` as needed.

The driver uses `~/.conda/envs/taichi/bin/python` by default. Set `PYTHON_BIN` to another environment's Python and `OUTPUT_DIR` to change the result directory. `NUM_REALIZATIONS`, `NUM_PARTICLES`, `T_STAR`, `LX`, `LY`, `LOGK_VARIANCE`, `SOURCE_WIDTH`, `SOURCE_HEIGHT`, `DX`, `DT`, `SEED`, `ANALYSIS_SEED`, `CELL_X`, `CELL_Y`, `WINDOW_SIZE`, and `HIST_BINS` override the driver defaults. `LX` and `LY` set the field dimensions in units of the integral scale (driver defaults: 40 and 20); each must be an integer multiple of `DX`, and the source must retain a 5-integral-scale buffer on all sides. `CELL_X` and `CELL_Y` select the ensemble histogram cell (driver defaults: 20 and 10). Additional arguments pass to `ergodicity_simulation.py`; run either Python script with `--help` for its full CLI.

The simulation writes `manifest.json`, `grid.npz`, and one `concentration_XXXX.npz` file per realization. Concentration is particle count per cell normalized so the expected initial concentration in the source is 1. The analysis reads only these saved files and writes four PDFs: `sample_realization.pdf`, `sample_histogram.pdf`, `ensemble_mean.pdf`, and `ensemble_variance.pdf`. The three maps show solid source and sample regions with a legend; the histogram shows only the concentration distribution and ensemble-mean legend. Map colorbars match plot height and include their tick labels inside the PDF bounds. Set `WINDOW_SIZE=3` or `5` in the driver (or `--window-size` in the analysis CLI) to average concentration over a centered 3-by-3 or 5-by-5 cell region for each realization; the full region must fit inside the grid. Set `HIST_BINS` (or `--hist-bins`) to override the histogram's automatic bin count. The ensemble maps show cellwise population mean and variance across realizations. These spatial and ensemble statistics are descriptive: a finite localized plume is spatially nonstationary, so their agreement or disagreement alone is not a formal ergodicity test.

PyPar2 checks face-grid uniformity before converting coordinates to float32 for Taichi. This permits fine uniform grids such as `LX=40 DX=0.05`, where float32 rounding otherwise makes adjacent face differences appear unequal.

## Run the new hybrid script
Use exactly one of `--std` or `--c`.

Zero-variance behavior:
- `--std 0` is valid and produces a uniform zero `logk_field`.
- `--c 0` is also valid and produces the same uniform zero `logk_field`.
- Downstream, `k_field = exp(logk_field)` is therefore uniform at `1.0` for this default zero-mean fBm path.

### Single size example
```bash
python scripts/run.py \
  --path_workdir /home1/binhaoli/FlowSimulation/output \
  --num_mc 10 \
  --field_size 100 \
  --hurst 0.25 \
  --std 6
```

### Multi-size example
```bash
python scripts/run.py \
  --path_workdir /home1/binhaoli/FlowSimulation/output \
  --num_mc 10 5 \
  --field_size 100 200 \
  --hurst 0.25 \
  --std 6 \
  --cpu_workers 8 \
  --gpu_workers 2 \
  --seed 123 \
  --num_trial 50
```

## CLI reference (`scripts/run.py`)
- `--path_workdir` (required): output root
- `--num_mc` (required): list of MC counts (same length as `--field_size`)
- `--field_size` (required): list of grid sizes
- `--hurst` (required): Hurst exponent
- `--minpadding`: fBm embedding padding (default `0`)
- `--std` or `--c`: choose one to parameterize fBm scale
- `--cpu_workers`: max CPU worker processes
- `--gpu_workers`: max GPU worker processes (auto-detect visible GPUs if omitted)
- `--seed`: base seed for reproducibility
- `--num_trial`: max retries per MC realization

## Output layout
For each field size `L`, outputs are written under:
- `hurst{H}_size{L}/main_output`
- `hurst{H}_size{L}/path`
- `hurst{H}_size{L}/logk_field`

Main summary file per size:
- `main_output/mainOutput_size{L}.npz`

Per-MC file:
- `main_output/mainOutput_size{L}_mcXXXX.npz`

## Notes
- If GPU RK4 tracking fails on a realization, the workflow falls back to CPU RK45 tracking.
- PETSc solve failures or invalid trajectories trigger retry logic up to `--num_trial`.
- For generic Gaussian random fields built directly from `GaussianRandomFieldCircEmbed`, using `ExpCov(sigma=0)` returns the configured mean field exactly.

## Particle-Tracking Summary API
- `simulation.particle_tracking.particle_tracking_summary(params)` is the high-level entrypoint for travel-time-oriented particle tracking.
- New common options:
  - `backend`: `"cpu"` or `"gpu"`
  - `method`: `"pollock"`, `"rk45"`, or `"rk4"`
  - `tracking_mode`: `"trajectory"` or `"arrival"`
  - `stop_mode`: `"first"`, `"fraction"`, or `"full_btc"`
  - `arrival_fraction`: fraction of released particles for `stop_mode="fraction"`
  - `save_trajectories`: whether to attach the selected trajectories to the summary output
  - `return_fastest`: whether to include the fastest-path payload directly in the returned summary
- `particle_tracking_summary(params)` is now the canonical high-level API for both fastest-path and arrival/BTC workflows.
- The existing low-level APIs such as `particle_tracking_cpu(...)` and `fastest_trajectory(...)` remain unchanged for compatibility, but new code should prefer the summary API.
- Current method/backend support:
  - `method="pollock"` with `backend="cpu"` or `backend="gpu"`
  - `method="rk45"` with `backend="cpu"` or `backend="gpu"`
  - `method="rk4"` with `backend="gpu"`
- If `method` is omitted, the summary API defaults to `rk45` on CPU and `rk4` on GPU.
- The GPU summary paths for `rk4` and `pollock` use Taichi and are optimized for arrival metrics; trajectory replay is currently limited to selected particles and not the full breakthrough-curve population.
- The main simulation/runtime flow now consumes the summary result directly instead of tracking everything and then calling a separate fastest-path reduction helper.

## Grid First-Arrival API
- `simulation.particle_tracking.first_arrival_time_grid(params)` computes a first-arrival-time field with the same shape as `logk_field`.
- It releases one particle at each cell center, traces backward through the reversed velocity field, and records the time when the path first enters `source_mask`.
- Cells inside `source_mask` return `0.0`; cells that do not reach the source return `np.inf`.
- The v1 backend uses Pollock tracking with `backend="gpu"` by default and falls back to CPU unless `fallback_to_cpu=False`.
- Face-mode inputs use Pollock-native full staggered arrays: `x_faces`, `y_faces`, `vx (ny, nx+1)`, and `vy (ny+1, nx)`.
- Cell-mode inputs accept `x`, `y`, and cell-centered `vx`/`vy` shaped like `logk_field`; they are converted to full face fields internally.

Example:
```python
result = particle_tracking.first_arrival_time_grid({
    "logk_field": logk_field,
    "source_mask": source_mask,
    "x_faces": x_faces,
    "y_faces": y_faces,
    "vx": vx_face,
    "vy": vy_face,
    "velocity_location": "face",
    "backend": "gpu",
})
arrival_time = result["arrival_time"]
```

## Velocity Field Location Convention
- `velocity_location="cell"`: `vx`/`vy` are treated as cell-centered and interpolated bilinearly.
- `velocity_location="face"`: `vx`/`vy` are treated with coordinate-wise face interpolation (`vx` along x-faces, `vy` along y-faces), consistent with `simulation/particle_tracking/rk4_fp.py`.
- In face mode, `x` and `y` are interpreted as cell-center coordinates; face coordinates are derived by midpoint/extrapolation.
- RK45 optional face-mode inputs:
  - `x_cell_centers`
  - `y_cell_centers`
  - if omitted, RK45 uses `x` and `y` as the center arrays.
- RK45 CPU/GPU now use the full Dormand-Prince embedded pair for error control, including the final `k7` stage used by the 4th-order estimate.
- Accepted RK45 steps that cross `right_x` are now clipped against the pre-step state, so the recorded endpoint and travel time land on the actual first crossing.
- Backward compatibility: default remains `velocity_location="cell"`, so existing callers continue to work without changes.

## Pollock Backend
- `simulation.particle_tracking.particle_tracking_pollock(params)` is available as a first-class particle-tracking backend.
- `simulation.particle_tracking.particle_tracking_summary(params)` also supports `method="pollock", backend="gpu"` for Taichi-based arrival/summary execution with optional replay of selected trajectories.
- The CPU implementation now lives in `simulation/particle_tracking/pollock_cpu.py`, with shared Pollock constants/input parsing in `simulation/particle_tracking/pollock_core.py`.
- Pollock requires explicit face coordinates and full staggered face velocities:
  - `x_faces`: shape `(nx + 1,)`
  - `y_faces`: shape `(ny + 1,)`
  - `vx`: shape `(ny, nx + 1)`
  - `vy`: shape `(ny + 1, nx)`
- The expected velocity input matches `simulation.hydraulic.compute_velocity(..., output_location="face", face_output="full")`.
- Pollock returns the same batched trajectory contract as RK45: `px, py, pt, L, st`, so `fastest_trajectory(...)` works without adapters.
- Low-level helpers `pollock_step(...)` and `trace_pathline(...)` remain available for direct analytical tracing.
- CPU Pollock now splits arrival-only and trajectory modes internally: arrival summaries avoid dense `(n_particles, max_points)` path storage, while the legacy tuple API still returns full paths.
- GPU Pollock now tracks each particle to completion inside a single Taichi kernel launch instead of looping step-by-step from Python.
- Pollock capture at `right_x` is now handled analytically inside the per-cell step, so particles stop exactly on an in-cell target boundary instead of being linearly clipped afterward.
- If Taichi GPU initialization fails, Pollock GPU now emits a warning before falling back to the Taichi CPU backend.
- The Taichi Pollock helper functions have also been refactored to avoid unsupported early returns inside `@ti.func`, which is required for Taichi 1.6 compatibility.
- GPU Pollock summary results now mask non-success particle times before arrival ordering / fastest-particle selection, so failed particles cannot be incorrectly reported as zero-time “fastest” arrivals.
- GPU Pollock summary now also supports snapshot capture through `snapshot_mode` / `snapshot_times`; physical snapshot times are handled in one pass, while `dt_interval` and `fraction_of_first_arrival` use a first pass to resolve absolute times before rerunning with snapshot buffers attached.

Example:
```python
from simulation import hydraulic, particle_tracking

vx_face, vy_face = hydraulic.compute_velocity(
    K, x_centers, y_centers, h,
    output_location="face",
    face_output="full",
)

params = {
    "x_faces": x_faces,
    "y_faces": y_faces,
    "vx": vx_face,
    "vy": vy_face,
    "seeds_x": seeds_x,
    "seeds_y": seeds_y,
    "right_x": x_faces[-1],
}
px, py, pt, L, st = particle_tracking.particle_tracking_pollock(params)
best = particle_tracking.fastest_trajectory(px, py, pt, L, st)
```

## PAR2 Comparison Workflow
- `tests/Compare_PAR2_Py/compare.py` now includes Pollock CPU and Pollock GPU as separate solver entries alongside PAR2, RK45 CPU/GPU, RK4 FP, and optional MODPATH7.
- New CLI control:
  - `--no-pollock`: skip both Pollock backends while leaving the other solvers enabled.
  - `--no-pollock-cpu`: skip only Pollock CPU.
  - `--no-pollock-gpu`: skip only Pollock GPU.
- The comparison script still uses trimmed `QXX`/`QYY`-style arrays for PAR2/RK45/RK4 plotting and file outputs, but it now reconstructs Pollock inputs internally:
  - `x_faces`, `y_faces`
  - `vx_full (ny, nx + 1)`
  - `vy_full (ny + 1, nx)`
- Pollock CPU and Pollock GPU now run through `particle_tracking_summary(...)` and save/plot their fastest-path results independently.
- Pollock results are now included in:
  - console travel-time summaries as `Pollock CPU` and `Pollock GPU`
  - saved `.npz` outputs as `pollock_cpu_x`, `pollock_cpu_y`, `pollock_cpu_time`, `pollock_gpu_x`, `pollock_gpu_y`, `pollock_gpu_time`
  - saved reconstructed inputs as `pollock_x_faces`, `pollock_y_faces`, `pollock_vx_full`, `pollock_vy_full`
  - figure overlays and synthetic-case evaluation metrics
- Example:

```bash
python tests/Compare_PAR2_Py/compare.py --test-case synthetic --no-par2 --no-rk45-gpu
```

## Hydraulic Grid Options
- `simulation.hydraulic.get_spacing_and_faces(coord_centers)` is the shared helper used to infer cell widths and face spacings from 1D cell-center coordinates.
- `solve_head(..., spacing_mode="uniform")` keeps the current live solver behavior with uniform `dx=1/nx`, `dy=1/ny`.
- `solve_head(..., spacing_mode="center_faces")` uses `get_spacing_and_faces(x)` and `get_spacing_and_faces(y)` for coordinate-derived spacing in PETSc assembly.
- `compute_velocity(..., output_location="face", face_output="trimmed")` returns per-cell right/top-face arrays with shape `(ny, nx)`.
- `compute_velocity(..., output_location="face", face_output="full")` returns staggered full face arrays `vx_face (ny, nx+1)` and `vy_face (ny+1, nx)`.
- `compute_velocity(..., align_with_modflow=True)` zeros the outer right/top faces to match MODFLOW `QXX/QYY`; `False` preserves the computed boundary face fluxes.
- `compute_velocity(..., output_location="cell")` now averages the full left/right and bottom/top face arrays for every cell.

## MODFLOW vs PETSc Comparison CLI
- `tests/Compare_Modflow_PETSc/test_compare_modflow_petsc.py` can now be run directly with CLI options instead of only through `unittest`.
- Supported runtime controls include:
  - `--num-pt`
  - `--dh`
  - `--rtol`, `--atol`, `--max-it`
  - `--output-location {face,cell}`
  - `--align-with-modflow-velocity` / `--no-align-with-modflow-velocity`
  - `--spacing-mode {uniform,center_faces}`
  - `--face-output {trimmed,full}`
  - `--skip-figures`
  - `--out-dir`
- Default direct-run behavior is kept compatible with the old test path: `output_location="face"`, `align_with_modflow=True`, `spacing_mode="uniform"`, and `face_output="trimmed"`.
- Example:

```bash
python tests/Compare_Modflow_PETSc/test_compare_modflow_petsc.py \
  --dh 0.02 \
  --spacing-mode center_faces \
  --output-location face \
  --face-output full
```

## Possible issues
- Taichi-backed tests share process-wide initialization state, so fallback tests must clear the shared initialization sentinel when mocking startup. The PyPar2 and Pollock backends still cannot safely switch Taichi architectures within one process after initialization.
- The ergodicity figure compares a whole-domain spatial summary with an ensemble histogram at one cell. A localized plume is spatially nonstationary, so these descriptive statistics are not by themselves a formal test of concentration ergodicity.
- `requirements.txt` includes optional GPU-oriented packages such as `cupy` and `taichi`; these may require environment-specific installation steps on machines without compatible GPU support.

1. `solve_head` still defaults to `spacing_mode="uniform"` for backward compatibility; callers must opt in to `spacing_mode="center_faces"` to use coordinate-derived spacing.
2. Boundary gradients in `compute_velocity` are still one-sided; higher-order boundary discretization remains a separate improvement.
3. Particle-tracking solvers do not yet share one unified velocity-input abstraction: RK45 CPU/GPU support both cell-centered and face-centered velocity interpretation, RK4/Taichi also supports both modes through its own packed velocity-field representation, while Pollock is face-only and requires explicit full staggered face arrays.
4. GPU particle tracking is currently split across two stacks: RK45 GPU uses `numba.cuda`, while RK4 GPU uses `taichi`. This means different runtime dependencies, initialization behavior, debugging workflows, and likely different performance/portability characteristics.
5. The method/backend support matrix is still asymmetric: `pollock` now supports CPU and GPU, `rk45` supports CPU and GPU, but `rk4` is still exposed as GPU-only. A longer-term cleanup would make CPU/GPU availability consistent across all three methods.
6. Pollock’s public API is still more specialized than RK45/RK4: it consumes `x_faces`, `y_faces`, and full staggered face velocities directly, while RK45/RK4 use the more generic `x/y + vx/vy (+ velocity_location)` interface. A shared adapter layer would reduce this split.
7. `tracking_mode="arrival"` is now implemented efficiently for Pollock CPU/GPU, but not all underlying implementations are fully optimized for arrival-only workloads yet. In particular, the current RK45 GPU summary path still wraps the existing full-trajectory CUDA kernel, so memory use is not yet minimized there.
8. GPU RK4/Taichi and GPU Pollock/Taichi trajectory replay are still limited compared with the CPU tuple-based paths: they are currently intended for selected trajectories rather than full-trajectory retention for the entire particle population.
9. The end-to-end Monte Carlo flow in `simulation/main.py` still assumes a fastest-trajectory workflow for FP geometry checks. The new arrival/fraction/full-BTC summary modes exist, but the main simulation loop is not yet fully redesigned around breakthrough-curve analysis.
10. The legacy tuple-returning particle-tracking APIs and `fastest_trajectory(...)` helper still exist for compatibility, so there is still some duplication in the public surface even though the live runtime flow now uses the direct-return summary path.
11. Pollock still treats “captured at `right_x`” and “exited the domain through another boundary” under the same success status code. Arrival summaries still use travel-time/selection logic correctly, but a future cleanup could separate those outcomes more explicitly.
12. Pollock accuracy can degrade on highly oscillatory velocity fields because it assumes approximately linear velocity variation within each cell. A planned future improvement is “virtual subcell Pollock”: subdivide each coarse cell into smaller physical subcells, resample the staggered face velocities onto the refined grid, and then run the existing Pollock solver on that refined field. For strongly sub-cell-varying fields, RK45/RK4 should still be treated as the more reliable reference family.
