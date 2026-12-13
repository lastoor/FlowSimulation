"""Simulation package for LRP-FP analysis."""

from importlib import import_module

__version__ = "0.1.0"
__all__ = [
    "main", "grf_generation", "hydraulic", "particle_tracking", "path_finding",
    "utils", "config", "flow3d",
]


def __getattr__(name):
    # The independent SciPy 3-D workflow does not require Numba, PETSc or CUDA.
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(f".{name}", __name__)
    globals()[name] = module
    return module
