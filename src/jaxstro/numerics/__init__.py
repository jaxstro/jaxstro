# src/jaxstro/numerics/__init__.py
"""Numerical utilities for the jaxstro ecosystem.

This subpackage collects JAX-native numerical helpers that are broadly useful
across astrophysical codes and independent of any specific physical domain.
Import submodules from ``jaxstro.numerics`` (for example,
``from jaxstro.numerics import rootfinding``) or symbols from their owner
submodule (``from jaxstro.numerics.rootfinding import safeguarded_bracketed_root``).

Submodules
----------
autodiff
    JVP, VJP, HVP, and curvature-product helpers.
block_tridiagonal
    Block tridiagonal solves (block Thomas) with an implicit-adjoint VJP.
checks
    Numerical validation helpers (finiteness, monotonicity, ranges).
compensated
    Compensated summation (Neumaier) and related helpers.
distributions
    Generic logpdf, CDF, and inverse-CDF kernels.
gradient_estimators
    Unbiased gradients of expectations over discrete labels (measure-valued).
grids
    Grid construction and conservative binning helpers.
hermite_grid
    C1 tensor-product cubic Hermite interpolation on regular grids.
interpolation
    1D interpolation and tabulated function helpers.
kepler
    Universal-variable two-body Kepler propagation.
lagrangian_remap
    Split and merge of cells on a 1D Lagrangian (mass-coordinate) mesh.
lane_emden
    Polytropic and isothermal Lane-Emden structure solvers (loaded lazily).
linear_algebra
    Small linear algebra convenience utilities.
meshes
    Structured 1D mesh and finite-volume helpers.
ode
    Fixed-step ODE integration helpers.
operators
    Small PyTree linear operators.
optimization
    Loss, line-search, and convergence helpers.
random
    Explicit PRNG streams and resampling helpers.
regular_grid
    Static-rank regular-grid interpolation helpers.
rng
    PRNG key management helpers for JAX.
rootfinding
    Simple, JAX-friendly root-finding routines.
sampling
    Differentiable inverse-CDF (PPF) sampling primitives.
special
    Stable special-function kernels and polynomial bases.
splines
    JAX-native 1D B-spline basis and evaluation helpers.
stats
    Log/exp-stable scalar ops and simple log-likelihood pieces.
types
    Common type aliases for numerical code.
"""

import importlib
from typing import TYPE_CHECKING, Any

from . import (
    autodiff,
    block_tridiagonal,
    checks,
    compensated,
    distributions,
    gradient_estimators,
    grids,
    hermite_grid,
    interpolation,
    kepler,
    lagrangian_remap,
    linear_algebra,
    meshes,
    ode,
    operators,
    optimization,
    random,
    regular_grid,
    rng,
    rootfinding,
    sampling,
    special,
    splines,
    stats,
    types,
)

__all__ = [
    "autodiff",
    "block_tridiagonal",
    "checks",
    "compensated",
    "distributions",
    "gradient_estimators",
    "grids",
    "hermite_grid",
    "interpolation",
    "kepler",
    "lagrangian_remap",
    "lane_emden",
    "linear_algebra",
    "meshes",
    "ode",
    "operators",
    "optimization",
    "random",
    "regular_grid",
    "rng",
    "rootfinding",
    "sampling",
    "special",
    "splines",
    "stats",
    "types",
]
__version__ = "0.1.0"

# ADR 0015: lane_emden imports diffrax and optimistix, so it is loaded on first
# access rather than at package import.
if TYPE_CHECKING:
    from . import lane_emden


def __getattr__(name: str) -> Any:
    if name == "lane_emden":
        return importlib.import_module(f"{__name__}.lane_emden")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
