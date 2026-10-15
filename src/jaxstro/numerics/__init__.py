# src/jaxstro/numerics/__init__.py
"""
Numerical utilities for the jaxstro ecosystem.

This subpackage collects small, JAX-native helpers that are broadly
useful across astrophysical codes, but not tied to any specific
domain (N-body, stellar evolution, hydro, etc.).

Submodules
----------
autodiff
    JVP, VJP, HVP, and curvature-product helpers.
compensated
    Compensated summation (Neumaier) and related helpers.
distributions
    Generic logpdf, CDF, and inverse-CDF kernels.
stats
    Log/exp-stable scalar ops and simple log-likelihood pieces.
interpolation
    1D interpolation and tabulated function helpers.
rootfinding
    Simple, JAX-friendly root-finding routines.
integration
    Lightweight quadrature and cumulative integral helpers.
quadrature
    Gaussian quadrature factory (Gauss-Legendre, Gauss-Hermite, Hermite basis).
random
    Explicit PRNG streams and resampling helpers.
grids
    Grid construction and conservative binning helpers.
regular_grid
    Static-rank regular-grid interpolation helpers.
special
    Stable special-function kernels and polynomial bases.
sampling
    Differentiable inverse-CDF (PPF) sampling primitives.
splines
    JAX-native 1D B-spline basis and evaluation helpers.
checks
    Numerical validation helpers (finiteness, monotonicity, ranges).
block_tridiagonal
    Block tridiagonal solves (block Thomas) with an implicit-adjoint VJP.
linear_algebra
    Small linear algebra convenience utilities.
meshes
    Structured 1D mesh and finite-volume helpers.
lagrangian_remap
    Split and merge of cells on a 1D Lagrangian (mass-coordinate) mesh.
optimization
    Loss, line-search, and convergence helpers.
ode
    Fixed-step ODE integration helpers.
operators
    Small PyTree linear operators.
rng
    PRNG key management helpers for JAX.
"""

import importlib
from typing import TYPE_CHECKING, Any

from . import (
    autodiff,
    checks,
    compensated,
    distributions,
    grids,
    integration,
    interpolation,
    kepler,
    lagrangian_remap,
    linear_algebra,
    meshes,
    ode,
    operators,
    optimization,
    quadrature,
    random,
    regular_grid,
    rng,
    rootfinding,
    sampling,
    special,
    splines,
    stats,
)
from .autodiff import (
    empirical_fisher_product,
    gauss_newton_product,
    hvp,
    jacobian_vector_product,
    jvp,
    vector_jacobian_product,
    vjp,
)
from .distributions import (
    lognormal_cdf,
    lognormal_logpdf,
    lognormal_ppf,
    normal_cdf,
    normal_logpdf,
    normal_ppf,
    powerlaw_cdf,
    powerlaw_logpdf,
    powerlaw_ppf,
    truncated_normal_cdf,
    truncated_normal_logpdf,
    truncated_normal_ppf,
)
from .grids import (
    bin_centers,
    conservative_rebin,
    geometric_bin_centers,
    geometric_bin_edges,
    log_grid,
)
from .interpolation import (
    NaturalCubicSpline1D,
    eval_cubic_spline,
    natural_cubic_spline_coeffs,
)
from .kepler import (
    KEPLER_STATUS_CONVERGED,
    KEPLER_STATUS_INVALID_INPUT,
    KEPLER_STATUS_MAX_STEPS,
    KEPLER_STATUS_NONFINITE_ITERATION,
    KEPLER_STATUS_SINGULAR_RADIUS,
    UniversalKeplerResult,
    universal_kepler_step,
)
from .linear_algebra import (
    add_diagonal_jitter,
    correlation_from_covariance,
    correlation_matrix,
    covariance_matrix,
    is_positive_definite,
    positive_definite_jitter,
    qr_solve,
    svd_solve,
    weighted_lstsq,
)
from .meshes import (
    CellNeighbors1D,
    FaceGeometry1D,
    Mesh1D,
    cell_neighbors_1d,
    cell_to_face_average,
    conservative_remap_1d,
    divergence_1d,
    face_geometry_1d,
    structured_edges_1d,
)
from .ode import (
    ODEResult,
    VerletResult,
    euler,
    euler_step,
    midpoint,
    midpoint_step,
    rk4,
    rk4_step,
    solve_fixed_step,
    velocity_verlet,
)
from .operators import (
    BlockDiagonalOperator,
    DenseOperator,
    DiagonalOperator,
    LinearOperator,
    ProductOperator,
    ScaledOperator,
    SumOperator,
    TransposeOperator,
    add,
    block_diag,
    compose,
    scale,
    transpose,
)
from .optimization import (
    LineSearchResult,
    armijo_backtracking,
    convergence_summary,
    gradient_inf_norm,
    huber_loss,
    objective_summary,
    pseudo_huber_loss,
    relative_step_norm,
    squared_loss,
)
from .quadrature import (
    clenshaw_curtis_nodes,
    gauss_hermite_nodes,
    gauss_laguerre_nodes,
    gauss_legendre_nodes,
    hermite_coefficients,
    hermite_e_basis,
)
from .random import (
    fold_in_stream,
    key_stream,
    residual_resample,
    seed_manifest,
    stratified_resample,
    systematic_resample,
)
from .hermite_grid import hermite_grid_eval, hermite_grid_interp, hermite_grid_nodes
from .regular_grid import bilinear_interp, regular_grid_interp, trilinear_interp
from .rootfinding import (
    DERIVATIVE_STATUS_ASSUMPTIONS_REJECTED,
    DERIVATIVE_STATUS_BRACKET_TOO_WIDE,
    DERIVATIVE_STATUS_CERTIFIED,
    DERIVATIVE_STATUS_NONFINITE,
    DERIVATIVE_STATUS_PRIMAL_FAILED,
    DERIVATIVE_STATUS_RESIDUAL_TOO_LARGE,
    DERIVATIVE_STATUS_SLOPE_ILL_CONDITIONED,
    PROPOSAL_HI_ENDPOINT,
    PROPOSAL_INVERSE_QUADRATIC,
    PROPOSAL_LO_ENDPOINT,
    PROPOSAL_MIDPOINT,
    PROPOSAL_NONE,
    PROPOSAL_SECANT,
    ROOT_STATUS_EXACT_HI,
    ROOT_STATUS_EXACT_INTERIOR,
    ROOT_STATUS_EXACT_LO,
    ROOT_STATUS_MAX_STEPS,
    ROOT_STATUS_MISSING_BRACKET,
    ROOT_STATUS_NONFINITE_EVALUATION,
    ROOT_STATUS_RUNNING,
    ROOT_STATUS_WIDTH_CONVERGED,
    BracketedRootResult,
    BracketedRootState,
    BracketHistory,
    BracketProposal,
    BracketState,
    ImplicitRootAssumptions,
    ImplicitRootCertificate,
    ImplicitRootResult,
    RootTrace,
    advance_bracketed_root,
    bisect_many,
    bracket_expand,
    implicit_bracketed_root,
    initialize_bracket,
    initialize_bracketed_root_state,
    map_safeguarded_bracketed_root,
    monotone_inverse_interp,
    newton_ppf,
    propose_bracketed,
    safeguarded_bracketed_root,
    update_bracket,
)
from .sampling import inverse_cdf_draw, stratified_uniform
from .special import (
    chebyshev_t_basis,
    laguerre_basis,
    legendre_basis,
    log_normalize,
    log_planck_lambda_cgs,
    log_planck_nu_cgs,
    normalize_log_weights,
    ocp_free_energy_pc00,
    ocp_free_energy_pc00_d1,
    ocp_free_energy_pc00_d2,
    planck_lambda_cgs,
    planck_nu_cgs,
    riccati_bessel_at_order,
    riccati_bessel_basis,
    riccati_seed_order,
    riccati_wronskian_residual,
)
from .splines import (
    BSpline1D,
    adaptive_open_uniform_knots,
    bspline_antiderivative,
    bspline_basis,
    bspline_derivative,
    bspline_design_matrix,
    bspline_eval,
    bspline_eval_deboor,
    bspline_integral,
    bspline_roughness_penalty,
    fit_bspline_lstsq,
    open_uniform_knots,
    tensor_product_design_matrix,
)
from .types import Array, ScalarFn

__all__ = [
    "Array",
    "ScalarFn",
    "autodiff",
    "compensated",
    "distributions",
    "stats",
    "interpolation",
    "natural_cubic_spline_coeffs",
    "eval_cubic_spline",
    "NaturalCubicSpline1D",
    "rootfinding",
    "kepler",
    "KEPLER_STATUS_CONVERGED",
    "KEPLER_STATUS_INVALID_INPUT",
    "KEPLER_STATUS_NONFINITE_ITERATION",
    "KEPLER_STATUS_SINGULAR_RADIUS",
    "KEPLER_STATUS_MAX_STEPS",
    "UniversalKeplerResult",
    "universal_kepler_step",
    "lane_emden",
    "LaneEmdenSolution",
    "solve_isothermal",
    "solve_polytrope",
    "polytrope_xi1",
    "PROPOSAL_NONE",
    "PROPOSAL_SECANT",
    "PROPOSAL_MIDPOINT",
    "PROPOSAL_LO_ENDPOINT",
    "PROPOSAL_HI_ENDPOINT",
    "PROPOSAL_INVERSE_QUADRATIC",
    "ROOT_STATUS_RUNNING",
    "ROOT_STATUS_EXACT_LO",
    "ROOT_STATUS_EXACT_HI",
    "ROOT_STATUS_EXACT_INTERIOR",
    "ROOT_STATUS_WIDTH_CONVERGED",
    "ROOT_STATUS_MISSING_BRACKET",
    "ROOT_STATUS_NONFINITE_EVALUATION",
    "ROOT_STATUS_MAX_STEPS",
    "DERIVATIVE_STATUS_CERTIFIED",
    "DERIVATIVE_STATUS_PRIMAL_FAILED",
    "DERIVATIVE_STATUS_ASSUMPTIONS_REJECTED",
    "DERIVATIVE_STATUS_NONFINITE",
    "DERIVATIVE_STATUS_RESIDUAL_TOO_LARGE",
    "DERIVATIVE_STATUS_SLOPE_ILL_CONDITIONED",
    "DERIVATIVE_STATUS_BRACKET_TOO_WIDE",
    "BracketState",
    "BracketHistory",
    "BracketedRootState",
    "BracketProposal",
    "RootTrace",
    "BracketedRootResult",
    "ImplicitRootAssumptions",
    "ImplicitRootCertificate",
    "ImplicitRootResult",
    "initialize_bracket",
    "initialize_bracketed_root_state",
    "update_bracket",
    "propose_bracketed",
    "advance_bracketed_root",
    "safeguarded_bracketed_root",
    "map_safeguarded_bracketed_root",
    "implicit_bracketed_root",
    "bracket_expand",
    "bisect_many",
    "newton_ppf",
    "monotone_inverse_interp",
    "integration",
    "jvp",
    "vjp",
    "jacobian_vector_product",
    "vector_jacobian_product",
    "hvp",
    "gauss_newton_product",
    "empirical_fisher_product",
    "quadrature",
    "random",
    "grids",
    "log_grid",
    "geometric_bin_edges",
    "bin_centers",
    "geometric_bin_centers",
    "conservative_rebin",
    "normal_logpdf",
    "normal_cdf",
    "normal_ppf",
    "lognormal_logpdf",
    "lognormal_cdf",
    "lognormal_ppf",
    "powerlaw_logpdf",
    "powerlaw_cdf",
    "powerlaw_ppf",
    "truncated_normal_logpdf",
    "truncated_normal_cdf",
    "truncated_normal_ppf",
    "gauss_legendre_nodes",
    "gauss_hermite_nodes",
    "gauss_laguerre_nodes",
    "clenshaw_curtis_nodes",
    "hermite_e_basis",
    "hermite_coefficients",
    "key_stream",
    "fold_in_stream",
    "seed_manifest",
    "systematic_resample",
    "stratified_resample",
    "residual_resample",
    "hermite_grid_eval",
    "hermite_grid_interp",
    "hermite_grid_nodes",
    "regular_grid",
    "regular_grid_interp",
    "bilinear_interp",
    "trilinear_interp",
    "sampling",
    "inverse_cdf_draw",
    "stratified_uniform",
    "special",
    "planck_lambda_cgs",
    "log_planck_lambda_cgs",
    "planck_nu_cgs",
    "log_planck_nu_cgs",
    "log_normalize",
    "normalize_log_weights",
    "ocp_free_energy_pc00",
    "ocp_free_energy_pc00_d1",
    "ocp_free_energy_pc00_d2",
    "legendre_basis",
    "chebyshev_t_basis",
    "laguerre_basis",
    "riccati_bessel_at_order",
    "riccati_seed_order",
    "riccati_bessel_basis",
    "riccati_wronskian_residual",
    "splines",
    "BSpline1D",
    "adaptive_open_uniform_knots",
    "bspline_antiderivative",
    "bspline_basis",
    "bspline_derivative",
    "bspline_design_matrix",
    "bspline_eval",
    "bspline_eval_deboor",
    "bspline_integral",
    "bspline_roughness_penalty",
    "fit_bspline_lstsq",
    "open_uniform_knots",
    "tensor_product_design_matrix",
    "checks",
    "lagrangian_remap",
    "linear_algebra",
    "meshes",
    "optimization",
    "ode",
    "operators",
    "weighted_lstsq",
    "qr_solve",
    "svd_solve",
    "covariance_matrix",
    "correlation_from_covariance",
    "correlation_matrix",
    "is_positive_definite",
    "add_diagonal_jitter",
    "positive_definite_jitter",
    "Mesh1D",
    "FaceGeometry1D",
    "CellNeighbors1D",
    "structured_edges_1d",
    "face_geometry_1d",
    "cell_neighbors_1d",
    "divergence_1d",
    "cell_to_face_average",
    "conservative_remap_1d",
    "LineSearchResult",
    "squared_loss",
    "huber_loss",
    "pseudo_huber_loss",
    "objective_summary",
    "armijo_backtracking",
    "gradient_inf_norm",
    "relative_step_norm",
    "convergence_summary",
    "ODEResult",
    "VerletResult",
    "euler_step",
    "midpoint_step",
    "rk4_step",
    "euler",
    "midpoint",
    "rk4",
    "solve_fixed_step",
    "velocity_verlet",
    "LinearOperator",
    "DenseOperator",
    "DiagonalOperator",
    "ScaledOperator",
    "SumOperator",
    "ProductOperator",
    "TransposeOperator",
    "BlockDiagonalOperator",
    "scale",
    "add",
    "compose",
    "transpose",
    "block_diag",
    "rng",
]
__version__ = "0.1.0"

# ADR 0015: lane_emden imports diffrax and optimistix, so it is loaded on first
# access rather than at package import.
_LAZY_LANE_EMDEN = frozenset(
    {"LaneEmdenSolution", "polytrope_xi1", "solve_isothermal", "solve_polytrope"}
)

if TYPE_CHECKING:
    from . import lane_emden
    from .lane_emden import (
        LaneEmdenSolution,
        polytrope_xi1,
        solve_isothermal,
        solve_polytrope,
    )


def __getattr__(name: str) -> Any:
    if name == "lane_emden" or name in _LAZY_LANE_EMDEN:
        module = importlib.import_module(f"{__name__}.lane_emden")
        return module if name == "lane_emden" else getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
