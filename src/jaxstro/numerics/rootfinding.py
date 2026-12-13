# src/jaxstro/numerics/rootfinding.py
"""
Simple 1D root-finding helpers for JAX.

These are minimal, JAX-native solvers intended for scalar monotone
functions (bisection) or well-behaved functions with good initial
guesses (Newton). For large systems or more sophisticated solves,
prefer optimistix / lineax.

Iterative functions use fixed-length ``lax.scan`` and compose with ``jit`` and
``vmap``. Differentiability is solver-specific: branch-selected bracketing
methods are value-first and do not provide implicit-root derivatives.

Usage:
    @jax.jit
    def solve(a, b):
        return bisect(lambda x: x**2 - 2.0, a, b)

    # Works with vmap
    jax.vmap(solve)(a_arr, b_arr)

    # Use Newton when a validated smooth iterative derivative is required.
"""

from typing import Any, Callable, NamedTuple, Optional, Union

import jax
import jax.lax as lax
import jax.numpy as jnp
from jaxtyping import Array, Float

from ._implicit_root import (
    DERIVATIVE_STATUS_ASSUMPTIONS_REJECTED as DERIVATIVE_STATUS_ASSUMPTIONS_REJECTED,
)
from ._implicit_root import (
    DERIVATIVE_STATUS_BRACKET_TOO_WIDE as DERIVATIVE_STATUS_BRACKET_TOO_WIDE,
)
from ._implicit_root import (
    DERIVATIVE_STATUS_CERTIFIED as DERIVATIVE_STATUS_CERTIFIED,
)
from ._implicit_root import (
    DERIVATIVE_STATUS_NONFINITE as DERIVATIVE_STATUS_NONFINITE,
)
from ._implicit_root import (
    DERIVATIVE_STATUS_PRIMAL_FAILED as DERIVATIVE_STATUS_PRIMAL_FAILED,
)
from ._implicit_root import (
    DERIVATIVE_STATUS_RESIDUAL_TOO_LARGE as DERIVATIVE_STATUS_RESIDUAL_TOO_LARGE,
)
from ._implicit_root import (
    DERIVATIVE_STATUS_SLOPE_ILL_CONDITIONED as DERIVATIVE_STATUS_SLOPE_ILL_CONDITIONED,
)
from ._implicit_root import (
    ImplicitRootAssumptions as ImplicitRootAssumptions,
)
from ._implicit_root import (
    ImplicitRootCertificate as ImplicitRootCertificate,
)
from ._implicit_root import (
    ImplicitRootResult as ImplicitRootResult,
)
from ._implicit_root import (
    _build_implicit_certificate as _build_implicit_certificate,
)
from .checks import try_concrete_bool
from .types import ScalarFn

PROPOSAL_NONE = 0
PROPOSAL_SECANT = 1
PROPOSAL_MIDPOINT = 2
PROPOSAL_LO_ENDPOINT = 3
PROPOSAL_HI_ENDPOINT = 4
PROPOSAL_INVERSE_QUADRATIC = 5

ROOT_STATUS_RUNNING = 0
ROOT_STATUS_EXACT_LO = 1
ROOT_STATUS_EXACT_HI = 2
ROOT_STATUS_EXACT_INTERIOR = 3
ROOT_STATUS_WIDTH_CONVERGED = 4
ROOT_STATUS_MISSING_BRACKET = 5
ROOT_STATUS_NONFINITE_EVALUATION = 6
ROOT_STATUS_MAX_STEPS = 7


class BracketState(NamedTuple):
    """True endpoint evidence for a scalar sign-changing bracket."""

    lo: Float[Array, "..."]
    hi: Float[Array, "..."]
    f_lo: Float[Array, "..."]
    f_hi: Float[Array, "..."]
    bracketed: Array


class BracketProposal(NamedTuple):
    """A proposal whose ``safeguarded`` flag means midpoint fallback was used."""

    x: Float[Array, "..."]
    kind: Array
    safeguarded: Array


class BracketHistory(NamedTuple):
    """Interpolation history kept separate from true bracket evidence."""

    previous_x: Float[Array, "..."]
    previous_fx: Float[Array, "..."]
    previous_previous_x: Float[Array, "..."]
    previous_step_was_midpoint: Array
    initialized: Array
    previous_step_size: Float[Array, "..."]


class BracketedRootState(NamedTuple):
    """Checkpointable state for one-evaluation safeguarded root steps."""

    bracket: BracketState
    history: BracketHistory
    status: Array


class RootTrace(NamedTuple):
    """Fixed-shape post-update evidence for every scan slot."""

    proposal: Float[Array, " steps"]
    residual: Float[Array, " steps"]
    lo: Float[Array, " steps"]
    hi: Float[Array, " steps"]
    f_lo: Float[Array, " steps"]
    f_hi: Float[Array, " steps"]
    proposal_kind: Array
    executed: Array
    admissible: Array
    converged: Array
    status: Array


class BracketedRootResult(NamedTuple):
    """Value-first scalar root result with explicit failure state."""

    root: Float[Array, ""]
    residual: Float[Array, ""]
    status: Array
    converged: Array
    bracketed: Array
    n_evaluations: Array
    residual_scale: Float[Array, ""]
    final_bracket: BracketState
    trace: RootTrace


class _RootCarry(NamedTuple):
    state: BracketedRootState
    best_x: Float[Array, ""]
    best_fx: Float[Array, ""]
    converged: Array
    exhausted: Array


def _raise_if_concrete_false(predicate, message: str) -> None:
    """Raise eagerly when a validation predicate is concrete and false."""
    result = try_concrete_bool(jnp.asarray(predicate))
    if result is False:
        raise ValueError(message)


def _normalize_bracket_state(state: BracketState) -> BracketState:
    """Convert direct NamedTuple construction to inexact JAX evidence arrays."""
    dtype = jnp.result_type(state.lo, state.hi, state.f_lo, state.f_hi, 0.0)
    return BracketState(
        jnp.asarray(state.lo, dtype=dtype),
        jnp.asarray(state.hi, dtype=dtype),
        jnp.asarray(state.f_lo, dtype=dtype),
        jnp.asarray(state.f_hi, dtype=dtype),
        jnp.asarray(state.bracketed, dtype=bool),
    )


def initialize_bracket(
    lo: Union[float, Float[Array, "..."]],
    hi: Union[float, Float[Array, "..."]],
    f_lo: Union[float, Float[Array, "..."]],
    f_hi: Union[float, Float[Array, "..."]],
) -> BracketState:
    """Build typed bracket evidence from already-evaluated endpoints."""
    dtype = jnp.result_type(lo, hi, f_lo, f_hi, 0.0)
    lo = jnp.asarray(lo, dtype=dtype)
    hi = jnp.asarray(hi, dtype=dtype)
    f_lo = jnp.asarray(f_lo, dtype=dtype)
    f_hi = jnp.asarray(f_hi, dtype=dtype)
    finite = jnp.isfinite(lo) & jnp.isfinite(hi)
    finite &= jnp.isfinite(f_lo) & jnp.isfinite(f_hi)
    sign_change = (f_lo == 0.0) | (f_hi == 0.0)
    sign_change |= jnp.signbit(f_lo) != jnp.signbit(f_hi)
    bracketed = finite & (lo <= hi) & sign_change
    return BracketState(lo, hi, f_lo, f_hi, bracketed)


def update_bracket(
    state: BracketState,
    x: Union[float, Float[Array, "..."]],
    fx: Union[float, Float[Array, "..."]],
    *,
    valid: bool | Array = True,
) -> BracketState:
    """Update one bracket endpoint, or preserve every field when inadmissible.

    ``valid=False`` is an exact no-op. This lets a caller exclude a trial whose
    residual is finite but whose external state is inadmissible.
    """
    state = _normalize_bracket_state(state)
    x = jnp.asarray(x, dtype=state.lo.dtype)
    fx = jnp.asarray(fx, dtype=state.f_lo.dtype)
    admissible = jnp.asarray(valid, dtype=bool) & state.bracketed
    admissible &= jnp.isfinite(x) & jnp.isfinite(fx)
    admissible &= (x >= state.lo) & (x <= state.hi)

    exact = admissible & (fx == 0.0)
    same_as_lo = jnp.signbit(fx) == jnp.signbit(state.f_lo)
    replace_lo = admissible & ~exact & same_as_lo
    replace_hi = admissible & ~exact & ~same_as_lo

    lo = jnp.where(exact | replace_lo, x, state.lo)
    hi = jnp.where(exact | replace_hi, x, state.hi)
    f_lo = jnp.where(exact, jnp.zeros_like(fx), state.f_lo)
    f_lo = jnp.where(replace_lo, fx, f_lo)
    f_hi = jnp.where(exact, jnp.zeros_like(fx), state.f_hi)
    f_hi = jnp.where(replace_hi, fx, f_hi)
    return BracketState(lo, hi, f_lo, f_hi, state.bracketed)


def initialize_bracketed_root_state(bracket: BracketState) -> BracketedRootState:
    """Initialize proposal history and terminal status from bracket evidence."""
    bracket = _normalize_bracket_state(bracket)
    nan = jnp.full_like(bracket.lo, jnp.nan)
    history = BracketHistory(
        nan,
        nan,
        nan,
        jnp.asarray(False, dtype=bool),
        jnp.asarray(False, dtype=bool),
        nan,
    )
    lo_root = bracket.bracketed & (bracket.f_lo == 0.0)
    hi_root = bracket.bracketed & ~lo_root & (bracket.f_hi == 0.0)
    status = jnp.asarray(ROOT_STATUS_RUNNING, dtype=jnp.int32)
    status = jnp.where(~bracket.bracketed, ROOT_STATUS_MISSING_BRACKET, status)
    status = jnp.where(hi_root, ROOT_STATUS_EXACT_HI, status)
    status = jnp.where(lo_root, ROOT_STATUS_EXACT_LO, status)
    return BracketedRootState(bracket, history, status)


def propose_bracketed(
    state: BracketState | BracketedRootState,
    *,
    safeguard_fraction: float | Float[Array, ""] = 0.1,
) -> BracketProposal:
    """Propose safely interior interpolation or a deterministic midpoint.

    Proposal kinds are integer constants. Exact endpoint roots take priority,
    with the lower endpoint winning ties. Inverse-quadratic interpolation is
    selected when three distinct finite points are available; otherwise endpoint
    secant interpolation is selected. The chosen interpolant is accepted only
    when it is finite, strictly inside the bracket and safeguard band, and meets
    the progress guard. Otherwise midpoint is returned with ``safeguarded=True``.
    """
    root_state = (
        initialize_bracketed_root_state(state)
        if isinstance(state, BracketState)
        else state
    )
    bracket = _normalize_bracket_state(root_state.bracket)
    history = BracketHistory(
        jnp.asarray(root_state.history.previous_x, dtype=bracket.lo.dtype),
        jnp.asarray(root_state.history.previous_fx, dtype=bracket.f_lo.dtype),
        jnp.asarray(root_state.history.previous_previous_x, dtype=bracket.lo.dtype),
        jnp.asarray(root_state.history.previous_step_was_midpoint, dtype=bool),
        jnp.asarray(root_state.history.initialized, dtype=bool),
        jnp.asarray(root_state.history.previous_step_size, dtype=bracket.lo.dtype),
    )
    fraction = jnp.asarray(safeguard_fraction, dtype=bracket.lo.dtype)
    _raise_if_concrete_false(
        jnp.all((fraction >= 0.0) & (fraction < 0.5)),
        "safeguard_fraction must satisfy 0 <= value < 0.5",
    )

    bracketed = jnp.asarray(bracket.bracketed, dtype=bool)
    lo_root = bracketed & (bracket.f_lo == 0.0)
    hi_root = bracketed & ~lo_root & (bracket.f_hi == 0.0)
    endpoint_root = lo_root | hi_root
    running = root_state.status == ROOT_STATUS_RUNNING

    midpoint = 0.5 * bracket.lo + 0.5 * bracket.hi
    denominator = bracket.f_hi - bracket.f_lo
    scale = jnp.maximum(jnp.abs(bracket.f_lo), jnp.abs(bracket.f_hi))
    eps = jnp.finfo(bracket.lo.dtype).eps
    denominator_ok = jnp.isfinite(denominator)
    denominator_ok &= jnp.abs(denominator) > 8.0 * eps * scale
    denominator_safe = jnp.where(denominator_ok, denominator, 1.0)
    width = bracket.hi - bracket.lo
    secant = bracket.lo - (bracket.f_lo / denominator_safe) * width

    x0, x1, x2 = bracket.lo, bracket.hi, history.previous_x
    f0, f1, f2 = bracket.f_lo, bracket.f_hi, history.previous_fx
    d0 = (f0 - f1) * (f0 - f2)
    d1 = (f1 - f0) * (f1 - f2)
    d2 = (f2 - f0) * (f2 - f1)
    distinct = (x0 != x1) & (x0 != x2) & (x1 != x2)
    distinct &= (f0 != f1) & (f0 != f2) & (f1 != f2)
    finite_iqi = jnp.isfinite(x2) & jnp.isfinite(f2)
    finite_iqi &= jnp.isfinite(d0) & jnp.isfinite(d1) & jnp.isfinite(d2)
    denominators_ok = (d0 != 0.0) & (d1 != 0.0) & (d2 != 0.0)
    safe_d0 = jnp.where(denominators_ok, d0, 1.0)
    safe_d1 = jnp.where(denominators_ok, d1, 1.0)
    safe_d2 = jnp.where(denominators_ok, d2, 1.0)
    iqi = x0 * f1 * f2 / safe_d0 + x1 * f0 * f2 / safe_d1 + x2 * f0 * f1 / safe_d2
    attempt_iqi = history.initialized & distinct & finite_iqi & denominators_ok
    interpolation = jnp.where(attempt_iqi, iqi, secant)
    interpolation_kind = jnp.where(
        attempt_iqi, PROPOSAL_INVERSE_QUADRATIC, PROPOSAL_SECANT
    )
    in_bracket = (interpolation > bracket.lo) & (interpolation < bracket.hi)
    progress_lo = bracket.lo + fraction * width
    progress_hi = bracket.hi - fraction * width
    in_safeguard = (interpolation >= progress_lo) & (interpolation <= progress_hi)
    hi_is_better = jnp.abs(bracket.f_hi) < jnp.abs(bracket.f_lo)
    best_x = jnp.where(hi_is_better, bracket.hi, bracket.lo)
    previous_displacement = history.previous_step_size
    adequate_progress = jnp.abs(interpolation - best_x) < 0.5 * previous_displacement
    adequate_progress = ~history.initialized | adequate_progress
    interpolation_ok = jnp.where(attempt_iqi, True, denominator_ok)
    use_interpolation = bracketed & running & ~endpoint_root & interpolation_ok
    use_interpolation &= jnp.isfinite(interpolation) & in_bracket & in_safeguard
    use_interpolation &= adequate_progress

    candidate = jnp.where(use_interpolation, interpolation, midpoint)
    kind = jnp.where(use_interpolation, interpolation_kind, PROPOSAL_MIDPOINT)
    safeguarded = bracketed & running & ~endpoint_root & ~use_interpolation
    candidate = jnp.where(lo_root, bracket.lo, candidate)
    candidate = jnp.where(hi_root, bracket.hi, candidate)
    kind = jnp.where(lo_root, PROPOSAL_LO_ENDPOINT, kind)
    kind = jnp.where(hi_root, PROPOSAL_HI_ENDPOINT, kind)
    active_or_endpoint = bracketed & (running | endpoint_root)
    candidate = jnp.where(active_or_endpoint, candidate, jnp.nan)
    kind = jnp.where(active_or_endpoint, kind, PROPOSAL_NONE).astype(jnp.int32)
    safeguarded = jnp.where(active_or_endpoint, safeguarded, False)
    return BracketProposal(candidate, kind, safeguarded)


def advance_bracketed_root(
    state: BracketedRootState,
    proposal: BracketProposal,
    fx: Union[float, Float[Array, "..."]],
    *,
    valid: bool | Array = True,
) -> BracketedRootState:
    """Advance after one evaluation, preserving all evidence when invalid."""
    bracket = _normalize_bracket_state(state.bracket)
    fx = jnp.asarray(fx, dtype=bracket.f_lo.dtype)
    requested = jnp.asarray(valid, dtype=bool)
    finite = jnp.isfinite(proposal.x) & jnp.isfinite(fx)
    in_bracket = (proposal.x >= bracket.lo) & (proposal.x <= bracket.hi)
    admissible = requested & bracket.bracketed & finite & in_bracket
    exact = admissible & (fx == 0.0)
    same_as_lo = jnp.signbit(fx) == jnp.signbit(bracket.f_lo)
    discarded_x = jnp.where(same_as_lo, bracket.lo, bracket.hi)
    discarded_fx = jnp.where(same_as_lo, bracket.f_lo, bracket.f_hi)
    hi_is_better = jnp.abs(bracket.f_hi) < jnp.abs(bracket.f_lo)
    best_x = jnp.where(hi_is_better, bracket.hi, bracket.lo)
    updated_bracket = update_bracket(bracket, proposal.x, fx, valid=admissible)
    history = BracketHistory(
        jnp.where(admissible & ~exact, discarded_x, state.history.previous_x),
        jnp.where(admissible & ~exact, discarded_fx, state.history.previous_fx),
        jnp.where(admissible, proposal.x, state.history.previous_previous_x),
        jnp.where(
            admissible,
            proposal.kind == PROPOSAL_MIDPOINT,
            state.history.previous_step_was_midpoint,
        ),
        jnp.where(admissible & ~exact, True, state.history.initialized),
        jnp.where(
            admissible,
            jnp.abs(proposal.x - best_x),
            state.history.previous_step_size,
        ),
    )
    status = jnp.where(
        requested & ~jnp.isfinite(fx),
        ROOT_STATUS_NONFINITE_EVALUATION,
        state.status,
    )
    status = jnp.where(admissible & (fx == 0.0), ROOT_STATUS_EXACT_INTERIOR, status)
    return BracketedRootState(updated_bracket, history, status.astype(jnp.int32))


def safeguarded_bracketed_root(
    f: ScalarFn,
    lo: Union[float, Float[Array, ""]],
    hi: Union[float, Float[Array, ""]],
    *,
    max_steps: int,
    atol: float | Float[Array, ""] = 0.0,
    rtol: float | Float[Array, ""] = 1.0e-8,
    safeguard_fraction: float | Float[Array, ""] = 0.1,
) -> BracketedRootResult:
    """Solve a scalar sign bracket with guarded secant/midpoint proposals.

    The scan length is static, but ``f`` is evaluated inside ``lax.cond`` only
    while a verified bracket remains unconverged. Convergence means an exact
    zero residual or a bracket width no larger than
    ``atol + rtol * abs(best_x)``. Exhaustion returns the evaluated final-bracket
    endpoint with smaller absolute residual and ``converged=False``. A nonfinite
    interior evaluation exhausts the lane immediately instead of repeating the
    same expensive trial. A missing initial bracket returns NaN root evidence,
    never a fabricated solution.

    This is a value-first branch-selected numerical map. It does not implement
    implicit differentiation and makes no derivative claim for parameters
    captured by ``f``.
    """
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")

    endpoint_dtype = jnp.result_type(lo, hi, 0.0)
    lo = jnp.asarray(lo, dtype=endpoint_dtype)
    hi = jnp.asarray(hi, dtype=endpoint_dtype)
    f_lo = jnp.asarray(f(lo))
    f_hi = jnp.asarray(f(hi))
    bracket = initialize_bracket(lo, hi, f_lo, f_hi)
    atol = jnp.asarray(atol, dtype=bracket.lo.dtype)
    rtol = jnp.asarray(rtol, dtype=bracket.lo.dtype)
    _raise_if_concrete_false(jnp.all(atol >= 0.0), "atol must be nonnegative")
    _raise_if_concrete_false(jnp.all(rtol >= 0.0), "rtol must be nonnegative")

    hi_is_better = jnp.abs(bracket.f_hi) < jnp.abs(bracket.f_lo)
    best_x = jnp.where(hi_is_better, bracket.hi, bracket.lo)
    best_fx = jnp.where(hi_is_better, bracket.f_hi, bracket.f_lo)
    endpoint_root = bracket.bracketed & (best_fx == 0.0)
    initial_tolerance = atol + rtol * jnp.abs(best_x)
    width_certified = bracket.bracketed & (bracket.hi - bracket.lo <= initial_tolerance)
    root_state = initialize_bracketed_root_state(bracket)
    initial_status = jnp.where(
        width_certified & (root_state.status == ROOT_STATUS_RUNNING),
        ROOT_STATUS_WIDTH_CONVERGED,
        root_state.status,
    )
    root_state = BracketedRootState(
        root_state.bracket, root_state.history, initial_status.astype(jnp.int32)
    )
    initial = _RootCarry(
        root_state,
        best_x,
        best_fx,
        endpoint_root | width_certified,
        jnp.asarray(False, dtype=bool),
    )
    nan = jnp.asarray(jnp.nan, dtype=bracket.lo.dtype)

    def scan_step(carry: _RootCarry, _):
        active = carry.state.bracket.bracketed & ~carry.converged & ~carry.exhausted
        proposal = propose_bracketed(carry.state, safeguard_fraction=safeguard_fraction)

        def evaluate(x):
            return jnp.asarray(f(x), dtype=bracket.lo.dtype)

        fx = lax.cond(active, evaluate, lambda _: nan, proposal.x)
        executed = active
        admissible = executed & jnp.isfinite(fx)
        updated_state = advance_bracketed_root(
            carry.state, proposal, fx, valid=executed
        )
        updated = updated_state.bracket

        hi_is_better = jnp.abs(updated.f_hi) < jnp.abs(updated.f_lo)
        best_x_new = jnp.where(hi_is_better, updated.hi, updated.lo)
        best_fx_new = jnp.where(hi_is_better, updated.f_hi, updated.f_lo)
        tolerance = atol + rtol * jnp.abs(best_x_new)
        width_converged = admissible & (updated.hi - updated.lo <= tolerance)
        exact_interior = active & admissible & (fx == 0.0)
        converged_now = exact_interior | (active & width_converged)
        status = updated_state.status
        status = jnp.where(
            active & width_converged, ROOT_STATUS_WIDTH_CONVERGED, status
        )
        status = jnp.where(exact_interior, ROOT_STATUS_EXACT_INTERIOR, status)
        updated_state = BracketedRootState(
            updated_state.bracket, updated_state.history, status.astype(jnp.int32)
        )
        next_carry = _RootCarry(
            updated_state,
            best_x_new,
            best_fx_new,
            carry.converged | converged_now,
            carry.exhausted | (executed & ~admissible),
        )

        proposal_x = jnp.where(executed, proposal.x, nan)
        residual = jnp.where(executed, fx, nan)
        trace_lo = jnp.where(executed, updated.lo, nan)
        trace_hi = jnp.where(executed, updated.hi, nan)
        trace_f_lo = jnp.where(executed, updated.f_lo, nan)
        trace_f_hi = jnp.where(executed, updated.f_hi, nan)
        proposal_kind = jnp.where(executed, proposal.kind, PROPOSAL_NONE).astype(
            jnp.int32
        )
        trace = RootTrace(
            proposal_x,
            residual,
            trace_lo,
            trace_hi,
            trace_f_lo,
            trace_f_hi,
            proposal_kind,
            executed,
            admissible,
            converged_now,
            status,
        )
        return next_carry, trace

    final, trace = lax.scan(scan_step, initial, None, length=max_steps)
    bracketed = final.state.bracket.bracketed
    final_status = jnp.where(
        final.state.status == ROOT_STATUS_RUNNING,
        ROOT_STATUS_MAX_STEPS,
        final.state.status,
    ).astype(jnp.int32)
    trace = trace._replace(status=trace.status.at[-1].set(final_status))
    root = jnp.where(bracketed, final.best_x, nan)
    residual = jnp.where(bracketed, final.best_fx, nan)
    n_evaluations = jnp.asarray(2, dtype=jnp.int32) + jnp.sum(
        trace.executed, dtype=jnp.int32
    )
    return BracketedRootResult(
        root,
        residual,
        final_status,
        final.converged,
        bracketed,
        n_evaluations,
        jnp.maximum(jnp.abs(bracket.f_lo), jnp.abs(bracket.f_hi)),
        final.state.bracket,
        trace,
    )


def map_safeguarded_bracketed_root(
    f: Callable[[Float[Array, ""], Any], Float[Array, ""]],
    args: Any,
    lo: Float[Array, " batch"],
    hi: Float[Array, " batch"],
    *,
    max_steps: int,
    atol: float | Float[Array, ""] = 0.0,
    rtol: float | Float[Array, ""] = 1.0e-8,
    safeguard_fraction: float | Float[Array, ""] = 0.1,
    batch_size: int | None = None,
) -> BracketedRootResult:
    """Map independent scalar solves with physical per-lane control flow."""
    lo = jnp.asarray(lo)
    hi = jnp.asarray(hi)
    if lo.ndim != 1 or hi.ndim != 1:
        raise ValueError("lo and hi must be one-dimensional batch vectors")
    batch_length = lo.shape[0]
    if hi.shape[0] != batch_length:
        raise ValueError("lo and hi must have matching leading dimensions")
    for leaf in jax.tree.leaves(args):
        if not hasattr(leaf, "shape") or len(leaf.shape) < 1:
            raise ValueError("every args leaf must have a leading batch dimension")
        if leaf.shape[0] != batch_length:
            raise ValueError("args, lo, and hi must have matching leading dimensions")

    def solve(item):
        arg, lower, upper = item
        return safeguarded_bracketed_root(
            lambda x: f(x, arg),
            lower,
            upper,
            max_steps=max_steps,
            atol=atol,
            rtol=rtol,
            safeguard_fraction=safeguard_fraction,
        )

    operands = (args, lo, hi)
    if batch_size is None:
        return lax.map(solve, operands)
    return lax.map(solve, operands, batch_size=batch_size)


def implicit_bracketed_root(
    f: Callable[[Float[Array, ""], Any], Float[Array, ""]],
    args: Any,
    lo: Union[float, Float[Array, ""]],
    hi: Union[float, Float[Array, ""]],
    *,
    assumptions: ImplicitRootAssumptions,
    max_steps: int,
    atol: float | Float[Array, ""] = 0.0,
    rtol: float | Float[Array, ""] = 1.0e-8,
    safeguard_fraction: float | Float[Array, ""] = 0.1,
    derivative_residual_atol: float | Float[Array, ""],
    derivative_residual_rtol: float | Float[Array, ""] = 0.0,
    derivative_width_atol: float | Float[Array, ""],
    derivative_width_rtol: float | Float[Array, ""] = 0.0,
    derivative_slope_floor: float | Float[Array, ""],
) -> ImplicitRootResult:
    """Return an implicit function theorem (IFT) derivative after certification."""

    def root_function(x):
        return f(x, args)

    def solve(fn, _initial_guess):
        primal = safeguarded_bracketed_root(
            fn,
            lo,
            hi,
            max_steps=max_steps,
            atol=atol,
            rtol=rtol,
            safeguard_fraction=safeguard_fraction,
        )
        aux = jax.tree.map(
            lambda leaf: lax.stop_gradient(jnp.asarray(leaf, dtype=primal.root.dtype)),
            primal,
        )
        return primal.root, aux

    def tangent_solve(g, y):
        slope = g(jnp.ones_like(y))
        floor = jnp.asarray(derivative_slope_floor, dtype=slope.dtype)
        floor_valid = jnp.isfinite(floor) & (floor > 0.0)
        safe_slope = jnp.where(floor_valid & (jnp.abs(slope) >= floor), slope, 1.0)
        return y / safe_slope

    initial_guess = 0.5 * jnp.asarray(lo) + 0.5 * jnp.asarray(hi)
    implicit_root, primal_aux = lax.custom_root(
        root_function,
        initial_guess,
        solve,
        tangent_solve,
        has_aux=True,
    )
    trace = RootTrace(
        primal_aux.trace.proposal,
        primal_aux.trace.residual,
        primal_aux.trace.lo,
        primal_aux.trace.hi,
        primal_aux.trace.f_lo,
        primal_aux.trace.f_hi,
        primal_aux.trace.proposal_kind.astype(jnp.int32),
        primal_aux.trace.executed.astype(bool),
        primal_aux.trace.admissible.astype(bool),
        primal_aux.trace.converged.astype(bool),
        primal_aux.trace.status.astype(jnp.int32),
    )
    final_bracket = BracketState(
        primal_aux.final_bracket.lo,
        primal_aux.final_bracket.hi,
        primal_aux.final_bracket.f_lo,
        primal_aux.final_bracket.f_hi,
        primal_aux.final_bracket.bracketed.astype(bool),
    )
    primal = BracketedRootResult(
        primal_aux.root,
        primal_aux.residual,
        primal_aux.status.astype(jnp.int32),
        primal_aux.converged.astype(bool),
        primal_aux.bracketed.astype(bool),
        primal_aux.n_evaluations.astype(jnp.int32),
        primal_aux.residual_scale,
        final_bracket,
        trace,
    )
    residual = jnp.asarray(f(implicit_root, args))
    slope = jax.grad(lambda x: f(x, args))(implicit_root)
    certificate, status = _build_implicit_certificate(
        primal,
        slope,
        assumptions,
        residual_atol=derivative_residual_atol,
        residual_rtol=derivative_residual_rtol,
        width_atol=derivative_width_atol,
        width_rtol=derivative_width_rtol,
        slope_floor=derivative_slope_floor,
    )
    certified = lax.stop_gradient(certificate.certified)
    root = lax.cond(
        certified,
        lambda x: x,
        lambda x: x * jnp.asarray(jnp.nan, dtype=x.dtype),
        implicit_root,
    )
    return ImplicitRootResult(
        root,
        lax.stop_gradient(residual),
        lax.stop_gradient(slope),
        lax.stop_gradient(status),
        certified,
        jax.tree.map(lax.stop_gradient, certificate),
        jax.tree.map(lax.stop_gradient, primal),
    )


def bracket_expand(
    f: ScalarFn,
    x0: Union[float, Float[Array, "..."]],
    *,
    step: Union[float, Float[Array, "..."]] = 1.0,
    growth: Union[float, Float[Array, "..."]] = 2.0,
    max_steps: int = 32,
) -> tuple[Float[Array, "..."], Float[Array, "..."], Array]:
    """
    Expand a symmetric bracket around ``x0`` until ``f`` changes sign.

    The expansion uses a fixed ``max_steps`` ``lax.scan`` so it is compatible
    with ``jit`` and ``vmap``. The returned ``found`` mask is ``True`` where
    a sign-changing bracket was found. If no bracket is found, ``lo`` and
    ``hi`` are the final expanded endpoints.
    """
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")

    scan_dtype = jnp.result_type(x0, step, growth, jnp.asarray(0.0).dtype)
    x0 = jnp.asarray(x0, dtype=scan_dtype)
    step = jnp.asarray(step, dtype=scan_dtype)
    growth = jnp.asarray(growth, dtype=scan_dtype)
    _raise_if_concrete_false(jnp.all(step > 0.0), "step must be positive")
    _raise_if_concrete_false(jnp.all(growth > 1.0), "growth must be greater than 1")

    step_ids = jnp.arange(max_steps, dtype=scan_dtype)
    f0 = f(x0)
    init_found = jnp.asarray(f0 == 0.0, dtype=bool)
    init = (x0, x0, init_found)

    def scan_step(carry, k):
        lo, hi, found = carry
        radius = step * jnp.power(growth, k)
        cand_lo = x0 - radius
        cand_hi = x0 + radius
        f_lo = f(cand_lo)
        f_hi = f(cand_hi)
        has_bracket = jnp.sign(f_lo) * jnp.sign(f_hi) <= 0.0

        lo_new = jnp.where(found, lo, cand_lo)
        hi_new = jnp.where(found, hi, cand_hi)
        found_new = found | has_bracket
        return (lo_new, hi_new, found_new), None

    (lo, hi, found), _ = lax.scan(scan_step, init, step_ids)
    return lo, hi, found


def bisect(
    f: ScalarFn,
    a: Union[float, Float[Array, "..."]],
    b: Union[float, Float[Array, "..."]],
    max_steps: int = 50,
) -> Float[Array, "..."]:
    """
    Bisection method for a scalar root of f in [a, b].

    Parameters
    ----------
    f : callable
        Scalar function f(x) -> scalar.
    a : Array
        Left bracket (f(a) and f(b) should have opposite signs).
    b : Array
        Right bracket.
    max_steps : int
        Number of bisection iterations. Default 50 gives ~15 decimal
        digits of precision.

    Returns
    -------
    Array
        Approximate root of f.

    Notes
    -----
    Uses lax.scan with fixed iteration count for full compatibility
    with jit, vmap, and grad. Does not terminate early.

    Example
    -------
    >>> @jax.jit
    ... def find_sqrt2(a, b):
    ...     return bisect(lambda x: x**2 - 2.0, a, b)
    >>> find_sqrt2(1.0, 2.0)  # Returns ~1.414...
    """
    a = jnp.asarray(a)
    b = jnp.asarray(b)
    fa = f(a)
    fb = f(b)

    def step(carry, _):
        a_, b_, fa_, fb_ = carry
        mid = 0.5 * (a_ + b_)
        fm = f(mid)

        # Branchless selection of which half contains the root
        left_has_root = jnp.sign(fa_) * jnp.sign(fm) <= 0

        a_new = jnp.where(left_has_root, a_, mid)
        fa_new = jnp.where(left_has_root, fa_, fm)
        b_new = jnp.where(left_has_root, mid, b_)
        fb_new = jnp.where(left_has_root, fm, fb_)

        return (a_new, b_new, fa_new, fb_new), None

    init_carry = (a, b, fa, fb)
    (a_f, b_f, _, _), _ = lax.scan(step, init_carry, None, length=max_steps)
    return 0.5 * (a_f + b_f)


def bisect_many(
    f: Callable[[Float[Array, "..."]], Float[Array, "..."]],
    a: Union[float, Float[Array, "..."]],
    b: Union[float, Float[Array, "..."]],
    max_steps: int = 50,
) -> Float[Array, "..."]:
    """
    Solve independent bisection brackets with array-shaped endpoints.

    This is an explicit vectorized wrapper around :func:`bisect`. The callable
    ``f`` should accept an array of candidate roots and return an array of
    residuals with the same broadcast shape.
    """
    return bisect(f, a, b, max_steps=max_steps)


def newton(
    f: ScalarFn,
    x0: Union[float, Float[Array, "..."]],
    max_steps: int = 30,
) -> Float[Array, "..."]:
    """
    Newton's method with automatic derivative computation.

    Parameters
    ----------
    f : callable
        Scalar function f(x) -> scalar. Must be differentiable.
    x0 : Array
        Initial guess.
    max_steps : int
        Number of Newton iterations.

    Returns
    -------
    Array
        Approximate root of f.

    Notes
    -----
    Computes the derivative automatically via jax.grad(f). Uses
    lax.scan with fixed iteration count for full compatibility
    with jit, vmap, and grad.

    For custom derivatives (e.g., when the automatic derivative is
    expensive or you have an analytical form), use newton_with_grad.

    Example
    -------
    >>> @jax.jit
    ... def find_sqrt2(x0):
    ...     return newton(lambda x: x**2 - 2.0, x0)
    >>> find_sqrt2(1.5)  # Returns ~1.414...
    """
    x0 = jnp.asarray(x0)
    df = jax.grad(f)

    def step(x, _):
        fx = f(x)
        dfx = df(x)
        # Safe division to avoid NaN if derivative is zero
        dfx_safe = jnp.where(dfx == 0.0, 1.0, dfx)
        x_new = x - fx / dfx_safe
        return x_new, None

    x_f, _ = lax.scan(step, x0, None, length=max_steps)
    return x_f


def newton_with_grad(
    f: ScalarFn,
    df: ScalarFn,
    x0: Union[float, Float[Array, "..."]],
    max_steps: int = 30,
) -> Float[Array, "..."]:
    """
    Newton's method with user-provided derivative.

    Parameters
    ----------
    f : callable
        Scalar function f(x) -> scalar.
    df : callable
        Derivative df(x) -> scalar.
    x0 : Array
        Initial guess.
    max_steps : int
        Number of Newton iterations.

    Returns
    -------
    Array
        Approximate root of f.

    Notes
    -----
    Use this when you have an analytical derivative that's faster
    than automatic differentiation, or when the function is not
    directly differentiable by JAX.

    Uses lax.scan with fixed iteration count for full compatibility
    with jit, vmap, and grad.

    Example
    -------
    >>> @jax.jit
    ... def find_sqrt2(x0):
    ...     return newton_with_grad(
    ...         lambda x: x**2 - 2.0,
    ...         lambda x: 2.0 * x,
    ...         x0
    ...     )
    >>> find_sqrt2(1.5)  # Returns ~1.414...
    """
    x0 = jnp.asarray(x0)

    def step(x, _):
        fx = f(x)
        dfx = df(x)
        # Safe division to avoid NaN if derivative is zero
        dfx_safe = jnp.where(dfx == 0.0, 1.0, dfx)
        x_new = x - fx / dfx_safe
        return x_new, None

    x_f, _ = lax.scan(step, x0, None, length=max_steps)
    return x_f


class PPFSolveResult(NamedTuple):
    """Primal solve of ``cdf(x) = u`` on a bracket (no derivative claim)."""

    root: Float[Array, "..."]
    converged: Array
    n_iter: Array


def _ppf_rtsafe(
    g, dg, x0, lo, hi, *, atol, rtol, max_iter, ftol=0.0, target=1.0, g_ends=None
):
    """Bracketed Newton-bisection (Press et al. ``rtsafe``) for an increasing ``g``.

    Newton is taken when it stays inside the bracket and at least halves the
    previous step; otherwise the bracket is bisected, so the bracket width
    contracts at least geometrically. Convergence: an exact zero residual, a
    step ``|dx| <= atol + rtol*|x|``, or a residual within the function's own
    evaluation accuracy, ``|g(x)| <= ftol*|target|``. The primal is not differentiated (the
    derivative is supplied by the implicit-function rule of ``certified_ppf``),
    so a ``while_loop`` is used and the iteration stops as soon as it converges.
    ``g_ends = (g(lo), g(hi))`` skips those two evaluations when they are known.
    """
    g_lo, g_hi = (g(lo), g(hi)) if g_ends is None else g_ends
    exact_lo = g_lo == 0.0
    exact_hi = g_hi == 0.0
    bracketed = (g_lo < 0.0) & (g_hi > 0.0)
    inside = (x0 > lo) & (x0 < hi)
    x_init = jnp.where(inside, x0, 0.5 * (lo + hi))
    f_init = g(x_init)
    df_init = dg(x_init)
    xl = jnp.where(f_init < 0.0, x_init, lo)
    xh = jnp.where(f_init < 0.0, hi, x_init)
    width = hi - lo
    hit0 = jnp.abs(f_init) <= ftol * jnp.abs(target)
    done0 = exact_lo | exact_hi | ~bracketed | hit0
    conv0 = exact_lo | exact_hi | (bracketed & hit0)
    root0 = jnp.where(exact_lo, lo, jnp.where(exact_hi, hi, x_init))

    def cond(state):
        _, _, _, _, _, _, _, it, done, _ = state
        return (~done) & (it < max_iter)

    def body(state):
        x, f, df, xl, xh, dx, dx_old, it, done, conv = state
        newton_outside = ((x - xh) * df - f) * ((x - xl) * df - f) > 0.0
        newton_slow = jnp.abs(2.0 * f) > jnp.abs(dx_old * df)
        bisect = newton_outside | newton_slow | ~(df > 0.0)
        dx_bis = 0.5 * (xh - xl)
        safe_df = jnp.where(df > 0.0, df, 1.0)
        dx_new_raw = f / safe_df
        dx_new = jnp.where(bisect, dx_bis, dx_new_raw)
        x_new = jnp.where(bisect, xl + dx_bis, x - dx_new_raw)
        tol = atol + rtol * jnp.abs(x_new)
        step_converged = jnp.abs(dx_new) <= tol
        f_new = g(x_new)
        df_new = dg(x_new)
        xl_new = jnp.where(f_new < 0.0, x_new, xl)
        xh_new = jnp.where(f_new < 0.0, xh, x_new)
        conv_new = step_converged | (jnp.abs(f_new) <= ftol * jnp.abs(target))
        return (
            x_new,
            f_new,
            df_new,
            xl_new,
            xh_new,
            dx_new,
            dx,
            it + 1,
            conv_new | ~jnp.isfinite(f_new),
            conv_new & jnp.isfinite(f_new),
        )

    init = (
        root0,
        f_init,
        df_init,
        xl,
        xh,
        width,
        width,
        jnp.asarray(0, jnp.int32),
        done0,
        conv0,
    )
    x, _, _, _, _, _, _, it, _, conv = lax.while_loop(cond, body, init)
    return PPFSolveResult(x, conv, it)


def certified_ppf(
    cdf: Callable[[Float[Array, ""], Any], Float[Array, ""]],
    params: Any,
    u: Union[float, Float[Array, "..."]],
    lo: Union[float, Float[Array, ""]],
    hi: Union[float, Float[Array, ""]],
    *,
    pdf: Optional[Callable[[Float[Array, ""], Any], Float[Array, ""]]] = None,
    x0: Optional[Union[float, Float[Array, "..."]]] = None,
    atol: float = 0.0,
    rtol: Optional[float] = None,
    max_iter: int = 200,
    ftol: float = 0.0,
    exact_support: bool = False,
) -> Float[Array, "..."]:
    r"""Inverse CDF ``x = F^{-1}(u; params)`` with a certified root and exact derivative.

    Solves ``cdf(x, params) = u`` on the support ``[lo, hi]`` with a bracketed
    Newton-bisection iteration run to convergence in ``x``:
    ``|dx| <= atol + rtol |x|`` (default ``rtol`` = 4 machine epsilons, i.e. a
    few ulp of the quantile; ``atol`` is in the units of ``x`` and is needed only
    when the support contains ``x = 0``). Because ``F`` is monotone with
    ``F(lo) = 0`` and ``F(hi) = 1``, a bracket exists for every ``u`` in
    ``[0, 1]``.

    **Certificate.** The result is NaN, never a silently wrong quantile, when
    ``u`` lies outside ``[0, 1]`` (no bracket), when the iteration does not
    converge within ``max_iter`` steps, or when the density at the root is not
    finite and positive (the implicit derivative would not exist).

    **Derivative.** By the implicit function theorem on ``F(x; theta) = u``,

    .. math::
        \dot x = \frac{\dot u - \partial_\theta F(x^*; \theta)\cdot\dot\theta}{f(x^*; \theta)},

    supplied as a ``custom_jvp`` (forward and reverse mode, any order through
    ``cdf``). The solver iterations are never differentiated. ``lo``, ``hi`` and
    ``x0`` are search inputs only; their tangents are ignored (the support's
    dependence on ``theta`` must be expressed inside ``cdf``).

    Parameters
    ----------
    cdf : callable ``cdf(x, params)``
        Monotone increasing CDF, scalar ``x``.
    params : pytree
        Parameters differentiated through ``cdf``.
    u : array
        Target CDF values.
    lo, hi : scalar or array broadcastable to ``u``
        Support bounds.
    pdf : callable ``pdf(x, params)``, optional
        Density; default ``d cdf / dx`` by autodiff.
    x0 : array, optional
        Starting point (e.g. a closed-form approximate inverse). Ignored where it
        is not strictly inside the bracket.
    ftol : float, optional
        Relative accuracy of ``cdf`` itself. The iteration also stops once
        ``|cdf(x) - u| <= ftol * u``: the quantile is then determined as well as
        the CDF can determine it, and asking for more (a step below
        ``rtol |x|`` when ``u / (x f(x)) >> 1``) only bisects the rounding noise
        of the CDF. Default 0 (stop on the step alone).
    exact_support : bool, optional
        ``cdf(lo) = 0`` and ``cdf(hi) = 1`` hold exactly by construction (static).
        The two end evaluations that establish the bracket are then skipped:
        worthwhile when one ``cdf`` evaluation is costly (a quadrature). The
        result is still NaN for ``u`` outside ``[0, 1]``. Default False.
    """
    u = jnp.asarray(u, dtype=jnp.result_type(u, 0.0))
    dtype = u.dtype
    rtol_v = 4.0 * jnp.finfo(dtype).eps if rtol is None else rtol
    lo_b = jnp.broadcast_to(jnp.asarray(lo, dtype), u.shape)
    hi_b = jnp.broadcast_to(jnp.asarray(hi, dtype), u.shape)
    x0_b = (
        jnp.full(u.shape, jnp.nan, dtype)
        if x0 is None
        else jnp.broadcast_to(jnp.asarray(x0, dtype), u.shape)
    )

    if pdf is None:

        def pdf_fn(x, p):
            return jax.grad(cdf, argnums=0)(x, p)
    else:
        pdf_fn = pdf

    def solve_all(u_, p, lo_, hi_, x0_):
        def one(ui, loi, hii, x0i):
            res = _ppf_rtsafe(
                lambda x: cdf(x, p) - ui,
                lambda x: pdf_fn(x, p),
                x0i,
                loi,
                hii,
                atol=atol,
                rtol=rtol_v,
                max_iter=max_iter,
                ftol=ftol,
                target=ui,
                g_ends=(-ui, 1.0 - ui) if exact_support else None,
            )
            dens = pdf_fn(res.root, p)
            ok = res.converged & jnp.isfinite(dens) & (dens > 0.0)
            return jnp.where(ok, res.root, jnp.nan)

        flat = jax.vmap(one)(u_.ravel(), lo_.ravel(), hi_.ravel(), x0_.ravel())
        return flat.reshape(u_.shape)

    @jax.custom_jvp
    def ppf(u_, p, lo_, hi_, x0_):
        return solve_all(
            u_,
            p,
            lax.stop_gradient(lo_),
            lax.stop_gradient(hi_),
            lax.stop_gradient(x0_),
        )

    @ppf.defjvp
    def ppf_jvp(primals, tangents):
        u_, p, lo_, hi_, x0_ = primals
        du, dp, _, _, _ = tangents
        x = ppf(u_, p, lo_, hi_, x0_)
        x_flat = x.ravel()

        def dF_dtheta(xi):
            return jax.jvp(lambda q: cdf(xi, q), (p,), (dp,))[1]

        dens = jax.vmap(lambda xi: pdf_fn(xi, p))(x_flat)
        dF = jax.vmap(dF_dtheta)(x_flat)
        dx = (jnp.ravel(du) - dF) / dens
        return x, dx.reshape(x.shape)

    return ppf(u, params, lo_b, hi_b, x0_b)


def monotone_inverse_interp(
    x: Float[Array, " n"],
    y: Float[Array, " n"],
    y_new: Union[float, Float[Array, "..."]],
) -> Float[Array, "..."]:
    """
    Invert a strictly monotone tabulated function by linear interpolation.

    ``x`` and ``y`` define a one-dimensional table with strictly increasing
    coordinates and values. Queries outside ``[y[0], y[-1]]`` clamp to the
    corresponding endpoint of ``x``.
    """
    x = jnp.asarray(x)
    y = jnp.asarray(y)
    y_new = jnp.asarray(y_new)

    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("x and y must be 1D arrays")
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same length")
    if x.shape[0] < 2:
        raise ValueError("x and y must contain at least two samples")

    _raise_if_concrete_false(
        jnp.all(jnp.diff(x) > 0.0), "x must be strictly increasing"
    )
    _raise_if_concrete_false(
        jnp.all(jnp.diff(y) > 0.0), "y must be strictly increasing"
    )

    idx = jnp.searchsorted(y, y_new, side="right") - 1
    idx = jnp.clip(idx, 0, y.shape[0] - 2)

    x0 = x[idx]
    x1 = x[idx + 1]
    y0 = y[idx]
    y1 = y[idx + 1]
    denom = jnp.where(y1 == y0, 1.0, y1 - y0)
    t = (y_new - y0) / denom
    out = x0 + t * (x1 - x0)
    return jnp.where(y_new <= y[0], x[0], jnp.where(y_new >= y[-1], x[-1], out))


# Keep newton_1d as alias for backwards compatibility
newton_1d = newton_with_grad

__all__ = [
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
    "BracketProposal",
    "BracketHistory",
    "BracketedRootState",
    "RootTrace",
    "BracketedRootResult",
    "ImplicitRootAssumptions",
    "ImplicitRootCertificate",
    "ImplicitRootResult",
    "initialize_bracket",
    "update_bracket",
    "initialize_bracketed_root_state",
    "propose_bracketed",
    "advance_bracketed_root",
    "safeguarded_bracketed_root",
    "map_safeguarded_bracketed_root",
    "implicit_bracketed_root",
    "bracket_expand",
    "bisect",
    "bisect_many",
    "newton",
    "newton_with_grad",
    "newton_1d",
    "certified_ppf",
    "PPFSolveResult",
    "monotone_inverse_interp",
]
