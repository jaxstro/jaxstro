"""Private fixed-formula replay differentiation for adaptive quadrature."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_derivatives import SymbolicZero

from ._adaptive import (
    clenshaw_curtis_pair_data,
    nested_rule_estimate_values,
    select_segment,
    tanh_sinh_estimate_values,
    tanh_sinh_pair_data,
    transformed_integrand,
)
from ._gk import gauss_kronrod_data, gauss_kronrod_estimate_values
from ._romberg import romberg_replay_value, romberg_tanh_sinh_replay_value
from .methods import (
    AdaptiveClenshawCurtis,
    AdaptiveTanhSinh,
    GaussKronrod,
    Romberg,
    RombergTanhSinh,
)
from .result import QuadError, QuadResult, QuadWork


class RegionalReplayEvidence(NamedTuple):
    segment_local_lower: Any
    segment_local_upper: Any
    segment_id: Any
    active_mask: Any


class GlobalReplayEvidence(NamedTuple):
    accepted_level: Any


class PrimalSolve(NamedTuple):
    result: QuadResult
    evidence: RegionalReplayEvidence | GlobalReplayEvidence


@dataclass(frozen=True)
class IntegrateConfig:
    fun: Callable
    method: Any
    measure: Any
    max_evaluations: int
    max_regions: int
    error_norm: Any


def _zero_tangent(leaf):
    leaf = jnp.asarray(leaf)
    if jnp.issubdtype(leaf.dtype, jnp.inexact):
        return jnp.zeros_like(leaf)
    return np.zeros(leaf.shape, dtype=jax.dtypes.float0)


def result_tangent(result: QuadResult, value_tangent) -> QuadResult:
    """Attach the value JVP and exact zero tangents to diagnostics."""
    return QuadResult(
        value=value_tangent,
        error=QuadError(
            estimate=jax.tree.map(_zero_tangent, result.error.estimate),
            norm=_zero_tangent(result.error.norm),
            kind=_zero_tangent(result.error.kind),
            confidence_level=_zero_tangent(result.error.confidence_level),
        ),
        tolerance=_zero_tangent(result.tolerance),
        status=_zero_tangent(result.status),
        work=QuadWork(*(_zero_tangent(leaf) for leaf in result.work)),
    )


def _regional_rule(config: IntegrateConfig, dtype):
    if isinstance(config.method, GaussKronrod):
        data = gauss_kronrod_data(config.method, dtype=dtype)
        return (
            data.nodes,
            lambda values: gauss_kronrod_estimate_values(values, data).value,
            False,
        )
    if isinstance(config.method, AdaptiveClenshawCurtis):
        clenshaw_curtis_pair = clenshaw_curtis_pair_data(config.method, dtype=dtype)
        return (
            clenshaw_curtis_pair.nodes,
            lambda values: (
                nested_rule_estimate_values(
                    values,
                    clenshaw_curtis_pair,
                ).value
            ),
            False,
        )
    if isinstance(config.method, AdaptiveTanhSinh):
        tanh_sinh_pair = tanh_sinh_pair_data(config.method, dtype=dtype)
        return (
            tanh_sinh_pair.nodes,
            lambda values: (
                tanh_sinh_estimate_values(
                    values,
                    tanh_sinh_pair,
                ).value
            ),
            True,
        )
    raise TypeError(f"{type(config.method).__name__} is not a regional replay method")


def replay_value(
    config: IntegrateConfig,
    domain,
    args,
    evidence: RegionalReplayEvidence | GlobalReplayEvidence,
    primal_value,
):
    """Reconstruct the stopped accepted quadrature formula."""
    if isinstance(evidence, GlobalReplayEvidence):
        dtype = jnp.real(jnp.asarray(primal_value)).dtype
        zero = jnp.zeros_like(primal_value)

        def evaluate_one(reference):
            transformed = transformed_integrand(
                config.fun,
                domain,
                jnp.reshape(reference, (1,)),
                args=args,
                measure=config.measure,
                replay=True,
            )
            return (
                transformed.values[0].astype(zero.dtype),
                transformed.nonfinite,
                transformed.roundoff,
            )

        replay_engine = (
            romberg_replay_value
            if isinstance(config.method, Romberg)
            else romberg_tanh_sinh_replay_value
            if isinstance(config.method, RombergTanhSinh)
            else None
        )
        if replay_engine is None:
            raise TypeError(
                f"{type(config.method).__name__} is not a global replay method"
            )
        return replay_engine(
            evaluate_one,
            zero,
            initial_level=config.method.initial_level,
            accepted_level=evidence.accepted_level,
            max_evaluations=config.max_evaluations,
            dtype=dtype,
        )

    if not isinstance(evidence, RegionalReplayEvidence):
        raise TypeError(f"{type(config.method).__name__} replay is not implemented")

    nodes, reduce_values, open_region = _regional_rule(
        config,
        evidence.segment_local_lower.dtype,
    )
    primal_value = jnp.asarray(primal_value)
    zero = jnp.zeros(primal_value.shape, primal_value.dtype)
    # Every slot is evaluated and inactive ones are masked out. A lax.cond here
    # would sit in the tangent program, and under vmap JAX turns a cond with a
    # batched predicate into a select that wraps its operands in stop_gradient,
    # which has no transpose rule, so reverse mode through a vmapped integral
    # failed. Inactive slots hold no accepted region, and their stored bounds
    # are not a region of the domain, so each is pointed at an accepted region
    # (the first active one): its value is finite and the mask discards it, so
    # no non-finite value reaches the cotangent. The replay therefore costs
    # max_regions rule evaluations, within the max_evaluations budget.
    active_mask = evidence.active_mask
    first_active = jnp.argmax(active_mask)

    def accepted(field):
        field = jnp.asarray(field)
        mask = jnp.reshape(
            active_mask, active_mask.shape + (1,) * (field.ndim - active_mask.ndim)
        )
        return jnp.where(mask, field, field[first_active])

    def evaluate_region(inputs):
        lower, upper, segment_id, active = inputs

        def evaluate(_operand):
            segment_domain = select_segment(domain, segment_id)
            transformed = transformed_integrand(
                config.fun,
                segment_domain,
                nodes,
                region_lower=lower,
                region_upper=upper,
                args=args,
                measure=config.measure,
                open_region=open_region,
                replay=True,
            )
            return reduce_values(transformed.values)

        return jnp.where(active, evaluate(None), zero)

    values = jax.lax.map(
        evaluate_region,
        (
            accepted(evidence.segment_local_lower),
            accepted(evidence.segment_local_upper),
            accepted(evidence.segment_id),
            active_mask,
        ),
    )
    return jnp.sum(values, axis=0)


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def integrate_replay_core(config, domain, args, epsabs, epsrel):
    from .adaptive import _solve_raw

    return _solve_raw(config, domain, args, epsabs, epsrel).result


def _is_zero_tangent(tangent) -> bool:
    """A tangent that JAX knows to be zero without computing it: the input is
    not being differentiated (or is not of a differentiable type)."""
    return isinstance(tangent, SymbolicZero) or (
        getattr(tangent, "dtype", None) == jax.dtypes.float0
    )


def _integrate_replay_core_jvp(config, primals, tangents):
    """Replay the accepted formula with tangents on the perturbed leaves only.

    The rule is registered with ``symbolic_zeros=True``: the tangent of a leaf
    of ``domain`` or ``args`` that is not being differentiated arrives as a
    ``SymbolicZero`` and that leaf enters the replay as a constant. So a
    derivative rule inside the integrand sees a symbolic zero for it too and
    can skip its work. (Without the option JAX hands the rule an array of
    zeros for every leaf, and the replay then differentiates the integrand in
    all of them: an integrand whose derivative in an undifferentiated argument
    is expensive paid for it on every call.) The derivative in the perturbed
    leaves is the same sum of the same terms.
    """
    from .adaptive import _solve_raw

    domain, args, epsabs, epsrel = primals
    domain_tangent, args_tangent, _epsabs_tangent, _epsrel_tangent = tangents
    solve = _solve_raw(config, domain, args, epsabs, epsrel)
    evidence = jax.tree.map(jax.lax.stop_gradient, solve.evidence)
    leaves, structure = jax.tree.flatten((domain, args))
    leaf_tangents = structure.flatten_up_to((domain_tangent, args_tangent))
    perturbed = tuple(
        index
        for index, tangent in enumerate(leaf_tangents)
        if not _is_zero_tangent(tangent)
    )
    if not perturbed:
        zero = jax.tree.map(jnp.zeros_like, solve.result.value)
        return solve.result, result_tangent(solve.result, zero)

    def replay(*live_leaves):
        merged = [
            live_leaves[perturbed.index(index)] if index in perturbed else leaf
            for index, leaf in enumerate(leaves)
        ]
        live_domain, live_args = jax.tree.unflatten(structure, merged)
        return replay_value(
            config,
            live_domain,
            live_args,
            evidence,
            solve.result.value,
        )

    _, value_tangent = jax.jvp(
        replay,
        tuple(leaves[index] for index in perturbed),
        tuple(leaf_tangents[index] for index in perturbed),
    )
    return solve.result, result_tangent(solve.result, value_tangent)


integrate_replay_core.defjvp(_integrate_replay_core_jvp, symbolic_zeros=True)


__all__: list[str] = []
