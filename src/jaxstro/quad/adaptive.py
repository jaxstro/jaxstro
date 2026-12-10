"""Public one-dimensional adaptive quadrature evaluator."""

import dataclasses
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

from ._adaptive import (
    LocalEstimate,
    adaptive_controller,
    clenshaw_curtis_pair_data,
    infer_payload_zero,
    moved_node_limits_region,
    nested_rule_estimate_values,
    reference_partition,
    select_segment,
    tanh_sinh_estimate_values,
    tanh_sinh_pair_data,
    transformed_integrand,
    validate_adaptive_capacities,
)
from ._gk import gauss_kronrod_data, gauss_kronrod_estimate_values
from ._integrand import lift_closure, payload_dtype
from ._quantity import normalize_call, quantity_mode, restore_result
from ._replay import (
    GlobalReplayEvidence,
    IntegrateConfig,
    PrimalSolve,
    RegionalReplayEvidence,
    integrate_replay_core,
)
from ._romberg import (
    romberg_refine,
    romberg_tanh_sinh_refine,
    validate_global_capacities,
)
from .domains import (
    Infinite,
    Interval,
    LeftInfinite,
    RightInfinite,
    improper_scale_value,
)
from .measures import LebesgueMeasure, WeightedMeasure
from .methods import (
    AdaptiveClenshawCurtis,
    AdaptiveTanhSinh,
    GaussKronrod,
    Romberg,
    RombergTanhSinh,
)
from .result import ErrorKind, QuadError, QuadResult, QuadStatus, QuadWork
from .tolerance import ErrorNorm, MaxNorm
from .tolerance import error_norm as reduce_error_norm

Domain = Interval | RightInfinite | LeftInfinite | Infinite
AdaptiveMeasure = LebesgueMeasure | WeightedMeasure


def _assembled_result(controller, norm: ErrorNorm, kind: ErrorKind) -> QuadResult:
    error_norm = reduce_error_norm(controller.error, norm)
    return QuadResult(
        value=controller.value,
        error=QuadError(
            estimate=controller.error,
            norm=error_norm,
            kind=jnp.asarray(kind, dtype=jnp.int32),
            confidence_level=jnp.asarray(jnp.nan, dtype=error_norm.dtype),
        ),
        tolerance=controller.tolerance,
        status=controller.status,
        work=QuadWork(
            evaluations=controller.evaluations,
            refinements=controller.refinements,
            active_regions=controller.active_regions,
            levels=jnp.asarray(0, dtype=jnp.int32),
            replicates=jnp.asarray(0, dtype=jnp.int32),
        ),
    )


def _zero_result(value, epsabs, epsrel, norm: ErrorNorm, kind: ErrorKind) -> QuadResult:
    error = jnp.zeros_like(jnp.real(value))
    value_norm = reduce_error_norm(value, norm)
    dtype = jnp.result_type(value_norm, epsabs, epsrel, 0.0)
    tolerance = jnp.maximum(
        jnp.asarray(epsabs, dtype=dtype),
        jnp.asarray(epsrel, dtype=dtype) * value_norm,
    )
    error_norm = reduce_error_norm(error, norm)
    return QuadResult(
        value=value,
        error=QuadError(
            estimate=error,
            norm=error_norm,
            kind=jnp.asarray(kind, dtype=jnp.int32),
            confidence_level=jnp.asarray(jnp.nan, dtype=error_norm.dtype),
        ),
        tolerance=tolerance,
        status=jnp.asarray(QuadStatus.CONVERGED, dtype=jnp.int32),
        work=QuadWork(
            evaluations=jnp.asarray(0, dtype=jnp.int32),
            refinements=jnp.asarray(0, dtype=jnp.int32),
            active_regions=jnp.asarray(0, dtype=jnp.int32),
            levels=jnp.asarray(0, dtype=jnp.int32),
            replicates=jnp.asarray(0, dtype=jnp.int32),
        ),
    )


def _fail_closed_value(result: QuadResult) -> QuadResult:
    failed = (result.status == QuadStatus.INVALID_INPUT) | (
        result.status == QuadStatus.NONFINITE_INTEGRAND
    )
    value = jax.tree.map(
        lambda leaf: jnp.where(failed, jnp.full_like(leaf, jnp.nan), leaf),
        result.value,
    )
    return result._replace(value=value)


def _validate_inputs(config: IntegrateConfig, domain: Domain, epsabs, epsrel):
    """Check the static inputs without tracing the integrand.

    Returns ``(initial_regions, node_cost, absolute_tolerance, relative_tolerance,
    dtype)``; ``node_cost`` is ``None`` for the tanh-sinh and Romberg rules, whose
    node count comes from their rule data.
    """
    method = config.method
    selected_measure = config.measure
    max_evaluations = config.max_evaluations
    max_regions = config.max_regions
    if not isinstance(
        method,
        (
            GaussKronrod,
            AdaptiveClenshawCurtis,
            AdaptiveTanhSinh,
            Romberg,
            RombergTanhSinh,
        ),
    ):
        raise TypeError(f"unsupported adaptive method: {type(method).__name__}")
    improper_method = isinstance(method, (AdaptiveTanhSinh, RombergTanhSinh))
    if not isinstance(domain, Interval) and not improper_method:
        raise TypeError(f"{type(method).__name__} requires a finite Interval")
    if not isinstance(domain, Interval):
        improper_scale_value(domain)
    if (
        isinstance(method, (Romberg, RombergTanhSinh))
        and isinstance(domain, Interval)
        and domain.breakpoints
    ):
        raise ValueError(f"{type(method).__name__} does not accept breakpoints")
    if not isinstance(selected_measure, (LebesgueMeasure, WeightedMeasure)):
        raise TypeError(
            "adaptive quadrature requires LebesgueMeasure or WeightedMeasure"
        )

    initial_regions = len(domain.breakpoints) + 1 if isinstance(domain, Interval) else 1
    if isinstance(method, GaussKronrod):
        node_cost = method.pair
    elif isinstance(method, AdaptiveClenshawCurtis):
        node_cost = method.initial_order
    else:
        node_cost = None
    if node_cost is not None:
        validate_adaptive_capacities(
            node_cost=node_cost,
            max_evaluations=max_evaluations,
            max_regions=max_regions,
            initial_regions=initial_regions,
        )

    absolute_tolerance = jnp.asarray(epsabs)
    relative_tolerance = jnp.asarray(epsrel)
    if absolute_tolerance.ndim != 0 or relative_tolerance.ndim != 0:
        raise ValueError("adaptive tolerances must be scalar")
    if jnp.issubdtype(absolute_tolerance.dtype, jnp.complexfloating) or jnp.issubdtype(
        relative_tolerance.dtype, jnp.complexfloating
    ):
        raise TypeError("adaptive tolerances must have a real dtype")

    if isinstance(domain, Interval):
        domain_scalars = (domain.lower, domain.upper, *domain.breakpoints)
    elif isinstance(domain, RightInfinite):
        domain_scalars = (domain.lower,) + (
            () if domain.scale is None else (domain.scale,)
        )
    elif isinstance(domain, LeftInfinite):
        domain_scalars = (domain.upper,) + (
            () if domain.scale is None else (domain.scale,)
        )
    else:
        domain_scalars = () if domain.scale is None else (domain.scale,)
    dtype = jnp.result_type(
        *domain_scalars, absolute_tolerance, relative_tolerance, 0.0
    )
    if isinstance(method, (Romberg, RombergTanhSinh)):
        validate_global_capacities(
            initial_level=method.initial_level,
            max_evaluations=max_evaluations,
            max_regions=max_regions,
            tanh_sinh=isinstance(method, RombergTanhSinh),
            dtype=dtype,
        )
    elif isinstance(method, AdaptiveTanhSinh):
        validate_adaptive_capacities(
            node_cost=tanh_sinh_pair_data(method, dtype=dtype).nodes.shape[0],
            max_evaluations=max_evaluations,
            max_regions=max_regions,
            initial_regions=initial_regions,
        )
    return initial_regions, node_cost, absolute_tolerance, relative_tolerance, dtype


def _solve_raw(
    config: IntegrateConfig,
    domain: Domain,
    args,
    epsabs,
    epsrel,
) -> PrimalSolve:
    """Run the sole raw primal adaptive engine and retain replay evidence."""
    fun = config.fun
    method = config.method
    selected_measure = config.measure
    max_evaluations = config.max_evaluations
    max_regions = config.max_regions
    error_norm = config.error_norm
    (
        initial_regions,
        node_cost,
        absolute_tolerance,
        relative_tolerance,
        dtype,
    ) = _validate_inputs(config, domain, epsabs, epsrel)
    if isinstance(method, (Romberg, RombergTanhSinh)):
        inferred_zero = infer_payload_zero(
            fun,
            args=args,
            node_count=1,
            node_dtype=dtype,
            context="global quadrature",
        )
        value_dtype = payload_dtype(inferred_zero.dtype, dtype)
        zero_value = inferred_zero.astype(value_dtype)

        def evaluate_one(reference):
            transformed = transformed_integrand(
                fun,
                domain,
                jnp.reshape(reference, (1,)),
                args=args,
                measure=selected_measure,
            )
            return (
                transformed.values[0].astype(value_dtype),
                transformed.nonfinite,
                transformed.roundoff,
            )

        engine = (
            romberg_refine if isinstance(method, Romberg) else romberg_tanh_sinh_refine
        )
        domain_valid = reference_partition(domain).valid
        tolerance_valid = (
            jnp.isfinite(absolute_tolerance)
            & jnp.isfinite(relative_tolerance)
            & (absolute_tolerance >= 0.0)
            & (relative_tolerance >= 0.0)
        )

        def run_engine(_operand):
            refined = engine(
                evaluate_one,
                zero_value,
                initial_level=method.initial_level,
                max_evaluations=max_evaluations,
                max_regions=max_regions,
                epsabs=epsabs,
                epsrel=epsrel,
                error_norm=error_norm,
                dtype=dtype,
                input_valid=domain_valid,
            )
            refined_error_norm = reduce_error_norm(refined.error, error_norm)
            result = QuadResult(
                value=refined.value,
                error=QuadError(
                    estimate=refined.error,
                    norm=refined_error_norm,
                    kind=jnp.asarray(ErrorKind.REFINEMENT_DIFFERENCE, dtype=jnp.int32),
                    confidence_level=jnp.asarray(
                        jnp.nan, dtype=refined_error_norm.dtype
                    ),
                ),
                tolerance=refined.tolerance,
                status=refined.status,
                work=QuadWork(
                    evaluations=refined.evaluations,
                    refinements=refined.refinements,
                    active_regions=jnp.asarray(1, dtype=jnp.int32),
                    levels=refined.levels,
                    replicates=jnp.asarray(0, dtype=jnp.int32),
                ),
            )
            return PrimalSolve(
                result,
                GlobalReplayEvidence(refined.levels - 1),
            )

        def zero_engine(_operand):
            return PrimalSolve(
                _zero_result(
                    zero_value,
                    epsabs,
                    epsrel,
                    error_norm,
                    ErrorKind.REFINEMENT_DIFFERENCE,
                ),
                GlobalReplayEvidence(
                    jnp.asarray(method.initial_level, dtype=jnp.int32)
                ),
            )

        use_zero = (
            domain_valid
            & tolerance_valid
            & (jnp.asarray(domain.lower) == jnp.asarray(domain.upper))
            if isinstance(domain, Interval)
            else jnp.asarray(False)
        )
        solve = jax.lax.cond(
            use_zero,
            zero_engine,
            run_engine,
            operand=None,
        )
        return solve._replace(result=_fail_closed_value(solve.result))

    if isinstance(method, GaussKronrod):
        data = gauss_kronrod_data(method, dtype=dtype)
        rule_nodes = data.nodes
        rule_weights = data.kronrod_weights
        error_kind = ErrorKind.EMBEDDED_RULE

        def reduce_values(values):
            return gauss_kronrod_estimate_values(values, data)

    elif isinstance(method, AdaptiveClenshawCurtis):
        pair = clenshaw_curtis_pair_data(method, dtype=dtype)
        rule_nodes = pair.nodes
        rule_weights = pair.high_weights
        error_kind = ErrorKind.REFINEMENT_DIFFERENCE

        def reduce_values(values):
            return nested_rule_estimate_values(values, pair)

    else:
        tanh_sinh_pair = tanh_sinh_pair_data(method, dtype=dtype)
        rule_nodes = tanh_sinh_pair.nodes
        rule_weights = tanh_sinh_pair.high_weights
        node_cost = rule_nodes.shape[0]
        error_kind = ErrorKind.REFINEMENT_DIFFERENCE

        def reduce_values(values):
            return tanh_sinh_estimate_values(values, tanh_sinh_pair)

    partition = reference_partition(domain)
    if node_cost is None:
        raise AssertionError("adaptive method dispatch did not select a node cost")
    inferred_zero = infer_payload_zero(
        fun,
        args=args,
        node_count=node_cost,
        node_dtype=rule_nodes.dtype,
    )
    zero_dtype = payload_dtype(inferred_zero.dtype, rule_nodes.dtype)
    zero_value = inferred_zero.astype(zero_dtype)

    open_region = isinstance(method, AdaptiveTanhSinh)

    def local_estimator(lower, upper, segment_id):
        segment_domain = select_segment(domain, segment_id)
        transformed = transformed_integrand(
            fun,
            segment_domain,
            rule_nodes,
            region_lower=lower,
            region_upper=upper,
            args=args,
            measure=selected_measure,
            open_region=open_region,
        )
        estimate = reduce_values(transformed.values)
        return LocalEstimate(
            value=estimate.value,
            error=estimate.error,
            nonfinite=transformed.nonfinite | estimate.nonfinite,
            roundoff=transformed.roundoff
            | moved_node_limits_region(
                transformed, rule_weights, estimate.error, open_region=open_region
            ),
        )

    tolerance_valid = (
        jnp.isfinite(absolute_tolerance)
        & jnp.isfinite(relative_tolerance)
        & (absolute_tolerance >= 0.0)
        & (relative_tolerance >= 0.0)
    )
    zero_width = (
        jnp.asarray(domain.lower) == jnp.asarray(domain.upper)
        if isinstance(domain, Interval)
        else jnp.asarray(False)
    )
    use_zero = partition.valid & tolerance_valid & zero_width

    def run_controller(_operand):
        controller = adaptive_controller(
            partition,
            local_estimator,
            node_cost=node_cost,
            max_evaluations=max_evaluations,
            max_regions=max_regions,
            epsabs=epsabs,
            epsrel=epsrel,
            error_norm=error_norm,
        )
        return PrimalSolve(
            _assembled_result(controller, error_norm, error_kind),
            RegionalReplayEvidence(
                controller.region_lower,
                controller.region_upper,
                controller.region_segment_id,
                controller.region_active,
            ),
        )

    def zero_controller(_operand):
        # Reference bounds are (1 + t, 1 - t) pairs; region 0 spans t in [-1, 1].
        lower = (
            jnp.zeros((max_regions, 2), dtype=partition.lower.dtype)
            .at[0]
            .set(jnp.asarray([0.0, 2.0], dtype=partition.lower.dtype))
        )
        upper = (
            jnp.zeros((max_regions, 2), dtype=partition.upper.dtype)
            .at[0]
            .set(jnp.asarray([2.0, 0.0], dtype=partition.upper.dtype))
        )
        segment_id = jnp.zeros((max_regions,), dtype=jnp.int32)
        active = jnp.zeros((max_regions,), dtype=jnp.bool_).at[0].set(True)
        return PrimalSolve(
            _zero_result(zero_value, epsabs, epsrel, error_norm, error_kind),
            RegionalReplayEvidence(lower, upper, segment_id, active),
        )

    solve = jax.lax.cond(
        use_zero,
        zero_controller,
        run_controller,
        operand=None,
    )
    return solve._replace(result=_fail_closed_value(solve.result))


def integrate(
    fun: Callable,
    domain: Domain,
    *,
    args: Any = (),
    method,
    measure: AdaptiveMeasure | None = None,
    epsabs,
    epsrel,
    max_evaluations: int,
    max_regions: int,
    error_norm: ErrorNorm = MaxNorm(),
    gradient: str = "replay",
) -> QuadResult:
    """Adaptively integrate with stopped or fixed-formula replay derivatives."""
    if gradient not in {"replay", "stop"}:
        raise ValueError('gradient must be "replay" or "stop"')
    selected_measure: AdaptiveMeasure = (
        LebesgueMeasure() if measure is None else measure
    )
    normalized = None
    if quantity_mode(domain, epsabs):
        normalized = normalize_call(
            fun,
            domain,
            args,
            selected_measure,
            epsabs,
            epsrel,
        )
        fun = normalized.fun
        domain = normalized.domain
        args = normalized.args
        selected_measure = normalized.measure
        epsabs = normalized.epsabs
        epsrel = normalized.epsrel
    config = IntegrateConfig(
        fun=fun,
        method=method,
        measure=selected_measure,
        max_evaluations=max_evaluations,
        max_regions=max_regions,
        error_norm=error_norm,
    )
    if gradient == "replay":
        # Invalid static input raises before the integrand is traced.
        _validate_inputs(config, domain, epsabs, epsrel)
        fun, args = lift_closure(fun, args, jnp.zeros((1,), dtype=float))
        config = dataclasses.replace(config, fun=fun)
    if gradient == "stop":
        solve = _solve_raw(config, domain, args, epsabs, epsrel)
        result = jax.tree.map(jax.lax.stop_gradient, solve.result)
    else:
        result = integrate_replay_core(config, domain, args, epsabs, epsrel)
    if normalized is not None:
        return restore_result(result, normalized.result_unit)
    return result


__all__ = ["integrate"]
