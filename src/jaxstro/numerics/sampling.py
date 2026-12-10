# src/jaxstro/numerics/sampling.py
"""
Differentiable sampling primitives for JAX.

These helpers turn an (unnormalized) weight tabulated on a grid into draws via
the inverse-CDF (a.k.a. percent-point function / PPF) method: build the
cumulative distribution, normalize it, and invert it at a uniform deviate. The
kernels are fully differentiable (no data-dependent shapes, no ``argmax``/
``argsort``) so gradients flow through both the tabulated weights and the
uniform deviate.
"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float


__all__ = [
    "InverseCDFDraw",
    "inverse_cdf_draw",
    "inverse_cdf_draw_checked",
    "stratified_uniform",
]


class InverseCDFDraw(NamedTuple):
    """A tabulated inverse-CDF draw and whether the table admits one."""

    value: Float[Array, ""]
    valid: Array


def inverse_cdf_draw_checked(
    weight: Float[Array, " n"],
    grid: Float[Array, " n"],
    unif: Float[Array, ""],
) -> InverseCDFDraw:
    r"""Exact inverse-CDF draw from a nonnegative weight tabulated on any grid.

    The weight defines a **piecewise-linear density** on ``grid`` (spacing may be
    non-uniform). Its CDF is the cumulative trapezoid integral with the actual
    cell widths, exact for that density, and the draw inverts the CDF
    **exactly**: inside cell ``k`` (width ``h``, end weights ``p_k``, ``p_{k+1}``)
    the CDF is quadratic in the offset ``s``,
    ``r = p_k s + (p_{k+1}-p_k) s^2 / (2h)``, solved without cancellation as

    .. math:: s = \frac{2r}{p_k + \sqrt{p_k^2 + 2 r (p_{k+1}-p_k)/h}}.

    So the sampled distribution is exactly the tabulated density (second-order
    in the grid spacing for a smooth underlying density), with no first-order
    interpolation mismatch between the integral and its inverse.

    ``valid`` is False when the table admits no draw: a non-positive or
    non-finite total weight, a negative weight, or ``unif`` outside ``[0, 1]``.
    The value in an invalid lane is finite (an endpoint) so that callers that
    compute and then mask a lane keep finite gradients; callers must use
    ``valid`` for every lane whose value they use. Differentiable in ``weight``,
    ``grid`` and ``unif``.
    """
    weight = jnp.asarray(weight)
    grid = jnp.asarray(grid)
    h = jnp.diff(grid)
    cell = 0.5 * (weight[1:] + weight[:-1]) * h
    cdf = jnp.concatenate([jnp.zeros(1, dtype=cell.dtype), jnp.cumsum(cell)])
    total = cdf[-1]
    # Table validity does not depend on ``unif``: keeping it separate keeps the
    # weight and CDF arrays unbatched under ``vmap`` over draws (one table, not one
    # copy per draw: 4e6 draws on a 1000-point grid would otherwise hold 32 GB).
    table_valid = (
        jnp.isfinite(total)
        & (total > 0.0)
        & jnp.all(weight >= 0.0)
        & jnp.all(h > 0.0)
    )
    unif_valid = (unif >= 0.0) & (unif <= 1.0)
    valid = table_valid & unif_valid
    # An invalid table is replaced by a uniform density so that a computed-then-
    # masked lane stays finite in value and gradient.
    w = jnp.where(table_valid, weight, 1.0)
    cell = 0.5 * (w[1:] + w[:-1]) * h
    cdf = jnp.concatenate([jnp.zeros(1, dtype=cell.dtype), jnp.cumsum(cell)])
    target = jnp.where(valid, unif, 0.5) * cdf[-1]
    n_cells = h.shape[0]
    k = jnp.clip(jnp.searchsorted(cdf, target, side="right") - 1, 0, n_cells - 1)
    # The max/min below act only at rounding level: analytically r >= 0,
    # the discriminant >= 0 and s <= h inside the located cell.
    r = jnp.maximum(target - cdf[k], 0.0)
    p0 = w[k]
    slope = (w[k + 1] - p0) / h[k]
    disc = jnp.maximum(p0 * p0 + 2.0 * r * slope, 0.0)
    has_disc = disc > 0.0
    root = jnp.where(has_disc, jnp.sqrt(jnp.where(has_disc, disc, 1.0)), 0.0)
    denom = p0 + root
    positive = denom > 0.0
    s = jnp.where(positive, 2.0 * r / jnp.where(positive, denom, 1.0), 0.0)
    value = grid[k] + jnp.minimum(s, h[k])
    return InverseCDFDraw(value, valid)


def inverse_cdf_draw(
    weight: Float[Array, " n"],
    grid: Float[Array, " n"],
    unif: Float[Array, ""],
) -> Float[Array, ""]:
    """Exact inverse-CDF draw; NaN where the table admits no draw.

    See :func:`inverse_cdf_draw_checked` for the method. A lane with zero or
    non-finite total weight, a negative weight or ``unif`` outside ``[0, 1]``
    returns NaN instead of a silently fabricated endpoint. Callers that
    deliberately compute and mask such lanes should use the checked form.
    """
    draw = inverse_cdf_draw_checked(weight, grid, unif)
    return jnp.where(draw.valid, draw.value, jnp.nan)


@partial(jax.jit, static_argnames=("n",))
def stratified_uniform(
    key: Array,
    n: int,
    *,
    minval: float = 0.0,
    maxval: float = 1.0,
) -> Float[Array, " n"]:
    """
    Draw one uniform sample from each of ``n`` equal-width strata.

    The output has deterministic shape ``(n,)`` and is ordered by stratum. Use
    ``jax.random.permutation`` at the call site if randomized order is needed.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    u = jax.random.uniform(key, shape=(n,), minval=0.0, maxval=1.0)
    unit = (jnp.arange(n, dtype=u.dtype) + u) / n
    return minval + (maxval - minval) * unit
