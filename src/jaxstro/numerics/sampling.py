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

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from jaxstro.quad.sampled import cumulative_trapezoid

__all__ = ["inverse_cdf_draw", "stratified_uniform"]


def inverse_cdf_draw(
    weight: Float[Array, " n"],
    grid: Float[Array, " n"],
    unif: Float[Array, ""],
    reg: float = 1e-30,
) -> Float[Array, ""]:
    r"""Differentiable inverse-CDF draw from an unnormalized weight on a uniform grid.

    Algorithm (inverse-CDF / PPF sampling)
    --------------------------------------
    1. Build the cumulative distribution of ``weight`` over ``grid`` with the
       trapezoid rule, assuming **uniform** spacing inferred from the first cell
       (``dx = grid[1] - grid[0]``). This reuses
       :func:`jaxstro.quad.sampled.cumulative_trapezoid` (dx-outside ordering)
       so the CDF is the ecosystem's single source of truth.
    2. Normalize by the total mass ``total = cdf[-1]`` using a scale-invariant
       zero-total guard (``jnp.where(total > 0, cdf / safe_total, 0.0)``): any
       positive total weight normalizes cleanly regardless of physical scale
       (including CGS densities ~1e-35), while zero total weight yields an
       all-zero CDF and clamps the draw to ``grid[-1]`` instead of ``0/0 -> NaN``.
       Callers MUST still enforce positivity when zero total weight is invalid.
    3. Invert the CDF at ``unif`` with :func:`jnp.interp` (the quantile / PPF).

    Differentiability
    -----------------
    Fully differentiable w.r.t. both ``weight`` and ``unif``; no data-dependent
    shapes. Returns a scalar draw; use :func:`jax.vmap` to draw many independent
    samples.

    Parameters
    ----------
    weight
        Unnormalized, nonnegative weights tabulated on ``grid`` (shape ``(n,)``).
    grid
        Uniformly spaced abscissae (shape ``(n,)``); spacing is taken from the
        first cell.
    unif
        Scalar uniform deviate in ``[0, 1]`` to invert.
    reg
        Retained in the signature for backwards compatibility (unused; replaced
        by the scale-invariant zero-total guard).

    Returns
    -------
    Float[Array, ""]
        Scalar draw in ``[grid[0], grid[-1]]``.
    """
    del reg
    dx = grid[1] - grid[0]
    cdf = cumulative_trapezoid(weight, dx=dx)
    total = cdf[-1]
    positive = total > 0.0
    safe_total = jnp.where(positive, total, 1.0)
    cdf_norm = jnp.where(positive, cdf / safe_total, 0.0)
    return jnp.interp(unif, cdf_norm, grid)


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
