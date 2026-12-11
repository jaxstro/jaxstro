# src/jaxstro/numerics/stats.py

"""
Small numerical-statistics helpers for JAX.

These are tiny wrappers and utilities for building log-likelihoods,
losses, and probability models, without depending on a heavy stats
package. For full probabilistic modeling, use numpyro / blackjax /
MCX or your preferred stack.
"""

from typing import Optional

import jax
import jax.nn as jnn
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float


@jax.jit
def logsumexp(
    x: Float[Array, "..."],
    axis: Optional[int] = None,
    keepdims: bool = False,
) -> Float[Array, "..."]:
    """
    Stable log(sum(exp(x))) along a given axis.

    Thin wrapper around jax.nn.logsumexp with a slightly more
    NumPy-like signature.

    Parameters
    ----------
    x : ndarray
        Input array.
    axis : int or None, optional
        Axis over which to reduce. If None, reduce over all dims.
    keepdims : bool, optional
        If True, keep reduced dimensions with size 1.

    Returns
    -------
    ndarray
        logsumexp result.
    """
    return jnn.logsumexp(x, axis=axis, keepdims=keepdims)


@jax.jit
def gaussian_logpdf(
    x: Float[Array, "..."],
    mu: Float[Array, "..."],
    sigma: Float[Array, "..."],
) -> Float[Array, "..."]:
    """
    Log PDF of a univariate normal N(mu, sigma^2).

    Parameters
    ----------
    x : ndarray
        Evaluation points.
    mu : ndarray
        Mean(s), broadcastable to x.
    sigma : ndarray
        Standard deviation(s), broadcastable to x.

    Returns
    -------
    ndarray
        log p(x | mu, sigma).
    """
    var = sigma**2
    norm_const = -0.5 * jnp.log(2.0 * jnp.pi * var)
    return norm_const - 0.5 * (x - mu) ** 2 / var


@jax.jit
def gaussian_loglikelihood(
    data: Float[Array, "..."],
    mu: Float[Array, "..."],
    sigma: Float[Array, "..."],
    axis: Optional[int] = None,
) -> Float[Array, "..."]:
    """
    Gaussian log-likelihood for independent observations.

    Parameters
    ----------
    data : ndarray
        Observations.
    mu : ndarray
        Mean(s), broadcastable to data.
    sigma : ndarray
        Standard deviation(s), broadcastable to data.
    axis : int or None, optional
        Axis over which to sum the log-likelihood. If None,
        sum over all axes.

    Returns
    -------
    ndarray
        Total log-likelihood.
    """
    logpdf = gaussian_logpdf(data, mu, sigma)
    if axis is None:
        return jnp.sum(logpdf)
    return jnp.sum(logpdf, axis=axis)


@jax.jit
def stable_log1p(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """
    Stable log(1 + x) for small |x|.

    Thin wrapper around jax.numpy.log1p.
    """
    return jnp.log1p(x)


@jax.jit
def stable_expm1(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """
    Stable exp(x) - 1 for small |x|.

    Thin wrapper around jax.numpy.expm1.
    """
    return jnp.expm1(x)


def _floating_dtype(*values) -> jnp.dtype:
    """Preserve floating inputs while promoting integer inputs to JAX's default float dtype."""
    dtype = jnp.result_type(*values)
    if jnp.issubdtype(dtype, jnp.inexact):
        return dtype
    return jnp.asarray(0.0).dtype


@jax.jit
def relative_error(
    x_new: Float[Array, "..."],
    x_old: Float[Array, "..."],
) -> Float[Array, "..."]:
    """
    Relative change ``|x_new - x_old| / |x_old|``, elementwise.

    No floor is applied: where ``x_old == 0`` the relative change is undefined and
    the result is ``inf`` (or ``nan`` for ``0/0``). Use ``check_convergence`` with an
    absolute tolerance for quantities that can pass through zero.
    """
    dtype = _floating_dtype(x_new, x_old)
    x_new = jnp.asarray(x_new, dtype=dtype)
    x_old = jnp.asarray(x_old, dtype=dtype)
    return jnp.abs(x_new - x_old) / jnp.abs(x_old)


@jax.jit
def check_convergence(
    x_new: Float[Array, "..."],
    x_old: Float[Array, "..."],
    *,
    rtol: float | Float[Array, ""],
    atol: float | Float[Array, ""],
) -> Bool[Array, ""]:
    """
    Mixed absolute-relative convergence test on every element.

    Converged when ``|x_new - x_old| <= atol + rtol |x_old|`` holds for all
    elements (Hairer, Norsett & Wanner 1993, Sec. II.4). Both tolerances are
    required: ``atol`` is in the units of ``x`` and sets the resolution where
    ``x`` is near zero; ``rtol`` is dimensionless.
    """
    dtype = _floating_dtype(x_new, x_old)
    x_new = jnp.asarray(x_new, dtype=dtype)
    x_old = jnp.asarray(x_old, dtype=dtype)
    bound = jnp.asarray(atol, dtype=dtype) + jnp.asarray(rtol, dtype=dtype) * jnp.abs(
        x_old
    )
    return jnp.all(jnp.abs(x_new - x_old) <= bound)


__all__ = [
    "logsumexp",
    "gaussian_logpdf",
    "gaussian_loglikelihood",
    "stable_log1p",
    "stable_expm1",
    "relative_error",
    "check_convergence",
]
