"""Inputs, results and status codes for Gaussian-input moment propagation."""

from __future__ import annotations

from enum import IntEnum
from typing import NamedTuple

import jax.numpy as jnp
from jaxtyping import Array, Float


class PropagationStatus(IntEnum):
    """Outcome of one propagation.

    ``CONVERGED``: every reported mean and covariance entry meets
    ``max(epsabs, epsrel * |value|)`` by the method's own error estimate.
    ``NOT_CONVERGED``: the largest rule allowed by ``max_evaluations`` did not
    meet the tolerance (also the outcome when the moment does not exist).
    ``NONFINITE``: the model returned a non-finite value at a node.
    ``INVALID_INPUT``: the covariance is not symmetric positive definite.
    """

    CONVERGED = 0
    NOT_CONVERGED = 1
    NONFINITE = 2
    INVALID_INPUT = 3


class GaussianInput(NamedTuple):
    """Inputs :math:`x \\sim \\mathcal N(\\mu, \\Sigma)` in :math:`\\mathbb R^d`.

    ``cov`` must be symmetric positive definite; it is factored by Cholesky.
    """

    mean: Float[Array, " d"]
    cov: Float[Array, "d d"]


class PropagationResult(NamedTuple):
    """Moments of :math:`f(x)` with their error estimates.

    ``mean`` has shape ``(m,)`` and ``cov`` shape ``(m, m)`` for a model with
    ``m`` outputs (a scalar model gives ``m = 1``). ``mean_error`` and
    ``cov_error`` are the method's estimates of the absolute error of each
    entry. ``evaluations`` counts model evaluations (for ``Linearized``, the
    number of forward-mode derivative passes).
    """

    mean: Float[Array, " m"]
    cov: Float[Array, "m m"]
    mean_error: Float[Array, " m"]
    cov_error: Float[Array, "m m"]
    status: Array
    evaluations: Array


def _tolerance_met(value, error, epsabs, epsrel) -> Array:
    return jnp.all(error <= jnp.maximum(epsabs, epsrel * jnp.abs(value)))
