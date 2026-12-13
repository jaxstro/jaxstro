"""Unbiased gradients of expectations over discrete labels (measure-valued derivatives).

A forward model often draws a discrete label per object, ``c_i ~ Categorical(p_i(theta))``
(binary or single, population component, ...), and returns an observable ``g`` of the
whole labelled sample. The labels have no pathwise derivative, but the derivative of the
expectation over them is exact and simple. For independent labels,

    d/dtheta E[g] = E[ dg/dtheta |_labels ]
                    + sum_i sum_k (dp_ik/dtheta) E[ g(c_i <- k) - g(c) ],

where ``g(c_i <- k)`` replaces only label ``i``. This is the measure-valued (weak)
derivative of a categorical law (Pflug 1996; Mohamed et al. 2020, JMLR 21, 132, Sec. 6),
also called coupled single-object replacement. It is unbiased for ANY observable,
including non-additive ones (pair statistics, ranks, minimum spanning trees), and its
variance does not grow as a sigmoid temperature is lowered because there is none.

The functions here return a scalar *surrogate* ``s`` whose value is ``g(c)`` and whose
first derivative is the estimator above, so ``jax.grad`` of ``s`` gives the unbiased
gradient for this realization of the labels. Higher derivatives of ``s`` are not
estimators of anything and are unsupported.

Cost: the replacement term evaluates ``g`` ``N K`` times. ``probes`` estimates the
sum over objects from ``P`` indices drawn uniformly with replacement, scaled by
``N / P``; it stays unbiased and costs ``P K`` evaluations.
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple, Optional

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from ..quad._scramble import LinearMatrixScramble, scramble_integers
from ..quad._sobol import resolve_sobol_bits, sobol_integer_points
from ..quad._sobol_data import MAX_SOBOL_DIMENSION

__all__ = [
    "ExpectationEstimate",
    "bernoulli_label_surrogate",
    "categorical_label_surrogate",
    "control_variate_estimate",
    "rqmc_expectation",
]


def categorical_label_surrogate(
    observable: Callable[[Int[Array, "N"]], Float[Array, ""]],
    probs: Float[Array, "N K"],
    labels: Int[Array, "N"],
    *,
    probes: Optional[Int[Array, "P"]] = None,
) -> Float[Array, ""]:
    """Surrogate for ``E[observable(labels)]`` over independent categorical labels.

    Args:
        observable: Scalar function of the integer labels ``(N,)``. It may close over
            other differentiable quantities; their pathwise derivatives pass through.
        probs: Label probabilities ``(N, K)``, rows summing to one, differentiable in
            the parameters.
        labels: The drawn labels ``(N,)`` in ``[0, K)``; carry no derivative.
        probes: Optional object indices ``(P,)`` drawn uniformly with replacement from
            ``[0, N)`` independently of the labels. ``None`` uses every object.

    Returns:
        Scalar equal in value to ``observable(labels)`` whose gradient is the unbiased
        measure-valued estimator of ``d/dtheta E[observable]`` (module docstring).
    """
    labels = jax.lax.stop_gradient(jnp.asarray(labels))
    n, k = probs.shape
    value = observable(labels)
    base = jax.lax.stop_gradient(value)
    idx = jnp.arange(n) if probes is None else jnp.asarray(probes)
    scale = 1.0 if probes is None else n / idx.shape[0]

    def replaced(i):
        return jax.vmap(lambda c: observable(labels.at[i].set(c)))(jnp.arange(k))

    deltas = jax.lax.stop_gradient(jax.vmap(replaced)(idx) - base)  # (P, K)
    p = probs[idx]
    term = scale * jnp.sum(deltas * (p - jax.lax.stop_gradient(p)))
    return value + term


def bernoulli_label_surrogate(
    observable: Callable[[Int[Array, "N"]], Float[Array, ""]],
    probs: Float[Array, "N"],
    labels: Int[Array, "N"],
    *,
    probes: Optional[Int[Array, "P"]] = None,
) -> Float[Array, ""]:
    """:func:`categorical_label_surrogate` for binary labels with ``P(label=1) = probs``.

    The gradient is ``dg/dtheta|_labels + sum_i (dp_i/dtheta) [g(c_i<-1) - g(c_i<-0)]``.
    """
    probs = jnp.asarray(probs)
    return categorical_label_surrogate(
        observable, jnp.stack([1.0 - probs, probs], axis=-1), labels, probes=probes
    )


class ExpectationEstimate(NamedTuple):
    """Mean over independent replicates and its standard error.

    ``mean`` and ``stderr`` have the structure of the estimated quantity;
    ``replicate_means`` stacks the per-replicate estimates on a leading axis of
    length ``R``. ``stderr`` is ``std(replicate_means, ddof=1) / sqrt(R)``.
    """

    mean: Any
    stderr: Any
    replicate_means: Any


def _replicate_summary(replicate_means):
    r = jax.tree.leaves(replicate_means)[0].shape[0]
    mean = jax.tree.map(lambda x: jnp.mean(x, axis=0), replicate_means)
    stderr = jax.tree.map(
        lambda x: jnp.std(x, axis=0, ddof=1) / jnp.sqrt(r), replicate_means
    )
    return ExpectationEstimate(mean, stderr, replicate_means)


def rqmc_expectation(
    fun: Callable[[Float[Array, "D"]], Any],
    dimension: int,
    *,
    key,
    level: int,
    replicates: int = 16,
    scramble=None,
    batch_size: Optional[int] = None,
) -> ExpectationEstimate:
    """Randomized quasi-Monte Carlo estimate of ``E[fun(U)]``, ``U ~ Uniform[0,1)^D``.

    Each replicate evaluates ``fun`` at the ``2^level`` points of an independently
    scrambled Sobol net (Joe-Kuo directions; linear matrix scramble plus digital
    shift by default), so each replicate mean is unbiased and the replicates are
    independent; the standard error comes from their spread (Owen 1997; L'Ecuyer
    2018). One point is one whole realization: ``fun`` maps the full uniform vector
    of a realization to its outputs, so the objects inside a realization stay
    independent draws and pairwise statistics are unbiased.

    Dimensions above the Joe-Kuo table (``MAX_SOBOL_DIMENSION``) are *padded*: the
    leading coordinates are scrambled Sobol and the rest independent uniforms
    (Owen 1998). Each coordinate is still marginally uniform and independent of
    the others within a point, so the estimate stays unbiased; the QMC gain then
    comes only from the leading coordinates, which the caller should order by
    importance.

    Args:
        fun: Function of one uniform vector ``(D,)`` returning a pytree of arrays.
            To estimate a gradient, return it from ``fun`` (for example
            ``jax.value_and_grad`` of a surrogate evaluated at that realization).
        dimension: ``D``, the number of uniforms one realization consumes.
        key: JAX key; replicate ``r`` uses ``fold_in(key, r)``.
        level: ``2^level`` realizations per replicate.
        replicates: Number of independent scramblings ``R`` (at least 2).
        scramble: A ``jaxstro.quad`` scramble; default ``LinearMatrixScramble()``.
        batch_size: Realizations evaluated together (``vmap``); must divide
            ``2^level``. Default: all of them. Outputs are summed batch by batch.

    Returns:
        :class:`ExpectationEstimate` of the pytree returned by ``fun``.
    """
    if not isinstance(dimension, int) or dimension < 1:
        raise ValueError("dimension must be a positive integer")
    if not isinstance(replicates, int) or replicates < 2:
        raise ValueError("replicates must be an integer >= 2")
    method = LinearMatrixScramble() if scramble is None else scramble
    dtype = jnp.result_type(float)
    bits = resolve_sobol_bits(level, dtype)
    qmc_dim = min(dimension, MAX_SOBOL_DIMENSION)
    pad_dim = dimension - qmc_dim
    integer_points = sobol_integer_points(level, qmc_dim, bits=bits)
    scale = jnp.asarray(2.0**bits, dtype=dtype)
    n_points = 2**level

    batch = n_points if batch_size is None else int(batch_size)
    if batch < 1 or n_points % batch:
        raise ValueError("batch_size must divide 2**level")
    shapes = jax.eval_shape(fun, jax.ShapeDtypeStruct((dimension,), dtype))

    def one_replicate(r):
        k = jax.random.fold_in(key, r)
        k_scr, k_pad = jax.random.split(k)
        u = scramble_integers(integer_points, method=method, key=k_scr, bits=bits)
        u = u.astype(dtype) / scale
        if pad_dim:
            u = jnp.concatenate(
                [u, jax.random.uniform(k_pad, (n_points, pad_dim), dtype=dtype)], axis=1
            )

        # Running sum over batches of realizations: memory holds one batch of
        # outputs, not all 2^level of them.
        def body(total, u_batch):
            out = jax.vmap(fun)(u_batch)
            return jax.tree.map(lambda a, b: a + jnp.sum(b, axis=0), total, out), None

        zero = jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), shapes)
        total, _ = jax.lax.scan(
            body, zero, u.reshape(n_points // batch, batch, dimension)
        )
        return jax.tree.map(lambda x: x / n_points, total)

    reps = jax.lax.map(one_replicate, jnp.arange(replicates, dtype=jnp.uint32))
    return _replicate_summary(reps)


def control_variate_estimate(
    replicate_means: Float[Array, "R ..."],
    control_replicate_means: Float[Array, "R K"],
    control_means: Float[Array, "K"],
) -> ExpectationEstimate:
    """Control-variate correction of independent replicate means.

    With controls ``C`` of known mean ``mu`` the corrected replicate is
    ``Z_r = Y_r - beta_(-r) . (C_r - mu)``, where ``beta_(-r)`` is the least-squares
    coefficient of ``Y`` on ``C`` fitted to the *other* replicates. ``beta_(-r)`` is
    independent of replicate ``r``, so each ``Z_r`` is unbiased for ``E[Y]``
    (cross-fitting); the variance reduction is ``1 - R^2`` of ``Y`` on ``C``. The
    reported error is ``std(Z, ddof=1)/sqrt(R)``, which neglects the ``O(1/R)``
    correlation the shared fits induce between the ``Z_r``.

    Args:
        replicate_means: ``Y_r``, shape ``(R,)`` or ``(R, ...)``; each trailing
            component is corrected with its own coefficients.
        control_replicate_means: ``C_r``, shape ``(R, K)``.
        control_means: Exact ``E[C]``, shape ``(K,)``.

    Returns:
        :class:`ExpectationEstimate` with the corrected replicates.
    """
    y = jnp.asarray(replicate_means)
    c = jnp.asarray(control_replicate_means)
    mu = jnp.asarray(control_means)
    r = y.shape[0]
    if c.ndim != 2 or c.shape[0] != r:
        raise ValueError("control_replicate_means must have shape (R, K)")
    if r < c.shape[1] + 3:
        raise ValueError("need at least K + 3 replicates for leave-one-out fits")
    y2 = y.reshape(r, -1)

    def corrected(i):
        keep = jnp.arange(r) != i
        w = keep.astype(y2.dtype)[:, None]
        n = jnp.sum(w)
        c_bar = jnp.sum(w * c, axis=0) / n
        y_bar = jnp.sum(w * y2, axis=0) / n
        dc = (c - c_bar) * w
        dy = (y2 - y_bar) * w
        beta = jnp.linalg.lstsq(dc, dy)[0]  # (K, P)
        return y2[i] - (c[i] - mu) @ beta

    z = jax.vmap(corrected)(jnp.arange(r)).reshape(y.shape)
    return _replicate_summary(z)
