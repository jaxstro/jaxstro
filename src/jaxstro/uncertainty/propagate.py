r"""Propagate Gaussian input uncertainty through a model.

For inputs :math:`x \sim \mathcal N(\mu, \Sigma)` and a model
:math:`f:\mathbb R^d \to \mathbb R^m`, :func:`propagate` returns
:math:`\bar f = \mathbb E[f(x)]` and
:math:`C = \mathbb E[(f - \bar f)(f - \bar f)^{\mathsf T}]` with error
estimates and a status. Every method whitens the input,
:math:`x = \mu + L z` with :math:`\Sigma = L L^{\mathsf T}` (Cholesky) and
:math:`z \sim \mathcal N(0, I_d)`, and integrates :math:`g(z) = f(\mu + L z)`.
"""

from __future__ import annotations

import functools
import itertools
import math
from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from jaxstro.quad import LinearMatrixScramble, gauss_hermite_nodes, scramble_integers
from jaxstro.quad._sobol import sobol_integer_points

from ._genz_keister import GENZ_KEISTER_RULES
from ._types import (
    GaussianInput,
    PropagationResult,
    PropagationStatus,
    _tolerance_met,
)


@dataclass(frozen=True)
class Linearized:
    r"""First-order propagation with its second-order term as the error estimate.

    Reports :math:`\bar f \approx f(\mu)` and :math:`C \approx J \Sigma J^{\mathsf T}`.
    The neglected leading terms, exact for a quadratic model, are
    :math:`\tfrac12 \operatorname{tr}(H_i \Sigma)` in the mean and
    :math:`\tfrac12 \operatorname{tr}(H_i \Sigma H_j \Sigma)` in the covariance
    (:math:`H_i` the Hessian of output :math:`i`); their magnitudes are the
    reported errors, and the status says whether they meet the tolerance.
    Cost: one model value, :math:`d` first and :math:`d^2` second
    forward-mode derivatives.
    """


@dataclass(frozen=True)
class TensorGaussHermite:
    r"""Tensor-product probabilists' Gauss-Hermite rules of increasing order.

    Levels use :math:`n_k = 2^k + 1` points per axis (3, 5, 9, 17, ...), so a
    level costs :math:`n_k^d` model evaluations; the error estimate of a level
    is its difference from the level below. The ladder stops at the first level
    that meets the tolerance, or at the largest level within
    ``max_evaluations``. Suited to :math:`d \lesssim 4`.
    """


@dataclass(frozen=True)
class SparseGaussHermite:
    r"""Smolyak sparse grids built on nested Genz-Keister Gauss-Hermite rules.

    The one-dimensional rules have 1, 3, 9, 19 and 35 points and polynomial degrees
    1, 5, 15, 29 and 51 (Genz & Keister 1996; verified in
    ``scripts/generate_genz_keister_rules.py``). Smolyak level :math:`q = d + k`,
    :math:`k = 0, \dots, 4`, combines tensor rules whose levels sum to at most
    :math:`q`; the error estimate of a level is its difference from the level
    below. Suited to smooth models with :math:`d` up to about 20. Some 19-point
    weights are negative, as in the published rule.
    """


@dataclass(frozen=True)
class ScrambledSobolNormal:
    r"""Randomized quasi-Monte Carlo with independently scrambled Sobol replicates.

    Each of ``replicates`` independent linear-matrix scrambles of a
    :math:`2^\ell`-point Sobol prefix is mapped to :math:`z = \Phi^{-1}(u)`, with
    :math:`u` the centre of each point's 52-bit cell (so no point maps to
    :math:`\pm\infty`). The estimate pools all points; the error is the
    standard error over replicates (one sigma). :math:`\ell` doubles the points
    until the error meets the tolerance or ``replicates * 2**ell`` would exceed
    ``max_evaluations``. Works in any dimension and for non-smooth models;
    requires ``key``.
    """

    replicates: int = 16
    initial_level: int = 6


def _whitened(f: Callable, inputs: GaussianInput):
    mean = jnp.asarray(inputs.mean)
    cov = jnp.asarray(inputs.cov)
    if mean.ndim != 1 or cov.shape != (mean.shape[0], mean.shape[0]):
        raise ValueError("GaussianInput needs mean of shape (d,) and cov (d, d)")
    chol = jnp.linalg.cholesky(cov)
    symmetric = jnp.allclose(cov, cov.T, rtol=0.0, atol=0.0)
    valid = symmetric & jnp.all(jnp.isfinite(chol))

    def g(z):
        return jnp.atleast_1d(jnp.asarray(f(mean + chol @ z))).reshape(-1)

    return g, valid, mean.shape[0]


def _linearized(g, d, epsabs, epsrel):
    z0 = jnp.zeros(d)
    value = g(z0)
    jac = jax.jacfwd(g)(z0)
    hess = jax.jacfwd(jax.jacfwd(g))(z0)
    mean_term = 0.5 * jnp.trace(hess, axis1=1, axis2=2)
    cov_term = 0.5 * jnp.einsum("ikl,jkl->ij", hess, hess)
    cov = jac @ jac.T
    mean_error = jnp.abs(mean_term)
    cov_error = jnp.abs(cov_term)
    finite = jnp.all(jnp.isfinite(value)) & jnp.all(jnp.isfinite(jac))
    met = _tolerance_met(value, mean_error, epsabs, epsrel) & _tolerance_met(
        cov, cov_error, epsabs, epsrel
    )
    evaluations = jnp.asarray(1 + d + d * d)
    return value, cov, mean_error, cov_error, finite, met, evaluations


@functools.lru_cache(maxsize=None)
def _tensor_rule(n: int, d: int):
    # The rule depends only on static (n, d): build it once, outside any trace.
    with jax.ensure_compile_time_eval():
        nodes_1d, weights_1d = gauss_hermite_nodes(n)
    x = np.asarray(nodes_1d)
    wx = np.asarray(weights_1d)
    grid = np.array(list(itertools.product(x, repeat=d)))
    w = np.prod(np.array(list(itertools.product(wx, repeat=d))), axis=1)
    return jnp.asarray(grid), jnp.asarray(w)


def _excess_vectors(d: int, e: int) -> np.ndarray:
    """All ways to raise d one-dimensional levels above 1 by e units in total."""
    combos = list(itertools.combinations_with_replacement(range(d), e))
    if e == 0:
        return np.zeros((1, d), dtype=int)
    return np.array([np.bincount(c, minlength=d) for c in combos])


@functools.lru_cache(maxsize=None)
def _smolyak_rule(d: int, k: int):
    """Smolyak level q = d + k on the nested Genz-Keister rules (k <= 4)."""
    with jax.ensure_compile_time_eval():
        rules = [(np.asarray(x), np.asarray(w)) for x, w in GENZ_KEISTER_RULES]
    q = d + k
    excesses = np.concatenate(
        [_excess_vectors(d, e) for e in range(max(0, k - d + 1), k + 1)]
    )
    coeffs = np.array(
        [
            (-1) ** (k - int(ex.sum())) * math.comb(d - 1, q - d - int(ex.sum()))
            for ex in excesses
        ]
    )

    def tensor(ex, c):
        axes = [rules[i][0] for i in ex]
        wts = [rules[i][1] for i in ex]
        pts = np.array(list(itertools.product(*axes)))
        return pts, c * np.prod(np.array(list(itertools.product(*wts))), axis=1)

    parts = [tensor(ex, c) for ex, c in zip(excesses, coeffs)]
    points = np.concatenate([p for p, _ in parts])
    weights = np.concatenate([w for _, w in parts])
    unique, inverse = np.unique(points, axis=0, return_inverse=True)
    merged = np.bincount(inverse.reshape(-1), weights=weights)
    keep = merged != 0.0
    return jnp.asarray(unique[keep]), jnp.asarray(merged[keep])


def _ladder(g, rules, costs, epsabs, epsrel):
    """Climb a static sequence of rules until two successive ones agree."""

    def level(i, gg):
        return jax.lax.switch(i, [lambda r=r: _moments(gg, *r) for r in rules])

    g_sg = lambda z: jax.lax.stop_gradient(g(z))  # noqa: E731
    last = len(rules) - 1

    def errors(prev, cur):
        return jnp.abs(cur[0] - prev[0]), jnp.abs(cur[1] - prev[1])

    def done(prev, cur):
        e_mean, e_cov = errors(prev, cur)
        return _tolerance_met(cur[0], e_mean, epsabs, epsrel) & _tolerance_met(
            cur[1], e_cov, epsabs, epsrel
        )

    def cond(state):
        i, prev, cur, _ = state
        return (i < last) & ~done(prev, cur) & cur[2]

    def body(state):
        i, _, cur, spent = state
        return i + 1, cur, level(i + 1, g_sg), spent + costs[i + 1]

    init = (1, level(0, g_sg), level(1, g_sg), costs[0] + costs[1])
    accepted, _, _, spent = jax.lax.while_loop(cond, body, init)
    accepted = jax.lax.stop_gradient(accepted)
    prev = level(accepted - 1, g)
    cur = level(accepted, g)
    mean_error, cov_error = errors(prev, cur)
    return (
        cur[0],
        cur[1],
        mean_error,
        cov_error,
        cur[2] & prev[2],
        done(prev, cur),
        spent,
    )


def _sparse_gauss_hermite(g, d, epsabs, epsrel, max_evaluations):
    rules = [_smolyak_rule(d, k) for k in range(5)]
    sizes = [int(r[1].shape[0]) for r in rules]
    usable = sum(1 for n in sizes if n <= max_evaluations)
    if usable < 2:
        raise ValueError(
            f"max_evaluations must allow two Smolyak levels ({sizes[1]} points for d = {d})"
        )
    return _ladder(g, rules[:usable], jnp.asarray(sizes[:usable]), epsabs, epsrel)


def _moments(g, grid, w):
    values = jax.vmap(g)(grid)
    mean = w @ values
    dev = values - mean
    cov = (w[:, None] * dev).T @ dev
    return mean, cov, jnp.all(jnp.isfinite(values))


def _tensor_gauss_hermite(g, d, epsabs, epsrel, max_evaluations):
    # Largest n with n**d <= max_evaluations (exact integer root), then the
    # ladder n_k = 2**k + 1 up to it.
    n_max = int(round(max_evaluations ** (1.0 / d)))
    n_max += int((n_max + 1) ** d <= max_evaluations)
    n_max -= int(n_max**d > max_evaluations)
    k_max = (n_max - 1).bit_length() - 1 if n_max >= 3 else 0
    sizes = [2**k + 1 for k in range(1, k_max + 1)]
    if len(sizes) < 2:
        raise ValueError(
            "max_evaluations must allow at least two Gauss-Hermite levels "
            f"(5**d = {5**d} evaluations for d = {d})"
        )
    rules = [_tensor_rule(n, d) for n in sizes]
    costs = jnp.asarray([n**d for n in sizes])

    def level(i, gg):
        return jax.lax.switch(i, [lambda r=r: _moments(gg, *r) for r in rules])

    # Choose the level without differentiating the search, then replay the
    # accepted pair of rules differentiably.
    g_sg = lambda z: jax.lax.stop_gradient(g(z))  # noqa: E731
    last = len(sizes) - 1

    def errors(prev, cur):
        return jnp.abs(cur[0] - prev[0]), jnp.abs(cur[1] - prev[1])

    def done(prev, cur):
        e_mean, e_cov = errors(prev, cur)
        return _tolerance_met(cur[0], e_mean, epsabs, epsrel) & _tolerance_met(
            cur[1], e_cov, epsabs, epsrel
        )

    def cond(state):
        i, prev, cur, _ = state
        return (i < last) & ~done(prev, cur) & cur[2]

    def body(state):
        i, _, cur, spent = state
        nxt = level(i + 1, g_sg)
        return i + 1, cur, nxt, spent + costs[i + 1]

    init = (1, level(0, g_sg), level(1, g_sg), costs[0] + costs[1])
    accepted, _, _, spent = jax.lax.while_loop(cond, body, init)
    accepted = jax.lax.stop_gradient(accepted)

    prev = level(accepted - 1, g)
    cur = level(accepted, g)
    mean_error, cov_error = errors(prev, cur)
    finite = cur[2] & prev[2]
    met = done(prev, cur)
    return cur[0], cur[1], mean_error, cov_error, finite, met, spent


_SOBOL_BITS = 52  # (s + 1/2) / 2**52 < 1 exactly in float64 for s < 2**52


def _sobol_normal_points(level, d, replicates, key):
    with jax.ensure_compile_time_eval():
        ints = sobol_integer_points(level, d, bits=_SOBOL_BITS)
    keys = jax.random.split(key, replicates)
    scrambled = jax.vmap(
        lambda k: scramble_integers(
            ints, method=LinearMatrixScramble(), key=k, bits=_SOBOL_BITS
        )
    )(keys)
    u = (scrambled.astype(jnp.float64) + 0.5) / 2.0**_SOBOL_BITS
    return jax.scipy.special.ndtri(u)  # (replicates, 2**level, d)


def _rqmc_moments(g, z):
    values = jax.vmap(jax.vmap(g))(z)  # (R, N, m)
    rep_mean = values.mean(axis=1)
    rep_dev = values - rep_mean[:, None, :]
    rep_cov = jnp.einsum("rni,rnj->rij", rep_dev, rep_dev) / values.shape[1]
    mean = rep_mean.mean(axis=0)
    dev = values - mean
    cov = jnp.einsum("rni,rnj->ij", dev, dev) / (values.shape[0] * values.shape[1])
    r = values.shape[0]
    mean_error = rep_mean.std(axis=0, ddof=1) / jnp.sqrt(r)
    cov_error = rep_cov.std(axis=0, ddof=1) / jnp.sqrt(r)
    return mean, cov, mean_error, cov_error, jnp.all(jnp.isfinite(values))


def _scrambled_sobol(g, d, epsabs, epsrel, max_evaluations, method, key):
    if key is None:
        raise TypeError("ScrambledSobolNormal requires an explicit JAX key")
    r = method.replicates
    if r < 2:
        raise ValueError("ScrambledSobolNormal needs at least 2 replicates")
    top = (max_evaluations // r).bit_length() - 1
    levels = list(range(method.initial_level, top + 1))
    if not levels:
        raise ValueError(
            f"max_evaluations must allow {r} replicates of "
            f"2**{method.initial_level} points"
        )
    point_sets = [_sobol_normal_points(lv, d, r, key) for lv in levels]
    costs = jnp.asarray([r * 2**lv for lv in levels])

    def level(i, gg):
        return jax.lax.switch(i, [lambda z=z: _rqmc_moments(gg, z) for z in point_sets])

    def done(out):
        return _tolerance_met(out[0], out[2], epsabs, epsrel) & _tolerance_met(
            out[1], out[3], epsabs, epsrel
        )

    g_sg = lambda z: jax.lax.stop_gradient(g(z))  # noqa: E731
    last = len(levels) - 1

    def cond(state):
        i, out, _ = state
        return (i < last) & ~done(out) & out[4]

    def body(state):
        i, _, spent = state
        return i + 1, level(i + 1, g_sg), spent + costs[i + 1]

    accepted, _, spent = jax.lax.while_loop(cond, body, (0, level(0, g_sg), costs[0]))
    accepted = jax.lax.stop_gradient(accepted)
    out = level(accepted, g)
    return out[0], out[1], out[2], out[3], out[4], done(out), spent


def propagate(
    f: Callable,
    inputs: GaussianInput,
    *,
    method: Linearized | TensorGaussHermite | SparseGaussHermite | ScrambledSobolNormal,
    epsabs: float = 0.0,
    epsrel: float = 1.0e-8,
    max_evaluations: int = 4096,
    key=None,
) -> PropagationResult:
    r"""Mean and covariance of ``f(x)`` for :math:`x \sim \mathcal N(\mu, \Sigma)`.

    Args:
        f: Model mapping a ``(d,)`` input to a scalar or ``(m,)`` array.
        inputs: The Gaussian input.
        method: :class:`Linearized`, :class:`TensorGaussHermite`,
            :class:`SparseGaussHermite` or :class:`ScrambledSobolNormal`.
        epsabs, epsrel: Per-entry tolerance ``max(epsabs, epsrel * |value|)``.
        max_evaluations: Static cap on model evaluations (quadrature methods).
        key: JAX key for :class:`ScrambledSobolNormal` (ignored otherwise).

    Returns:
        :class:`PropagationResult`. Derivatives of every field flow through
        ``f``, :math:`\mu` and :math:`\Sigma` with the accepted rule held fixed.
    """
    g, valid, d = _whitened(f, inputs)
    if isinstance(method, Linearized):
        out = _linearized(g, d, epsabs, epsrel)
    elif isinstance(method, TensorGaussHermite):
        out = _tensor_gauss_hermite(g, d, epsabs, epsrel, max_evaluations)
    elif isinstance(method, SparseGaussHermite):
        out = _sparse_gauss_hermite(g, d, epsabs, epsrel, max_evaluations)
    elif isinstance(method, ScrambledSobolNormal):
        out = _scrambled_sobol(g, d, epsabs, epsrel, max_evaluations, method, key)
    else:
        raise TypeError(f"unknown propagation method {method!r}")
    mean, cov, mean_error, cov_error, finite, met, evaluations = out
    status = jnp.where(
        ~valid,
        PropagationStatus.INVALID_INPUT,
        jnp.where(
            ~finite,
            PropagationStatus.NONFINITE,
            jnp.where(
                met, PropagationStatus.CONVERGED, PropagationStatus.NOT_CONVERGED
            ),
        ),
    )
    return PropagationResult(
        mean, cov, mean_error, cov_error, status, jnp.asarray(evaluations)
    )
