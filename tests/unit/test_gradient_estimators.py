"""Measure-valued label surrogates: exact unbiasedness by enumeration over all labelings."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxstro.numerics.gradient_estimators import (
    bernoulli_label_surrogate,
    categorical_label_surrogate,
)

jax.config.update("jax_enable_x64", True)

_X = jnp.array([0.3, 1.1, 2.0, 0.7, 1.6, 0.9])


def _probs(theta):
    # Two parameters reach the label probabilities; theta[1] also reaches the observable.
    return jax.nn.sigmoid(theta[0] + 0.8 * jnp.log(_X))


def _g(theta, labels):
    # Non-additive: square of a labelled sum plus a pairwise product of labelled values.
    w = labels * _X * theta[1]
    s = jnp.sum(w)
    return s**2 + jnp.sum(w[:-1] * w[1:])


def _exact_expectation(theta):
    p = _probs(theta)
    total = 0.0
    for bits in itertools.product((0, 1), repeat=_X.shape[0]):
        c = jnp.array(bits)
        weight = jnp.prod(jnp.where(c == 1, p, 1.0 - p))
        total = total + weight * _g(theta, c)
    return total


def _enumerated_estimator_mean(theta, probes=None):
    p = jax.lax.stop_gradient(_probs(theta))
    mean = jnp.zeros(2)
    for bits in itertools.product((0, 1), repeat=_X.shape[0]):
        c = jnp.array(bits)
        weight = jnp.prod(jnp.where(c == 1, p, 1.0 - p))
        grad = jax.grad(
            lambda th: bernoulli_label_surrogate(
                lambda lab: _g(th, lab), _probs(th), c, probes=probes
            )
        )(theta)
        mean = mean + weight * grad
    return mean


def test_bernoulli_surrogate_is_exactly_unbiased_for_nonadditive_observable():
    theta = jnp.array([-0.2, 1.3])
    exact = jax.grad(_exact_expectation)(theta)
    est = _enumerated_estimator_mean(theta)
    np.testing.assert_allclose(est, exact, rtol=1e-12)


def test_value_is_the_observable():
    theta = jnp.array([-0.2, 1.3])
    c = jnp.array([1, 0, 1, 1, 0, 0])
    s = bernoulli_label_surrogate(lambda lab: _g(theta, lab), _probs(theta), c)
    assert float(s) == float(_g(theta, c))


def test_probes_are_unbiased_over_probe_draws():
    # Every probe index set of size 1 has probability 1/N; averaging over them and over
    # labelings reproduces the exact gradient.
    theta = jnp.array([0.4, 0.7])
    exact = jax.grad(_exact_expectation)(theta)
    n = _X.shape[0]
    est = (
        sum(_enumerated_estimator_mean(theta, probes=jnp.array([i])) for i in range(n))
        / n
    )
    np.testing.assert_allclose(est, exact, rtol=1e-12)


def test_additive_observable_has_zero_variance_in_label_gradient():
    # g = sum_i c_i x_i: the label part of the gradient is sum_i dp_i x_i for every labeling.
    theta = jnp.array([0.1, 1.0])
    target = jax.grad(lambda th: jnp.sum(_probs(th) * _X))(theta)[0]
    for bits in [(0,) * 6, (1,) * 6, (1, 0, 1, 0, 1, 0)]:
        g = jax.grad(
            lambda th: bernoulli_label_surrogate(
                lambda lab: jnp.sum(lab * _X), _probs(th), jnp.array(bits)
            )
        )(theta)
        assert float(g[0]) == pytest.approx(float(target), rel=1e-13)


def test_categorical_three_components_exact():
    x = jnp.array([0.5, 1.2, 2.1, 0.8])
    levels = jnp.array([1.0, 2.0, 4.0])

    def probs(t):
        logits = jnp.stack([jnp.zeros_like(x), t * x, -t * x**2], axis=-1)
        return jax.nn.softmax(logits, axis=-1)

    def g(lab):
        v = levels[lab] * x
        return jnp.max(v) + jnp.sum(v) ** 2

    def exact(t):
        p = probs(t)
        tot = 0.0
        for lab in itertools.product(range(3), repeat=4):
            lab = jnp.array(lab)
            tot = tot + jnp.prod(p[jnp.arange(4), lab]) * g(lab)
        return tot

    t0 = 0.6
    p0 = probs(t0)
    est = 0.0
    for lab in itertools.product(range(3), repeat=4):
        lab = jnp.array(lab)
        w = jnp.prod(p0[jnp.arange(4), lab])
        est = est + w * jax.grad(
            lambda t: categorical_label_surrogate(g, probs(t), lab)
        )(t0)
    np.testing.assert_allclose(est, jax.grad(exact)(t0), rtol=1e-12)


# --- RQMC driver and control variates ------------------------------------------------

from jaxstro.numerics.gradient_estimators import (  # noqa: E402
    control_variate_estimate,
    rqmc_expectation,
)


def _genz_product(u):
    # Smooth, mean exactly 1: prod_j (1 + (u_j - 1/2)/2^j)
    j = jnp.arange(1, u.shape[0] + 1)
    return jnp.prod(1.0 + (u - 0.5) / 2.0**j)


def test_rqmc_unbiased_and_reports_error():
    est = rqmc_expectation(
        _genz_product, 6, key=jax.random.PRNGKey(1), level=7, replicates=32
    )
    assert abs(float(est.mean) - 1.0) < 4.0 * float(est.stderr)
    assert est.replicate_means.shape == (32,)


def test_rqmc_converges_faster_than_monte_carlo():
    # Standard error of the replicate mean from 2^7 -> 2^11 points: MC would shrink by 4,
    # scrambled Sobol on a smooth integrand by roughly 2^(4*1.5) = 64.
    se = [
        float(
            rqmc_expectation(
                _genz_product, 6, key=jax.random.PRNGKey(2), level=lv, replicates=32
            ).stderr
        )
        for lv in (7, 11)
    ]
    assert se[0] / se[1] > 16.0, se


def test_rqmc_padding_keeps_marginals_and_independence():
    # D above the Joe-Kuo table: the padded coordinates are uniform and independent.
    from jaxstro.quad._sobol_data import MAX_SOBOL_DIMENSION

    d = MAX_SOBOL_DIMENSION + 4

    def f(u):
        tail = u[-4:]
        head = u[:2]
        return jnp.stack(
            [jnp.mean(tail), (tail[0] - tail[1]) ** 2, (head[0] - tail[2]) ** 2]
        )

    est = rqmc_expectation(f, d, key=jax.random.PRNGKey(3), level=6, replicates=16)
    target = jnp.array([0.5, 1.0 / 6.0, 1.0 / 6.0])
    assert bool(jnp.all(jnp.abs(est.mean - target) < 4.0 * est.stderr))


def test_rqmc_pairwise_statistic_within_realization_is_unbiased():
    # Objects of one realization are separate coordinates of one point: E[(u_a - u_b)^2]=1/6.
    def f(u):
        x = u.reshape(8, 2)[:, 0]
        return jnp.mean((x[:, None] - x[None, :]) ** 2) * 8.0 / 7.0

    est = rqmc_expectation(f, 16, key=jax.random.PRNGKey(4), level=8, replicates=32)
    assert abs(float(est.mean) - 1.0 / 6.0) < 4.0 * float(est.stderr)


def test_control_variate_reduces_error_and_stays_unbiased():
    def f(u):
        y = jnp.exp(u[0]) + 0.1 * u[1]
        return jnp.stack([y, u[0]])  # control: u0 with exact mean 1/2

    raw = rqmc_expectation(f, 2, key=jax.random.PRNGKey(5), level=2, replicates=64)
    cv = control_variate_estimate(
        raw.replicate_means[:, 0], raw.replicate_means[:, 1:], jnp.array([0.5])
    )
    exact = float(jnp.e - 1.0 + 0.05)
    assert abs(float(cv.mean) - exact) < 4.0 * float(cv.stderr)
    assert float(cv.stderr) < 0.5 * float(raw.stderr[0])
