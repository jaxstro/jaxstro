"""Analytic oracles for Gaussian-input moment propagation (frozen plan,
docs/plans/2026-12-15-uncertainty-propagation-design.md, items 1-7)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxstro.uncertainty import (
    GaussianInput,
    Linearized,
    PropagationStatus,
    ScrambledSobolNormal,
    SparseGaussHermite,
    TensorGaussHermite,
    propagate,
)

jax.config.update("jax_enable_x64", True)

MU = jnp.array([0.3, -0.7])
SIGMA = jnp.array([[0.5, 0.1], [0.1, 0.2]])
INP = GaussianInput(MU, SIGMA)
A = jnp.array([[1.0, 0.4], [0.4, -0.6]])
METHODS = [Linearized(), TensorGaussHermite(), SparseGaussHermite()]


def test_linear_model_is_exact_for_every_method():
    B = jnp.array([[1.0, 2.0], [-0.5, 3.0], [0.2, 0.0]])
    b = jnp.array([1.0, -2.0, 0.5])
    for m in METHODS:
        r = propagate(lambda x: B @ x + b, INP, method=m, epsrel=1e-12)
        np.testing.assert_allclose(r.mean, B @ MU + b, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(r.cov, B @ SIGMA @ B.T, rtol=1e-13, atol=1e-14)
        assert int(r.status) == PropagationStatus.CONVERGED


def test_quadratic_model_moments():
    def f(x):
        return x @ A @ x

    mean = jnp.trace(A @ SIGMA) + MU @ A @ MU
    var = 2.0 * jnp.trace(A @ SIGMA @ A @ SIGMA) + 4.0 * MU @ A @ SIGMA @ A @ MU
    r = propagate(f, INP, method=TensorGaussHermite(), epsrel=1e-12)
    np.testing.assert_allclose(r.mean[0], mean, rtol=1e-13)
    np.testing.assert_allclose(r.cov[0, 0], var, rtol=1e-13)
    assert int(r.status) == PropagationStatus.CONVERGED
    # Linearized misses tr(A Sigma) in the mean and 2 tr((A Sigma)^2) in the
    # variance; its error estimate is exactly those terms.
    lin = propagate(f, INP, method=Linearized(), epsrel=1e-8)
    np.testing.assert_allclose(lin.mean_error[0], abs(jnp.trace(A @ SIGMA)), rtol=1e-13)
    np.testing.assert_allclose(
        lin.cov_error[0, 0], 2.0 * jnp.trace(A @ SIGMA @ A @ SIGMA), rtol=1e-13
    )
    np.testing.assert_allclose(lin.mean[0] + jnp.trace(A @ SIGMA), mean, rtol=1e-13)
    assert int(lin.status) == PropagationStatus.NOT_CONVERGED


def test_lognormal_meets_tolerance_and_its_error_bounds_the_truth():
    a = jnp.array([0.8, -0.5])
    s2 = a @ SIGMA @ a
    mean = jnp.exp(a @ MU + 0.5 * s2)
    var = mean**2 * jnp.expm1(s2)
    r = propagate(
        lambda x: jnp.exp(a @ x), INP, method=TensorGaussHermite(), epsrel=1e-10
    )
    assert int(r.status) == PropagationStatus.CONVERGED
    assert abs(float(r.mean[0] - mean)) <= max(float(r.mean_error[0]), 1e-15 * mean)
    assert abs(float(r.cov[0, 0] - var)) <= max(float(r.cov_error[0, 0]), 1e-15 * var)
    np.testing.assert_allclose(r.mean[0], mean, rtol=1e-10)
    np.testing.assert_allclose(r.cov[0, 0], var, rtol=1e-10)


def test_sine_mean():
    mu, s = 0.4, 0.9
    inp = GaussianInput(jnp.array([mu]), jnp.array([[s * s]]))
    r = propagate(
        lambda x: jnp.sin(x[0]), inp, method=TensorGaussHermite(), epsrel=1e-12
    )
    np.testing.assert_allclose(r.mean[0], np.sin(mu) * np.exp(-0.5 * s * s), rtol=1e-12)
    var = (
        0.5 * (1.0 - np.cos(2 * mu) * np.exp(-2 * s * s))
        - (np.sin(mu) * np.exp(-0.5 * s * s)) ** 2
    )
    np.testing.assert_allclose(r.cov[0, 0], var, rtol=1e-11)
    assert int(r.status) == PropagationStatus.CONVERGED


@pytest.mark.parametrize("snr", [10.0, 1.0])
def test_inverse_reports_nonconvergence_when_the_moment_does_not_exist(snr):
    """E[1/x] for x ~ N(mu, sigma^2) does not exist (the density is non-zero at
    x = 0). At mu/sigma = 10 the Gauss-Hermite nodes never come near 0 and the
    rules agree to the tolerance used; at mu/sigma = 1 they cannot."""
    inp = GaussianInput(jnp.array([snr]), jnp.array([[1.0]]))
    r = propagate(lambda x: 1.0 / x[0], inp, method=TensorGaussHermite(), epsrel=1e-3)
    if snr == 1.0:
        assert int(r.status) != PropagationStatus.CONVERGED
    else:
        # 1/x near mu = 10: mean 1/mu (1 + 1/mu^2 + 3/mu^4 + ...), the
        # asymptotic series of the principal value.
        np.testing.assert_allclose(r.mean[0], 0.1 * (1 + 0.01 + 3e-4), rtol=1e-3)


def test_invalid_covariance_is_reported():
    bad = GaussianInput(MU, jnp.array([[1.0, 2.0], [2.0, 1.0]]))
    r = propagate(lambda x: x[0], bad, method=TensorGaussHermite())
    assert int(r.status) == PropagationStatus.INVALID_INPUT


def test_gradients_match_the_analytic_lognormal_derivative():
    a = jnp.array([0.8, -0.5])

    def mean_of(mu, cov):
        r = propagate(
            lambda x: jnp.exp(a @ x),
            GaussianInput(mu, cov),
            method=TensorGaussHermite(),
            epsrel=1e-11,
        )
        return r.mean[0]

    g_mu, g_cov = jax.grad(mean_of, argnums=(0, 1))(MU, SIGMA)
    m = jnp.exp(a @ MU + 0.5 * a @ SIGMA @ a)
    np.testing.assert_allclose(g_mu, m * a, rtol=1e-9)
    # d/dSigma of exp(0.5 a^T Sigma a) is 0.5 m a a^T (Sigma treated as a full
    # matrix; the Cholesky derivative symmetrizes it).
    np.testing.assert_allclose(
        0.5 * (g_cov + g_cov.T), 0.5 * m * jnp.outer(a, a), rtol=1e-9
    )


def test_jit_and_vmap_agree_with_eager():
    f = lambda x: jnp.array([jnp.exp(0.3 * x[0]), x[0] * x[1]])  # noqa: E731

    def run(mu):
        return propagate(  # noqa: E731
            f, GaussianInput(mu, SIGMA), method=TensorGaussHermite(), epsrel=1e-10
        ).cov

    eager = run(MU)
    np.testing.assert_allclose(jax.jit(run)(MU), eager, rtol=1e-12)
    batched = jax.vmap(run)(jnp.stack([MU, MU + 0.1]))
    np.testing.assert_allclose(batched[0], eager, rtol=1e-12)
    np.testing.assert_allclose(batched[1], run(MU + 0.1), rtol=1e-12)


def _lognormal_6d():
    a = jnp.linspace(-0.4, 0.5, 6)
    mu = jnp.linspace(0.1, -0.3, 6)
    b = jax.random.normal(jax.random.PRNGKey(3), (6, 6))
    cov = 0.05 * (b @ b.T) / 6 + 0.02 * jnp.eye(6)
    s2 = a @ cov @ a
    mean = jnp.exp(a @ mu + 0.5 * s2)
    return a, GaussianInput(mu, cov), mean, mean**2 * jnp.expm1(s2)


def test_sobol_errors_are_calibrated_on_a_six_dimensional_lognormal():
    """Over 32 independent keys, the pulls (estimate - truth) / reported error of
    the mean are standard-normal-like: none beyond 4.5 and at least 28 within 2.5."""
    a, inp, mean, _ = _lognormal_6d()
    method = ScrambledSobolNormal(replicates=16, initial_level=8)

    def pull(k):
        r = propagate(
            lambda x: jnp.exp(a @ x),
            inp,
            method=method,
            epsrel=1e-12,
            max_evaluations=16 * 2**8,
            key=k,
        )
        return (r.mean[0] - mean) / r.mean_error[0]

    pulls = np.asarray(jax.vmap(pull)(jax.random.split(jax.random.PRNGKey(0), 32)))
    assert np.all(np.abs(pulls) < 4.5)
    assert np.sum(np.abs(pulls) < 2.5) >= 28


def test_sobol_converges_and_its_gradient_tracks_the_analytic_one():
    """Measured: relative errors fall as about N^-1.15 per replicate (mean 1.6e-4,
    6.2e-6, 2.6e-7 at 2^8, 2^12, 2^16 points); the variance meets 1e-4 by 2^14."""
    a, inp, mean, var = _lognormal_6d()
    method = ScrambledSobolNormal()
    run = lambda mu: propagate(  # noqa: E731
        lambda x: jnp.exp(a @ x),
        GaussianInput(mu, inp.cov),
        method=method,
        epsrel=1e-4,
        max_evaluations=2**20,
        key=jax.random.PRNGKey(5),
    )
    r = run(inp.mean)
    assert int(r.status) == PropagationStatus.CONVERGED
    assert abs(float(r.mean[0] - mean)) < 5.0 * float(r.mean_error[0])
    assert abs(float(r.cov[0, 0] - var)) < 5.0 * float(r.cov_error[0, 0])
    g = jax.grad(lambda mu: run(mu).mean[0])(inp.mean)
    np.testing.assert_allclose(g, mean * a, rtol=1e-4, atol=1e-6)


def test_sobol_reports_nonconvergence_for_a_moment_that_does_not_exist():
    inp = GaussianInput(jnp.array([1.0]), jnp.array([[1.0]]))
    r = propagate(
        lambda x: 1.0 / x[0],
        inp,
        method=ScrambledSobolNormal(),
        epsrel=1e-3,
        max_evaluations=2**16,
        key=jax.random.PRNGKey(1),
    )
    assert int(r.status) != PropagationStatus.CONVERGED


def test_smolyak_levels_integrate_polynomials_of_rising_total_degree():
    """Measured exact total degree of the q = d + k rules: 1, 3, 7, 11 for k = 0-3."""
    from math import prod

    from scipy.special import factorial2

    from jaxstro.uncertainty.propagate import _smolyak_rule

    def moment(a):
        return 0.0 if a % 2 else (1.0 if a == 0 else float(factorial2(a - 1)))

    for k, degree in enumerate((1, 3, 7, 11)):
        x, w = (np.asarray(v) for v in _smolyak_rule(3, k))
        np.testing.assert_allclose(w.sum(), 1.0, rtol=1e-14)
        powers = [
            (a, b, degree - a - b)
            for a in range(degree + 1)
            for b in range(degree + 1 - a)
        ]
        for pw in powers:
            got = np.sum(w * np.prod(x ** np.array(pw), axis=1))
            want = prod(moment(p) for p in pw)
            assert abs(got - want) <= 1e-11 * max(1.0, want), (k, pw)


def test_sparse_rule_on_a_six_dimensional_lognormal():
    """Measured at the top level (4417 points): true relative errors 1.5e-14 (mean)
    and 4e-10 (variance); the reported level-difference errors, 7e-11 and 6e-7, are
    conservative. A 1e-12 request is honestly NOT_CONVERGED."""
    a, inp, mean, var = _lognormal_6d()

    def run(mu, eps):
        return propagate(
            lambda x: jnp.exp(a @ x),
            GaussianInput(mu, inp.cov),
            method=SparseGaussHermite(),
            epsrel=eps,
            max_evaluations=20_000,
        )

    r = run(inp.mean, 1e-6)
    assert int(r.status) == PropagationStatus.CONVERGED
    assert abs(float(r.mean[0] - mean)) <= float(r.mean_error[0])
    assert abs(float(r.cov[0, 0] - var)) <= float(r.cov_error[0, 0])
    np.testing.assert_allclose(r.mean[0], mean, rtol=1e-12)
    np.testing.assert_allclose(r.cov[0, 0], var, rtol=1e-8)
    assert int(run(inp.mean, 1e-12).status) == PropagationStatus.NOT_CONVERGED
    g = jax.grad(lambda mu: run(mu, 1e-6).mean[0])(inp.mean)
    np.testing.assert_allclose(g, mean * a, rtol=1e-10)


def test_sparse_rule_reports_nonconvergence_for_inverse():
    inp = GaussianInput(jnp.array([1.0]), jnp.array([[1.0]]))
    r = propagate(lambda x: 1.0 / x[0], inp, method=SparseGaussHermite(), epsrel=1e-3)
    assert int(r.status) != PropagationStatus.CONVERGED
