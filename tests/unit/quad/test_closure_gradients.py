"""Derivatives through values an integrand closes over (not passed in ``args``).

The replay derivative rules take the integrand as a static argument. A traced value
captured in its closure therefore had no tangent there: under
``jit(grad(jit(f)))`` the derivative came back as an exact, silent 0.0. These
tests pin the derivative against the closed form for every transformation order.
"""

import jax
import jax.numpy as jnp
import pytest

from jaxstro import quad

jax.config.update("jax_enable_x64", True)

P = 0.7


def _exact_1d(p):
    # d/dp int_0^1 exp(p x) dx = d/dp (e^p - 1)/p
    return (p * jnp.exp(p) - jnp.exp(p) + 1.0) / p**2


def _integral_1d(p):
    result = quad.integrate(
        lambda x: jnp.exp(p * x),
        quad.Interval(0.0, 1.0),
        method=quad.GaussKronrod(21),
        epsabs=0.0,
        epsrel=1e-13,
        max_evaluations=21 * 40,
        max_regions=40,
    )
    return result.value


def _integral_1d_args(p):
    result = quad.integrate(
        lambda x, q: jnp.exp(q * x),
        quad.Interval(0.0, 1.0),
        args=p,
        method=quad.GaussKronrod(21),
        epsabs=0.0,
        epsrel=1e-13,
        max_evaluations=21 * 40,
        max_regions=40,
    )
    return result.value


TRANSFORMS = {
    "grad": lambda f: jax.grad(f),
    "jit_grad": lambda f: jax.jit(jax.grad(f)),
    "grad_jit": lambda f: jax.grad(jax.jit(f)),
    "jit_grad_jit": lambda f: jax.jit(jax.grad(jax.jit(f))),
    "jacfwd_jit": lambda f: jax.jacfwd(jax.jit(f)),
}


@pytest.mark.parametrize("name", TRANSFORMS)
def test_closed_over_parameter_gets_its_derivative_1d(name):
    got = TRANSFORMS[name](_integral_1d)(P)
    assert float(got) == pytest.approx(float(_exact_1d(P)), rel=1e-12)


def test_closure_and_args_agree_1d():
    closed = jax.jit(jax.grad(jax.jit(_integral_1d)))(P)
    explicit = jax.jit(jax.grad(jax.jit(_integral_1d_args)))(P)
    assert float(closed) == pytest.approx(float(explicit), rel=1e-14)


def _integral_2d(p):
    result = quad.integrate(
        lambda x: jnp.exp(p * jnp.sum(x, axis=-1)),
        quad.Hyperrectangle(jnp.zeros(2), jnp.ones(2)),
        method=quad.AdaptiveCubature(),
        epsabs=0.0,
        epsrel=1e-11,
        max_evaluations=20000,
        max_regions=256,
    )
    return result.value


@pytest.mark.parametrize("name", ["grad", "jit_grad_jit", "jacfwd_jit"])
def test_closed_over_parameter_gets_its_derivative_2d(name):
    # d/dp [(e^p - 1)/p]^2 = 2 (e^p - 1)/p * d/dp (e^p - 1)/p
    exact = 2.0 * (jnp.exp(P) - 1.0) / P * _exact_1d(P)
    got = TRANSFORMS[name](_integral_2d)(P)
    assert float(got) == pytest.approx(float(exact), rel=1e-9)
