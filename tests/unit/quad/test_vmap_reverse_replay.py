"""Reverse-mode derivatives through an adaptive integral that is vectorized with vmap.

The regional replay evaluated each stored region under ``lax.cond``. That cond sits
in the tangent program, and under ``vmap`` JAX turns a cond with a batched predicate
into a select that wraps its operands in ``stop_gradient``, which has no transpose
rule: ``grad(vmap(integral))`` raised while ``jacfwd`` and the unbatched ``grad``
worked. Each case batches parameters that need different numbers of regions, so the
inactive slots differ across the batch, and compares the reverse-mode derivative
with its closed form.
"""

import jax
import jax.numpy as jnp
import pytest

from jaxstro import quad

jax.config.update("jax_enable_x64", True)

METHODS = (
    quad.GaussKronrod(21),
    quad.AdaptiveClenshawCurtis(),
    quad.AdaptiveTanhSinh(),
)
Q = jnp.array([0.3, 3.0, 30.0])


def _lorentzian(q, method):
    # int_0^1 q / (1 + q^2 x^2) dx = arctan(q); the peak at x = 0 narrows as q
    # grows, so the three parameters need different numbers of regions.
    return quad.integrate(
        lambda x, p: p / (1.0 + (p * x) ** 2),
        quad.Interval(0.0, 1.0),
        args=q,
        method=method,
        epsabs=0.0,
        epsrel=1e-12,
        max_evaluations=4000,
        max_regions=64,
    ).value


def _exponential_tail(q, method):
    # int_0^inf exp(-q x) dx = 1/q on an infinite domain.
    return quad.integrate(
        lambda x, p: jnp.exp(-p * x),
        quad.RightInfinite(0.0),
        args=q,
        method=method,
        epsabs=0.0,
        epsrel=1e-12,
        max_evaluations=4000,
        max_regions=64,
    ).value


CASES = [
    *(
        pytest.param(
            method, _lorentzian, lambda q: 1.0 / (1.0 + q**2), id=type(method).__name__
        )
        for method in METHODS
    ),
    # Of the regional rules only tanh-sinh accepts an infinite domain.
    pytest.param(
        quad.AdaptiveTanhSinh(),
        _exponential_tail,
        lambda q: -1.0 / q**2,
        id="AdaptiveTanhSinh-infinite",
    ),
]


@pytest.mark.parametrize(("method", "integral", "derivative"), CASES)
def test_reverse_mode_through_vmapped_adaptive_integral(method, integral, derivative):
    def total(scale):
        return jnp.sum(jax.vmap(lambda q: integral(q, method))(scale * Q))

    reverse = jax.grad(total)(1.0)
    forward = jax.jacfwd(total)(1.0)
    exact = jnp.sum(Q * derivative(Q))
    assert jnp.isfinite(reverse)
    assert reverse == pytest.approx(float(exact), rel=1e-9)
    assert reverse == pytest.approx(float(forward), rel=1e-12)


@pytest.mark.parametrize("method", METHODS, ids=lambda m: type(m).__name__)
def test_per_element_gradient_under_vmap(method):
    gradients = jax.vmap(jax.grad(lambda q: _lorentzian(q, method)))(Q)
    exact = 1.0 / (1.0 + Q**2)
    assert jnp.max(jnp.abs(gradients / exact - 1.0)) < 1e-9
