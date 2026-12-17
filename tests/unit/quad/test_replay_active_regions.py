"""The replay derivative costs the accepted regions, not the region capacity.

The adaptive controller stores its accepted regions in the first slots of arrays
sized by ``max_regions``. The replay derivative, forward and reverse, must
evaluate the integrand on those regions only: ``active_regions * 21`` nodes for
Gauss-Kronrod 21, whatever ``max_regions`` is. The integrand counts its nodes
through a host callback; the count of the derivative is the count of the
derivative computation minus that of the value alone (the adaptive solve).

The derivative is also checked against closed forms at second order and under
the transformations that compose with replay (vmap, lax.map with checkpoint).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxstro import quad

jax.config.update("jax_enable_x64", True)

NODES = {"count": 0}


def _count(x):
    NODES["count"] += int(np.size(x))


def _lorentzian(q, max_regions, *, count=False):
    # int_0^1 q / (1 + q^2 x^2) dx = arctan(q); a narrow peak at x = 0 for large q
    def integrand(x, p):
        if count:
            jax.debug.callback(_count, x)
        return p / (1.0 + (p * x) ** 2)

    return quad.integrate(
        integrand,
        quad.Interval(0.0, 1.0),
        args=q,
        method=quad.GaussKronrod(21),
        epsabs=0.0,
        epsrel=1e-12,
        max_evaluations=21 * 3 * max_regions,
        max_regions=max_regions,
    )


def _nodes(fun, q):
    jax.block_until_ready(fun(q))  # compile
    NODES["count"] = 0
    jax.block_until_ready(fun(q))
    return NODES["count"]


@pytest.mark.parametrize("max_regions", [16, 64, 256])
def test_derivative_evaluates_only_accepted_regions(max_regions):
    q = 30.0
    active = int(_lorentzian(q, max_regions).work.active_regions)
    assert 1 < active < 16  # the peak needs several regions, far below capacity

    value = jax.jit(lambda p: _lorentzian(p, max_regions, count=True).value)
    forward = jax.jit(
        lambda p: jax.jvp(
            lambda r: _lorentzian(r, max_regions, count=True).value, (p,), (1.0,)
        )
    )
    reverse = jax.jit(
        jax.value_and_grad(lambda p: _lorentzian(p, max_regions, count=True).value)
    )
    solve = _nodes(value, q)
    assert _nodes(forward, q) - solve == 21 * active
    assert _nodes(reverse, q) - solve == 21 * active


def _exact_first(q):
    return 1.0 / (1.0 + q**2)


def _exact_second(q):
    return -2.0 * q / (1.0 + q**2) ** 2


SECOND = {
    "hessian": jax.hessian,
    "jacrev_jacrev": lambda f: jax.jacrev(jax.jacrev(f)),
    "jacfwd_jacfwd": lambda f: jax.jacfwd(jax.jacfwd(f)),
    "jacfwd_jacrev": lambda f: jax.jacfwd(jax.jacrev(f)),
}


@pytest.mark.parametrize("name", list(SECOND))
def test_second_derivative_of_the_accepted_formula(name):
    q = jnp.array(3.0)
    second = jax.jit(SECOND[name](lambda p: _lorentzian(p, 64).value))(q)
    # the accepted formula's derivative matches the integral's to its tolerance
    assert second == pytest.approx(float(_exact_second(q)), rel=1e-8)


@pytest.mark.parametrize("name", list(SECOND))
def test_second_derivative_under_vmap(name):
    qs = jnp.array([0.3, 3.0, 30.0])  # different numbers of accepted regions
    second = jax.jit(jax.vmap(SECOND[name](lambda p: _lorentzian(p, 64).value)))(qs)
    np.testing.assert_allclose(second, _exact_second(qs), rtol=1e-8)


def test_vmap_of_jvp_and_jvp_of_vmap_agree():
    qs = jnp.array([0.3, 3.0, 30.0, 1.0])

    def one(p):
        return _lorentzian(p, 64).value

    vmap_jvp = jax.jit(jax.vmap(lambda p: jax.jvp(one, (p,), (1.0,))[1]))(qs)
    jvp_vmap = jax.jit(lambda p: jax.jvp(jax.vmap(one), (p,), (jnp.ones_like(p),))[1])(
        qs
    )
    np.testing.assert_allclose(vmap_jvp, _exact_first(qs), rtol=1e-9)
    np.testing.assert_allclose(jvp_vmap, vmap_jvp, rtol=1e-14)


def test_gradient_through_checkpointed_lax_map_of_vmap():
    # The pattern of a batched likelihood: lax.map over checkpointed vmapped batches
    qs = jnp.array([0.3, 3.0, 30.0, 1.0, 10.0, 0.5])

    def total(scale):
        batch = jax.checkpoint(jax.vmap(lambda p: _lorentzian(p, 64).value))
        return jnp.sum(jax.lax.map(batch, (scale * qs).reshape(3, 2)))

    gradient = jax.jit(jax.grad(total))(1.0)
    forward = jax.jit(jax.jacfwd(total))(1.0)
    exact = jnp.sum(qs * _exact_first(qs))
    assert gradient == pytest.approx(float(exact), rel=1e-9)
    assert gradient == pytest.approx(float(forward), rel=1e-13)
