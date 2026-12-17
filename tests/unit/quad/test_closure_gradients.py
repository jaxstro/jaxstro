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


def _recording_integrand():
    """``f(x; a, b) = a x^2 + h(b, x)`` with ``h = sin(b x)`` under its own
    derivative rule, which records whether the tangent of ``b`` it is handed is
    a symbolic zero (``True``) or an array (``False``)."""
    from jax.custom_derivatives import SymbolicZero

    seen = []

    @jax.custom_jvp
    def h(b, x):
        return jnp.sin(b * x)

    def h_jvp(primals, tangents):
        b, x = primals
        b_dot, x_dot = tangents
        seen.append(isinstance(b_dot, SymbolicZero))
        out = jnp.sin(b * x)
        tangent = jnp.zeros_like(out)
        if not isinstance(b_dot, SymbolicZero):
            tangent = tangent + x * jnp.cos(b * x) * b_dot
        if not isinstance(x_dot, SymbolicZero):
            tangent = tangent + b * jnp.cos(b * x) * x_dot
        return out, tangent

    h.defjvp(h_jvp, symbolic_zeros=True)

    def integral(a, b, upper=1.0):
        return quad.integrate(
            lambda x, args: args[0] * x**2 + h(args[1], x),
            quad.Interval(0.0, upper),
            args=(a, b),
            method=quad.GaussKronrod(21),
            epsabs=0.0,
            epsrel=1e-12,
            max_evaluations=21 * 40,
            max_regions=40,
        ).value

    return integral, seen


@pytest.mark.parametrize("transform", [jax.jacfwd, jax.grad])
def test_replay_keeps_the_tangent_of_an_undifferentiated_argument_symbolic(transform):
    """Differentiating in ``a`` alone must not differentiate the integrand in
    ``b``: the replay hands ``b`` to the integrand as a constant, so a
    derivative rule inside the integrand is never given a tangent array for it
    (here it is not called at all, nothing it depends on being perturbed).
    Forward and reverse mode, and under ``jit``."""
    integral, seen = _recording_integrand()
    a, b = 0.7, 1.3
    for wrap in (lambda f: f, jax.jit):
        seen.clear()
        got = wrap(transform(integral, argnums=0))(a, b)
        assert seen == []
        assert jnp.allclose(got, 1.0 / 3.0, rtol=1e-13, atol=0.0)


@pytest.mark.parametrize("transform", [jax.jacfwd, jax.grad])
def test_replay_differentiates_the_perturbed_arguments_only(transform):
    """The derivative in ``b`` reaches the integrand's rule as an array and is
    exact; a perturbed integration limit alone leaves both arguments
    symbolic; and all three together agree with the separate derivatives."""
    integral, seen = _recording_integrand()
    a, b = 0.7, 1.3
    exact_b = (jnp.cos(b) + b * jnp.sin(b) - 1.0) / b**2
    got = transform(integral, argnums=1)(a, b)
    assert seen and not any(seen)
    assert jnp.allclose(got, exact_b, rtol=1e-13, atol=0.0)

    seen.clear()
    edge = transform(integral, argnums=2)(a, b, 1.0)
    assert all(seen)  # called for the node positions, never with a tangent of b
    assert jnp.allclose(edge, a + jnp.sin(b), rtol=1e-12, atol=0.0)

    together = jax.grad(lambda p: integral(p[0], p[1], p[2]))(jnp.array([a, b, 1.0]))
    assert jnp.allclose(
        together, jnp.array([1.0 / 3.0, exact_b, a + jnp.sin(b)]), rtol=1e-12
    )


def test_replay_with_nothing_perturbed_has_a_zero_tangent():
    """A derivative in a tolerance reaches neither the domain nor the
    arguments: the value's tangent is exactly zero and the integrand is not
    differentiated."""
    integral, seen = _recording_integrand()

    def by_tolerance(epsrel):
        return quad.integrate(
            lambda x, args: args * x**2,
            quad.Interval(0.0, 1.0),
            args=0.7,
            method=quad.GaussKronrod(21),
            epsabs=0.0,
            epsrel=epsrel,
            max_evaluations=21 * 40,
            max_regions=40,
        ).value

    assert jax.jacfwd(by_tolerance)(1e-10) == 0.0
    assert jax.grad(by_tolerance)(1e-10) == 0.0
    assert seen == []
