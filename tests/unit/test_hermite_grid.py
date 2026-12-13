"""Tests for the C1 tensor-product Hermite grid interpolant."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxstro.numerics.hermite_grid import (
    hermite_grid_eval,
    hermite_grid_interp,
    hermite_grid_nodes,
)
from jaxstro.numerics.regular_grid import regular_grid_interp

X = jnp.array([0.0, 0.7, 1.5, 2.0, 3.1])
Y = jnp.array([-1.0, 0.0, 0.4, 2.0])
Z = jnp.array([0.0, 1.0, 1.3, 2.5])


def _quad(x, y, z):
    return (
        1.0
        + 2.0 * x
        - y
        + 0.5 * z
        + x * y
        - 0.3 * y * z
        + 0.2 * x * z
        + x * x * y
        - 0.4 * y * y * z
        + 0.1 * z * z
    )


def _grid3():
    xx, yy, zz = jnp.meshgrid(X, Y, Z, indexing="ij")
    return _quad(xx, yy, zz)


@pytest.fixture(scope="module")
def nodes_central():
    return hermite_grid_nodes((X, Y, Z), _grid3(), slopes="central")


def test_central_slopes_reproduce_tensor_quadratic_on_nonuniform_grid(nodes_central):
    """A wrong Hermite basis scaling by cell width, a wrong bit order of the mixed
    derivatives, or a wrong non-uniform slope would miss a function that is
    quadratic along each axis, which the central slopes and the cubic basis
    represent exactly. Tolerance: float64 round-off."""
    key = jax.random.PRNGKey(0)
    u = jax.random.uniform(key, (200, 3))
    lo = jnp.array([X[0], Y[0], Z[0]])
    hi = jnp.array([X[-1], Y[-1], Z[-1]])
    xi = lo + u * (hi - lo)
    got = hermite_grid_eval((X, Y, Z), nodes_central, xi)
    np.testing.assert_allclose(got, _quad(xi[:, 0], xi[:, 1], xi[:, 2]), atol=1e-11)


@pytest.mark.parametrize("slopes", ["pchip", "central"])
def test_nodes_reproduced_exactly(slopes):
    """The interpolant must return the table value at every node."""
    vals = jnp.sin(X[:, None] + 2.0 * Y[None, :]) * jnp.cos(Y[None, :])
    nodes = hermite_grid_nodes((X, Y), vals, slopes=slopes)
    xx, yy = jnp.meshgrid(X, Y, indexing="ij")
    xi = jnp.stack([xx, yy], axis=-1)
    got = hermite_grid_eval((X, Y), nodes, xi)
    np.testing.assert_allclose(got, vals, atol=1e-13)


def test_first_derivative_continuous_across_cell_faces_where_linear_has_a_kink():
    """C1 claim: d/dx is continuous at an interior node. The multilinear
    interpolant of the same data has a jump equal to the slope difference of the
    adjacent cells, which is the failure this guards against."""
    vals = jnp.sin(X[:, None]) * (1.0 + Y[None, :] ** 2)
    nodes = hermite_grid_nodes((X, Y), vals)
    d = 1e-9
    xk = X[2]
    y0 = 0.25

    def f(x):
        return hermite_grid_eval((X, Y), nodes, jnp.array([x, y0]))

    def g(x):
        return regular_grid_interp((X, Y), vals, jnp.array([x, y0]))

    jump_h = abs(jax.grad(f)(xk + d) - jax.grad(f)(xk - d))
    jump_l = abs(jax.grad(g)(xk + d) - jax.grad(g)(xk - d))
    assert jump_h < 1e-7
    assert jump_l > 1e-2


def test_outside_is_nan_and_gradient_inside_is_finite():
    """Silent extrapolation or a NaN gradient inside the box would corrupt a fit."""
    vals = _grid3()
    nodes = hermite_grid_nodes((X, Y, Z), vals)
    out = hermite_grid_eval(
        (X, Y, Z), nodes, jnp.array([[3.2, 0.0, 1.0], [1.0, 0.0, 1.0]])
    )
    assert bool(jnp.isnan(out[0])) and bool(jnp.isfinite(out[1]))
    g = jax.grad(lambda p: hermite_grid_eval((X, Y, Z), nodes, p))(
        jnp.array([1.0, 0.1, 1.1])
    )
    assert bool(jnp.all(jnp.isfinite(g)))


def test_pchip_does_not_overshoot_a_step():
    """PCHIP slopes keep a monotone step monotone in every cell (no ringing)."""
    x = jnp.linspace(0.0, 1.0, 9)
    y = jnp.array([0.0, 1.0])
    vals = jnp.where(x[:, None] > 0.5, 1.0, 0.0) * jnp.ones((9, 2))
    xi = jnp.stack([jnp.linspace(0.0, 1.0, 400), jnp.full(400, 0.5)], axis=-1)
    got = hermite_grid_interp((x, y), vals, xi, slopes="pchip")
    assert float(got.min()) >= -1e-12 and float(got.max()) <= 1.0 + 1e-12


def test_gradient_at_an_edge_node_is_the_one_sided_slope():
    """Catches a clip at the box face that halves the gradient at a query exactly on the edge node (jnp.clip splits
    the derivative of a max/min tie). Reference: f = 3 x on [0, 1], exact for the cubic Hermite with any slopes."""
    import jax
    import jax.numpy as jnp

    from jaxstro.numerics.hermite_grid import hermite_grid_eval, hermite_grid_nodes

    x = jnp.linspace(0.0, 1.0, 5)
    nodes = hermite_grid_nodes((x,), 3.0 * x, slopes="central")
    g = jax.grad(lambda q: hermite_grid_eval((x,), nodes, q[None, None])[0])
    assert abs(float(g(jnp.float64(1.0))) - 3.0) < 1e-12
    assert abs(float(g(jnp.float64(0.0))) - 3.0) < 1e-12
