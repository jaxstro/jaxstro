"""Van Albada gated slopes (``lagrangian_remap.albada_gated_slopes``): second order beside a jump, the derived bound,
zero at an extremum and beside a flat neighbour, round-off read as flat."""

import jax
import jax.numpy as jnp
import numpy as np

from jaxstro.numerics import lagrangian_remap as lr

jax.config.update("jax_enable_x64", True)

_ALBADA = jax.jit(lr.albada_gated_slopes)
_GATED = jax.jit(lr.gated_slopes)
_MID = jax.jit(jax.vmap(lambda q: lr.albada_gated_slopes(q, jnp.ones(3))[1]))
_GL = np.polynomial.legendre.leggauss(12)


def _avg(f, lo, hi):
    """Exact cell averages of f over [lo, hi] (12-point Gauss-Legendre; f is linear on each side of the jump)."""
    x = 0.5 * (hi - lo)[:, None] * _GL[0][None] + 0.5 * (hi + lo)[:, None]
    return (f(x) * _GL[1][None]).sum(axis=1) / 2.0


def _child_error(slopes, n):
    """Max error of the two halves of the cell below a jump at m = 0.5: 0.3 + 0.4 (m - 0.5) below, 0.7 above, n cells
    whose masses vary by +-30 %, with a face at the jump."""
    f = lambda m: np.where(m < 0.5, 0.3 + 0.4 * (m - 0.5), 0.7)  # noqa: E731
    dm = 1.0 + 0.3 * np.sin(2 * np.pi * (np.arange(n) + 0.5) / n * 3)
    k = n // 2
    dm = np.concatenate([dm[:k] / dm[:k].sum() * 0.5, dm[k:] / dm[k:].sum() * 0.5])
    mf = np.concatenate([[0.0], np.cumsum(dm)])
    q = _avg(f, mf[:-1], mf[1:])
    s = float(slopes(jnp.asarray(q), jnp.asarray(dm))[k - 1])
    lo, mid, hi = mf[k - 1 : k], 0.5 * (mf[k - 1 : k] + mf[k : k + 1]), mf[k : k + 1]
    return max(
        abs(q[k - 1] - s * dm[k - 1] / 4 - _avg(f, lo, mid)[0]),
        abs(q[k - 1] + s * dm[k - 1] / 4 - _avg(f, mid, hi)[0]),
    )


def test_children_beside_a_jump_are_second_order():
    """Fails if the slope beside a jump is not the side's own change (``gated_slopes`` gives 40 a^3 / b^2 there, so its
    children are first order): halving the cells divides the error of the cell below the jump by 4. Measured
    2026-10-23, N 64-2048: order 2.00 (9.0e-8 at N 1024) against 1.00 (9.2e-5) for ``gated_slopes``, which is the
    premise that this case separates a limiter that flattens beside a jump."""
    e = {n: (_child_error(_ALBADA, n), _child_error(_GATED, n)) for n in (256, 1024)}
    order_albada = np.log2(e[256][0] / e[1024][0]) / 2
    order_gated = np.log2(e[256][1] / e[1024][1]) / 2
    print(e, order_albada, order_gated)
    assert 1.9 < order_albada < 2.1 and 0.9 < order_gated < 1.1
    assert e[1024][0] < 3e-7


def test_bound_zero_at_extremum_and_beside_a_flat_cell():
    """Fails if a slope exceeds the derived bound (1 + sqrt 2) / 2 min(|a|, |b|), which keeps halved and quartered
    children inside their neighbours' means at any mass ratio, or if a slope is nonzero at an extremum or beside an
    exactly flat neighbour (a split child would make a composition inversion). Three equal cells (0, 1, 1 + t): the
    slope is ave(1, t) = t (1 + t) / (1 + t^2), whose maximum over t > 1 is the bound, at t = 1 + sqrt 2."""
    t = jnp.logspace(-3, 3, 4001)
    up = np.asarray(
        _MID(jnp.stack([jnp.zeros_like(t), jnp.ones_like(t), 1.0 + t], axis=1))
    )
    ratio = up / np.minimum(1.0, np.asarray(t))
    bound = 0.5 * (1.0 + np.sqrt(2.0))
    print(ratio.max(), t[np.argmax(ratio)])
    assert ratio.max() <= bound * (1.0 + 1e-14) and ratio.max() > bound * (1.0 - 1e-5)
    np.testing.assert_allclose(
        up, np.asarray(t * (1 + t) / (1 + t * t)), rtol=1e-12
    )  # eq (37) at eps -> 0
    down = np.asarray(
        _MID(jnp.stack([jnp.zeros_like(t), jnp.ones_like(t), 1.0 - t], axis=1))
    )
    np.testing.assert_array_equal(down, 0.0)  # a maximum in the middle cell
    flat = np.asarray(_MID(jnp.array([[0.61, 0.61, 0.62], [0.62, 0.61, 0.61]])))
    np.testing.assert_array_equal(flat, 0.0)


def test_round_off_differences_read_as_flat():
    """Fails if the gate switches on a difference at the round-off level: with ``gated_slopes``' floor at 1e-15 the
    slope's derivative was the ratio of two round-off differences (AD -0.237 against FD 0 at a split child of MESA
    model 192, 2026-10-23). A side change of 1.1e-15 of the field beside a step of 1e-3 sits at z = 1.1e-3 of the gate
    (psi 1.3e-8): the slope is below 1e-20 of the field and its derivative below 1e-6."""

    def mid(d):
        return lr.albada_gated_slopes(
            jnp.stack([1.0, 1.0 + d, 1.0 + d + 1e-3]), jnp.ones(3)
        )[1]

    s, g = jax.jit(jax.value_and_grad(mid))(jnp.float64(1e-15))
    print(float(s), float(g))
    assert abs(float(s)) < 1e-20 and abs(float(g)) < 1e-6
