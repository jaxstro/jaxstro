"""Gated slopes (``lagrangian_remap.gated_slopes``): no new extremum, the derived bound, C^2, central on smooth data."""

import jax
import jax.numpy as jnp
import numpy as np

from jaxstro.numerics import lagrangian_remap as lr

jax.config.update("jax_enable_x64", True)


def _gate(a, b):
    """The docstring's formula, written out independently of the module."""
    r = 2 * a * b / (a * a + b * b + lr.GATE_FLOOR**2)
    return jnp.where(r > 0, 0.5 * (a + b) * (10 * r**3 - 15 * r**4 + 6 * r**5), 0.0)


_GATED = jax.jit(lr.gated_slopes)


@jax.jit
def _ratio_on_grid(t):
    """max over b / a = t in (0, 1] of ave(1, t) / t (t the smaller difference)."""
    return lr.gated_slopes(jnp.stack([jnp.zeros_like(t), jnp.ones_like(t), 1.0 + t], axis=0),
                           jnp.ones(3))[1] / t


def test_slope_is_zero_beside_a_flat_neighbour_and_at_an_extremum():
    """Fails if the gate passes part of a step next to a flat cell or a slope at an extremum, as van Albada's eq (37)
    with eps > 0 does (0.41 of a 3.5e-3 relative step at eps^2 = 2.7e-5): a split child then exceeds its flat neighbour
    and makes a new extremum (the stellax He-1 hydrogen inversions of 2026-10-23)."""
    dm = jnp.ones(5)
    stair = jnp.array([0.610, 0.610, 0.6123, 0.6123, 0.6123])    # a step with flat cells on both sides
    peak = jnp.array([0.10, 0.20, 0.30, 0.25, 0.20])              # a maximum in cell 2
    s = lr.gated_slopes(stair, dm, relative=True)
    np.testing.assert_array_equal(np.asarray(s), 0.0)            # every interior cell has a flat neighbour
    s = lr.gated_slopes(peak, dm, relative=True)
    assert float(s[2]) == 0.0 and float(s[1]) > 0.0 and float(s[3]) < 0.0


def test_slope_bound_is_the_derived_one_and_children_stay_inside_their_neighbours():
    """Fails if the gate's slope exceeds the docstring's 1.446 times the smaller difference, or if a halved or
    quartered child of a cell leaves its neighbours' means on a mesh whose adjacent masses differ by up to the factor
    2.5 of MESA's mesh plan, on monotone pieces with flat runs and steps from round-off size up to a factor 10 per cell.
    The children are computed from the slope as ``apply_plan`` cuts them (linear in mass). The guarantee is the
    absolute differences' (``relative`` False): a gate on relative differences fails here (mutation 2026-10-23,
    3e-3 of the neighbours' spread past a neighbour)."""
    t = jnp.linspace(1e-4, 1.0, 200001)
    r = np.asarray(_ratio_on_grid(t))
    assert 1.44 < r.max() < 1.447, r.max()
    assert abs(float(t[np.argmax(r)]) - 0.426) < 0.005
    rng = np.random.default_rng(3)
    n = 200000
    dm = np.exp(rng.uniform(np.log(1 / 2.5), 0.0, n))            # masses in [0.4, 1]: adjacent ratio up to 2.5
    step = np.where(rng.random(n) < 0.7, rng.uniform(0.0, np.log(10.0), n), 0.0)   # flat runs and steps to x10
    q = np.exp(np.cumsum(step) % 600.0 - 300.0)                  # monotone pieces; the wrap is skipped below
    s = np.asarray(_GATED(jnp.asarray(q), jnp.asarray(dm)))
    lo, hi = np.minimum(q[:-2], q[2:]), np.maximum(q[:-2], q[2:])
    mono = (q[2:] >= q[1:-1]) & (q[1:-1] >= q[:-2])
    for f0, f1 in ((0.0, 0.5), (0.5, 1.0), (0.0, 0.25), (0.75, 1.0)):
        c = (q + s * dm * (0.5 * (f0 + f1) - 0.5))[1:-1]
        assert np.all(((c >= lo * (1 - 1e-15)) & (c <= hi * (1 + 1e-15)))[mono])


def test_gate_matches_its_formula_and_is_central_on_smooth_data():
    """Fails if the code departs from the documented formula, or if on a smooth profile the slope departs from the
    central one by more than the derived 1.25 delta^6 (delta the relative difference of the two one-sided changes)."""
    rng = np.random.default_rng(4)
    a, b = jnp.asarray(rng.normal(size=200)), jnp.asarray(rng.normal(size=200))
    q = jnp.concatenate([jnp.zeros(1), jnp.cumsum(jnp.stack([a, b], axis=1).ravel())])
    # three-cell windows with unit masses: a, b are the plain differences divided by the rms (non-relative mode)
    for k in range(1, 20):
        w = q[k - 1:k + 2]
        rms = jnp.sqrt(jnp.mean(w * w))
        aa, bb = (w[1] - w[0]) / rms, (w[2] - w[1]) / rms
        np.testing.assert_allclose(float(lr.gated_slopes(w, jnp.ones(3))[1]), float(rms * _gate(aa, bb)),
                                   rtol=1e-13, atol=1e-300)
    for delta in (0.3, 0.1, 0.03):
        m = 1e-3
        a1, b1 = m * (1 + delta / 2), m * (1 - delta / 2)
        rel = 1.0 - float(_gate(a1, b1)) / m
        assert 0.0 <= rel <= 1.25 * delta**6 * 1.1


def test_slope_is_c2_where_a_difference_changes_sign():
    """Fails if the slope has a kink where a one-sided difference crosses zero (as eq (37) with eps -> 0, whose
    d ave / d b jumps from 0 to 1 at b = 0): its second derivative is continuous there and its first is 0."""
    def ave(b):
        return lr.gated_slopes(jnp.stack([0.0, 1.0, 1.0 + b]), jnp.ones(3))[1]
    d1, d2 = jax.jit(jax.grad(ave)), jax.jit(jax.grad(jax.grad(ave)))
    for b in (-1e-6, 0.0, 1e-6):
        assert abs(float(d1(jnp.float64(b)))) < 1e-9
        assert abs(float(d2(jnp.float64(b)))) < 1e-3


def test_sum_to_zero_keeps_fractions_summing_to_one_and_an_exchange_leaves_the_rest():
    """Fails if the projection is skipped (the slopes of fractions summing to one must sum to zero per cell), or if an
    exchange between two components (dx_1 = -dx_2, as hydrogen burning to helium) moves a uniform third one: on the
    absolute differences the two gates see the same ratio r, so their slopes are opposite and the projection moves the
    third by round-off (mutation 2026-10-23, ``relative`` True: 3.5e-7 of a fraction)."""
    rng = np.random.default_rng(5)
    x = rng.uniform(0.01, 1.0, (30, 4))
    x /= x.sum(axis=1, keepdims=True)
    s = lr.gated_slopes(jnp.asarray(x), jnp.ones(30), sum_to_zero=True)
    np.testing.assert_allclose(np.asarray(s.sum(axis=1)), 0.0, atol=1e-15)
    X = 0.2 + np.cumsum(rng.uniform(1e-4, 3.5e-3, 300))
    xa = np.stack([X, 0.98 - X, np.full(X.size, 0.02)], axis=1)
    dm = np.exp(rng.uniform(-np.log(2.5), 0.0, X.size))
    s = np.asarray(lr.gated_slopes(jnp.asarray(xa), jnp.asarray(dm), sum_to_zero=True))
    assert np.abs(s[:, 2] * dm).max() <= 1e-16 and np.abs(s[:, 0] * dm).max() > 1e-3


def test_slope_derivative_does_not_depend_on_round_off():
    """Fails if the gate switches on differences at round-off size: three cells equal to 3e-16 and 5e-16 of their
    value (as MESA model 192's uniform 2H), where the slope's derivative in the outer value must be what a finite
    difference far above round-off sees, about 0 (the cell reads as flat). At the floor of 1e-15 (until 2026-10-23,
    ``GATE_TINY2`` 1e-30) the derivative was the ratio of the two round-off differences, of order 1."""
    q0 = jnp.array([1.0, 1.0 + 3e-16, 1.0 + 8e-16])

    def s(dq2):
        return lr.gated_slopes(q0.at[2].add(dq2), jnp.ones(3))[1]
    ad = float(jax.jit(jax.grad(s))(jnp.float64(0.0)))
    h = 1e-9
    fd = float((s(h) - s(-h)) / (2 * h))
    assert abs(ad) < 1e-6 and abs(fd) < 1e-6, (ad, fd)
