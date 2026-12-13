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
    return (
        lr.gated_slopes(
            jnp.stack([jnp.zeros_like(t), jnp.ones_like(t), 1.0 + t], axis=0),
            jnp.ones(3),
        )[1]
        / t
    )


def test_slope_is_zero_beside_a_flat_neighbour_and_at_an_extremum():
    """Fails if the gate passes part of a step next to a flat cell or a slope at an extremum, as van Albada's eq (37)
    with eps > 0 does (0.41 of a 3.5e-3 relative step at eps^2 = 2.7e-5): a split child then exceeds its flat neighbour
    and makes a new extremum (the stellax He-1 hydrogen inversions of 2026-10-23)."""
    dm = jnp.ones(5)
    stair = jnp.array(
        [0.610, 0.610, 0.6123, 0.6123, 0.6123]
    )  # a step with flat cells on both sides
    peak = jnp.array([0.10, 0.20, 0.30, 0.25, 0.20])  # a maximum in cell 2
    s = lr.gated_slopes(stair, dm, relative=True)
    np.testing.assert_array_equal(
        np.asarray(s), 0.0
    )  # every interior cell has a flat neighbour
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
    dm = np.exp(
        rng.uniform(np.log(1 / 2.5), 0.0, n)
    )  # masses in [0.4, 1]: adjacent ratio up to 2.5
    step = np.where(
        rng.random(n) < 0.7, rng.uniform(0.0, np.log(10.0), n), 0.0
    )  # flat runs and steps to x10
    q = np.exp(
        np.cumsum(step) % 600.0 - 300.0
    )  # monotone pieces; the wrap is skipped below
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
        w = q[k - 1 : k + 2]
        rms = jnp.sqrt(jnp.mean(w * w))
        aa, bb = (w[1] - w[0]) / rms, (w[2] - w[1]) / rms
        np.testing.assert_allclose(
            float(lr.gated_slopes(w, jnp.ones(3))[1]),
            float(rms * _gate(aa, bb)),
            rtol=1e-13,
            atol=1e-300,
        )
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


_PROJECT = jax.jit(lr.zero_sum_slopes)


def test_zero_sum_projection_keeps_zero_slopes_signs_and_its_growth_bound():
    """Fails if the projection to sum to zero moves a component with zero slope (the fraction-weighted
    s_j - x_j sum_l s_l used until 2026-10-23 gave a uniform metal a slope), flips a sign, leaves a residual sum, grows a
    slope past the derived (1 + sqrt 2) / 2 = 1.2071 (the maximum of (1 + |sigma|) / (1 + sigma^2), reached at
    sigma = 1 - sqrt 2 by s = (sqrt 2 - 1, -1)), or is not smooth where the sum changes sign (sigma = 0, an exact
    exchange): a projection that scales the larger of the positive and negative sums down to the smaller has a kink
    there, and the 1e-12 smoothing of sigma tried on 2026-10-23 a second derivative of order 1e12."""
    rng = np.random.default_rng(6)
    n, k = 20000, 6
    neg = rng.random((n, k)) < rng.random(
        (n, 1)
    )  # rows from all positive to all negative
    s = (
        np.where(neg, -1.0, 1.0)
        * np.abs(rng.normal(size=(n, k)))
        * 10.0 ** rng.uniform(-8, 0, (n, k))
    )
    s[rng.random((n, k)) < 0.3] = 0.0
    p = np.asarray(_PROJECT(jnp.asarray(s)))
    assert np.all(np.abs(p.sum(axis=1)) <= 1e-15 * np.abs(s).sum(axis=1))
    assert np.all(p[s == 0.0] == 0.0) and np.all(p * s >= 0.0)
    assert np.all(np.abs(p) <= 0.5 * (1.0 + np.sqrt(2.0)) * np.abs(s) * (1.0 + 1e-15))
    worst = np.asarray(_PROJECT(jnp.array([np.sqrt(2.0) - 1.0, -1.0])))
    np.testing.assert_allclose(
        worst[0] / (np.sqrt(2.0) - 1.0), 0.5 * (1.0 + np.sqrt(2.0)), rtol=1e-14
    )
    np.testing.assert_array_equal(np.asarray(_PROJECT(jnp.zeros((1, 3)))), 0.0)
    g = jax.grad(lambda v: jnp.sum(lr.zero_sum_slopes(v) ** 2))(jnp.zeros(3))
    assert np.all(np.isfinite(np.asarray(g)))

    def first(t):
        return lr.zero_sum_slopes(jnp.stack([1.0 + t, -1.0, 0.5, -0.5]))[0]

    d2 = jax.jit(jax.grad(jax.grad(first)))
    curv = [float(d2(jnp.float64(t))) for t in (-1e-6, 0.0, 1e-6)]
    assert max(abs(c) for c in curv) < 10.0 and abs(curv[2] - curv[0]) < 1e-4, curv


def test_sum_to_zero_makes_no_new_extremum_where_cn_processing_meets_hydrogen_burning():
    """Fails if the projection to sum to zero moves a uniform component or carries a child past its neighbours: above a
    receding hydrogen core X(1H) is a stair (flat runs, steps of 1e-4 to 3.5e-3), 12C is turned into 14N by number in
    stairs of their own, 4He closes the sum (so it has extrema where X is flat and C + N steps), and a metal is uniform.
    The gates of h1 and he4 then differ, the gated slopes leave a residual sum, and the fraction-weighted projection
    (until 2026-10-23) moved the metal by its fraction of it (mutation: a quarter-cell child of the metal 2.5e-7 of its
    value off). Independent values: the
    metal's value, and the range of each cell and its two neighbours, inside which a halved or quartered child stays for
    adjacent mass ratios below 3.24 (``gated_slopes`` docstring; MESA's plan holds 2.5)."""
    rng = np.random.default_rng(7)
    n = 600

    def stair(lo, hi, steps):
        runs = rng.integers(1, 6, n)
        level = np.cumsum(rng.uniform(lo, hi, n))
        return np.repeat(level, runs)[:n] - level[0] + steps

    X = stair(1e-4, 3.5e-3, 0.2)
    c12 = stair(0.0, 6e-6, 3e-4)
    n14 = 3.5e-3 - 14.0 / 12.0 * (c12 - c12[0])
    xa = np.stack([X, 1.0 - X - c12 - n14 - 0.01, c12, n14, np.full(n, 0.01)], axis=1)
    dm = np.exp(rng.uniform(-np.log(2.5), 0.0, n))
    s = np.asarray(lr.gated_slopes(jnp.asarray(xa), jnp.asarray(dm), sum_to_zero=True))
    lo = np.minimum(np.minimum(xa[:-2], xa[1:-1]), xa[2:])
    hi = np.maximum(np.maximum(xa[:-2], xa[1:-1]), xa[2:])
    for mid in (0.25, 0.75, 0.125, 0.875):
        c = (xa + s * dm[:, None] * (mid - 0.5))[1:-1]
        assert np.all((c >= lo * (1 - 4e-16)) & (c <= hi * (1 + 4e-16)))
        np.testing.assert_allclose(c.sum(axis=1), 1.0, rtol=0, atol=4e-16)
    assert np.all(s[:, 4] == 0.0) and np.abs(s[:, 0] * dm).max() > 1e-3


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
