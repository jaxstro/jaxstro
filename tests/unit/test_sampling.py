# tests/unit/test_sampling.py
"""
Tests for jaxstro.numerics.sampling.

Covers:
- exactness of the inverse-CDF draw for the piecewise-linear density defined by
  the table, on uniform AND non-uniform grids (closed-form oracles);
- second-order convergence of the quantile to a smooth density's true quantile;
- the validity contract (NaN / valid=False, finite masked-lane gradients);
- FD-vs-AD grad-checks w.r.t. weight and unif.
"""

import jax
import jax.numpy as jnp

from jaxstro.numerics import sampling
from jaxstro.numerics.sampling import inverse_cdf_draw, inverse_cdf_draw_checked

GRID = jnp.linspace(0.0, 1.0, 65)
# Deliberately non-uniform: clustered toward 0.
NU_GRID = jnp.linspace(0.0, 1.0, 65) ** 2
WEIGHTS = {
    "uniform": jnp.ones_like(GRID),
    "linear_ramp": GRID,
    "gaussian_bump": jnp.exp(-0.5 * ((GRID - 0.5) / 0.1) ** 2),
    "nonuniform_spiky": jnp.array(
        [3.0 if i % 7 == 0 else 0.2 for i in range(GRID.shape[0])]
    ),
}
UNIFS = jnp.array([0.0, 0.1, 0.37, 0.5, 0.83, 1.0])


class TestExactness:
    """The draw inverts the tabulated (piecewise-linear) density exactly."""

    def test_uniform_density_on_nonuniform_grid(self):
        d = jax.vmap(lambda u: inverse_cdf_draw(jnp.ones_like(NU_GRID), NU_GRID, u))(
            UNIFS
        )
        assert jnp.allclose(d, UNIFS, rtol=0.0, atol=1e-15)

    def test_linear_density_is_exact_sqrt(self):
        """p(x) = x on [0, 1]: F = x^2, quantile sqrt(u), for any grid."""
        for grid in (GRID, NU_GRID):
            d = jax.vmap(lambda u: inverse_cdf_draw(grid, grid, u))(UNIFS)
            assert jnp.allclose(d, jnp.sqrt(UNIFS), rtol=0.0, atol=2e-15)

    def test_smooth_density_converges_second_order(self):
        """p = exp(-3x) on [0, 1]: quantile error falls by ~4 per grid halving."""
        u = jnp.linspace(0.02, 0.98, 25)
        exact = -jnp.log1p(-u * (1 - jnp.exp(-3.0))) / 3.0
        errs = []
        for n in (33, 65, 129):
            g = jnp.linspace(0.0, 1.0, n) ** 1.5
            d = jax.vmap(lambda ui: inverse_cdf_draw(jnp.exp(-3.0 * g), g, ui))(u)
            errs.append(float(jnp.max(jnp.abs(d - exact))))
        assert 3.5 < errs[0] / errs[1] < 4.5 and 3.5 < errs[1] / errs[2] < 4.5, errs

    def test_monotonic_and_bounded(self):
        for w in WEIGHTS.values():
            us = jnp.linspace(0.0, 1.0, 50)
            d = jax.vmap(lambda u: inverse_cdf_draw(w, GRID, u))(us)
            assert jnp.all(jnp.diff(d) >= 0.0)
            assert jnp.all((d >= GRID[0]) & (d <= GRID[-1]))


class TestValidity:
    def test_zero_total_is_nan_and_flagged(self):
        z = jnp.zeros_like(GRID)
        assert jnp.isnan(inverse_cdf_draw(z, GRID, jnp.asarray(0.3)))
        draw = inverse_cdf_draw_checked(z, GRID, jnp.asarray(0.3))
        assert not bool(draw.valid) and jnp.isfinite(draw.value)

    def test_negative_weight_and_out_of_range_unif_are_invalid(self):
        w = jnp.ones_like(GRID).at[10].set(-0.1)
        assert not bool(inverse_cdf_draw_checked(w, GRID, jnp.asarray(0.5)).valid)
        for u in (-0.01, 1.01):
            assert jnp.isnan(
                inverse_cdf_draw(jnp.ones_like(GRID), GRID, jnp.asarray(u))
            )

    def test_masked_invalid_lane_keeps_finite_gradients(self):
        def masked(w):
            draw = inverse_cdf_draw_checked(w, GRID, jnp.asarray(0.4))
            return jnp.where(draw.valid, draw.value, 0.0)

        g = jax.grad(masked)(jnp.zeros_like(GRID))
        assert jnp.all(jnp.isfinite(g))


class TestGradients:
    """FD-vs-AD grad-checks at normal (nonzero-weight) inputs."""

    def test_grad_wrt_unif(self):
        w = WEIGHTS["gaussian_bump"]
        u0 = jnp.asarray(0.42)
        ad = jax.grad(lambda u: inverse_cdf_draw(w, GRID, u))(u0)
        eps = 1e-6
        fd = (
            inverse_cdf_draw(w, GRID, u0 + eps) - inverse_cdf_draw(w, GRID, u0 - eps)
        ) / (2 * eps)
        assert jnp.isfinite(ad)
        assert jnp.abs(ad - fd) <= 1e-6 * (jnp.abs(fd) + 1.0)

    def test_grad_wrt_weight(self):
        w0 = WEIGHTS["gaussian_bump"]
        u0 = jnp.asarray(0.42)

        def f(w):
            return inverse_cdf_draw(w, GRID, u0)

        ad = jax.grad(f)(w0)
        assert jnp.all(jnp.isfinite(ad)), "weight gradient not finite"

        # Finite-difference a few representative components.
        eps = 1e-6
        for i in [10, 25, 32, 40, 55]:
            pert = jnp.zeros_like(w0).at[i].set(eps)
            fd = (f(w0 + pert) - f(w0 - pert)) / (2 * eps)
            rel = jnp.abs(ad[i] - fd) / (jnp.abs(fd) + 1.0)
            assert rel <= 1e-5, f"component {i}: AD={ad[i]} FD={fd} rel={rel}"

    def test_validity_guard_does_not_poison_normal_gradients(self):
        """At positive total weight the validity guard is inactive."""
        w0 = WEIGHTS["linear_ramp"] + 0.5  # strictly positive, large total
        u0 = jnp.asarray(0.6)
        ad = jax.grad(lambda w: inverse_cdf_draw(w, GRID, u0))(w0)
        assert jnp.all(jnp.isfinite(ad))
        assert jnp.any(jnp.abs(ad) > 0)

    def test_cgs_scale_weight_preserves_cdf_and_grad(self):
        """Small positive (e.g. CGS ~1e-35) weights give the same draw and scaled gradient."""
        w_unit = jnp.ones_like(GRID)
        w_cgs = 1e-35 * jnp.ones_like(GRID)
        u0 = jnp.asarray(0.25)
        draw_unit = inverse_cdf_draw(w_unit, GRID, u0)
        draw_cgs = inverse_cdf_draw(w_cgs, GRID, u0)
        assert jnp.allclose(draw_cgs, draw_unit, rtol=1e-12, atol=1e-12)

        w_ramp = 1e-35 * (GRID + 0.5)
        grad_unit = jax.grad(lambda w: inverse_cdf_draw(w, GRID, u0))(GRID + 0.5)
        grad_cgs = jax.grad(lambda w: inverse_cdf_draw(w, GRID, u0))(w_ramp)
        assert jnp.all(jnp.isfinite(grad_cgs))
        assert jnp.allclose(grad_cgs * 1e-35, grad_unit, rtol=1e-12, atol=1e-12)


class TestStratifiedUniform:
    """Tests for deterministic-shape stratified uniform samples."""

    def test_one_sample_per_stratum(self):
        key = jax.random.key(0)
        samples = sampling.stratified_uniform(key, 8)
        assert samples.shape == (8,)
        assert jnp.all(samples >= 0.0)
        assert jnp.all(samples < 1.0)
        strata = jnp.floor(samples * 8).astype(int)
        assert jnp.array_equal(jnp.sort(strata), jnp.arange(8))

    def test_custom_bounds(self):
        key = jax.random.key(1)
        samples = sampling.stratified_uniform(key, 4, minval=-2.0, maxval=2.0)
        assert samples.shape == (4,)
        assert jnp.all(samples >= -2.0)
        assert jnp.all(samples < 2.0)

    def test_jit_compatible_with_static_count(self):
        @jax.jit
        def draw(key):
            return sampling.stratified_uniform(key, 5)

        samples = draw(jax.random.key(2))
        assert samples.shape == (5,)

    def test_rejects_invalid_count(self):
        key = jax.random.key(3)
        try:
            sampling.stratified_uniform(key, 0)
        except ValueError as exc:
            assert "n" in str(exc)
        else:
            raise AssertionError("expected ValueError")


def test_vmapped_inverse_cdf_draw_keeps_one_table():
    """Regression (2026-12-09 OOM): under vmap over draws the table must stay
    unbatched. The old validity mask made the weights and CDF per-draw arrays:
    16.6 GB of temporaries for 1e6 draws on a 1000-point grid."""
    import jax
    import jax.numpy as jnp

    from jaxstro.numerics.sampling import inverse_cdf_draw

    n_draw, n_grid = 100_000, 1000
    g = jnp.linspace(0.0, 1.0, n_grid)
    w = g**2
    u = jnp.linspace(0.0, 1.0, n_draw)
    fn = jax.jit(jax.vmap(lambda uu: inverse_cdf_draw(w, g, uu)))
    temp = fn.lower(u).compile().memory_analysis().temp_size_in_bytes
    assert temp < 64 * n_draw * 8  # O(draws), not O(draws * grid)
