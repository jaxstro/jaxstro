# tests/test_special.py
"""Tests for jaxstro.numerics.special."""

import math

import jax
import jax.numpy as jnp
import pytest

from jaxstro import constants
from jaxstro.numerics import special


class TestPlanckKernels:
    """Tests for stable Planck-function kernels in CGS units."""

    def test_planck_lambda_matches_direct_formula(self):
        wavelength_cm = jnp.array([1e-4, 2e-4, 5e-4])
        temperature = 5772.0
        expected = (
            2.0
            * constants.H_CGS
            * constants.C_CGS**2
            / wavelength_cm**5
            / jnp.expm1(
                constants.H_CGS
                * constants.C_CGS
                / (wavelength_cm * constants.K_B * temperature)
            )
        )
        result = special.planck_lambda_cgs(wavelength_cm, temperature)
        assert jnp.allclose(result, expected, rtol=1e-12, atol=0.0)

    def test_planck_nu_matches_direct_formula(self):
        frequency_hz = jnp.array([1e10, 1e12, 1e14])
        temperature = 3500.0
        expected = (
            2.0
            * constants.H_CGS
            * frequency_hz**3
            / constants.C_CGS**2
            / jnp.expm1(constants.H_CGS * frequency_hz / (constants.K_B * temperature))
        )
        result = special.planck_nu_cgs(frequency_hz, temperature)
        assert jnp.allclose(result, expected, rtol=1e-12, atol=0.0)

    def test_log_planck_lambda_stays_finite_in_wien_tail(self):
        wavelength_cm = jnp.array(1e-7)
        temperature = jnp.array(3000.0)
        log_value = special.log_planck_lambda_cgs(wavelength_cm, temperature)
        assert jnp.isfinite(log_value)
        assert log_value < 0.0

    def test_rayleigh_jeans_limit_for_planck_nu(self):
        frequency_hz = jnp.array(1e6)
        temperature = jnp.array(5000.0)
        result = special.planck_nu_cgs(frequency_hz, temperature)
        rayleigh_jeans = (
            2.0 * constants.K_B * temperature * frequency_hz**2 / (constants.C_CGS**2)
        )
        assert jnp.allclose(result, rayleigh_jeans, rtol=1e-6)

    def test_rejects_nonpositive_inputs_eagerly(self):
        with pytest.raises(ValueError, match="wavelength_cm"):
            special.planck_lambda_cgs(jnp.array([0.0]), 5000.0)
        with pytest.raises(ValueError, match="temperature"):
            special.planck_nu_cgs(jnp.array([1.0]), 0.0)


class TestLogWeights:
    """Tests for normalized log-weight helpers."""

    def test_log_normalize_exponentiates_to_one(self):
        log_weights = jnp.array([-1000.0, -1001.0, -999.0])
        normalized = special.log_normalize(log_weights)
        assert jnp.allclose(jnp.sum(jnp.exp(normalized)), 1.0)

    def test_normalize_log_weights_is_shift_invariant(self):
        log_weights = jnp.array([0.0, 1.0, 2.0])
        shifted = log_weights + 500.0
        assert jnp.allclose(
            special.normalize_log_weights(log_weights),
            special.normalize_log_weights(shifted),
        )

    def test_axis_argument_normalizes_rows(self):
        log_weights = jnp.array([[0.0, 1.0], [2.0, 3.0]])
        probs = special.normalize_log_weights(log_weights, axis=1)
        assert jnp.allclose(jnp.sum(probs, axis=1), jnp.ones(2))

    def test_jit_and_grad_compatible(self):
        @jax.jit
        def entropy(log_weights):
            probs = special.normalize_log_weights(log_weights)
            return -jnp.sum(probs * special.log_normalize(log_weights))

        log_weights = jnp.array([-2.0, 0.0, 1.0])
        assert jnp.isfinite(entropy(log_weights))
        assert jnp.all(jnp.isfinite(jax.grad(entropy)(log_weights)))


class TestOrthogonalPolynomialBases:
    """Tests for orthogonal polynomial basis recurrence helpers."""

    def test_legendre_basis_matches_low_order_polynomials(self):
        x = jnp.array([-0.5, 0.0, 0.5])
        basis = special.legendre_basis(x, degree=3)
        expected = jnp.stack(
            [
                jnp.ones_like(x),
                x,
                0.5 * (3.0 * x**2 - 1.0),
                0.5 * (5.0 * x**3 - 3.0 * x),
            ],
            axis=-1,
        )
        assert jnp.allclose(basis, expected)

    def test_chebyshev_t_basis_matches_low_order_polynomials(self):
        x = jnp.array([-0.5, 0.0, 0.5])
        basis = special.chebyshev_t_basis(x, degree=3)
        expected = jnp.stack(
            [
                jnp.ones_like(x),
                x,
                2.0 * x**2 - 1.0,
                4.0 * x**3 - 3.0 * x,
            ],
            axis=-1,
        )
        assert jnp.allclose(basis, expected)

    def test_laguerre_basis_matches_low_order_polynomials(self):
        x = jnp.array([0.0, 1.0, 2.0])
        basis = special.laguerre_basis(x, degree=2)
        expected = jnp.stack(
            [
                jnp.ones_like(x),
                1.0 - x,
                1.0 - 2.0 * x + 0.5 * x**2,
            ],
            axis=-1,
        )
        assert jnp.allclose(basis, expected)

    def test_degree_zero_and_jax_transforms(self):
        x = jnp.array([0.2, 0.4])
        assert jnp.allclose(special.legendre_basis(x, degree=0), jnp.ones((2, 1)))

        @jax.jit
        def evaluate(values):
            return special.chebyshev_t_basis(values, degree=4)

        assert evaluate(x).shape == (2, 5)
        grad = jax.grad(lambda z: jnp.sum(special.laguerre_basis(z, degree=3)))(
            jnp.array(0.5)
        )
        assert jnp.isfinite(grad)

    def test_rejects_negative_degree(self):
        with pytest.raises(ValueError, match="degree"):
            special.legendre_basis(jnp.array([0.0]), degree=-1)


class TestRiccatiBessel:
    """Tests for Riccati-Bessel ``S_l = x j_l(x)`` and ``C_l = -x y_l(x)``.

    Everything is gated on the Wronskian identity ``S_l C_{l-1} - S_{l-1} C_l =
    -1``, exact for every order and argument, because the failure mode is an
    unstable recurrence returning finite, smooth, plausible wrong values.
    """

    @pytest.mark.parametrize("x", [0.5, 2.0, 10.0, 50.0, 120.0, 400.0])
    def test_wronskian_identity_holds(self, x):
        """Spans both regimes: ``l > x`` (direction matters) and ``l < x`` (seed does)."""
        degree = 30
        s, c = special.riccati_bessel_basis(
            jnp.asarray(x),
            degree=degree,
            seed_order=special.riccati_seed_order(degree, x),
        )
        assert float(jnp.max(special.riccati_wronskian_residual(s, c))) < 1e-14

    def test_seed_order_that_does_not_clear_the_argument_fails(self):
        """The default seed clears the degree only, and that is not sufficient.

        Miller's sweep self-corrects only where ``l > x``. Below ``x`` both
        solutions oscillate and the seed error persists. Residual with the
        default seed: ``6.7e-16`` at ``x = 50``, ``0.57`` at ``x = 400``.
        """
        degree, x = 30, 400.0
        s, c = special.riccati_bessel_basis(jnp.asarray(x), degree=degree)
        assert float(jnp.max(special.riccati_wronskian_residual(s, c))) > 1e-3

        s, c = special.riccati_bessel_basis(
            jnp.asarray(x),
            degree=degree,
            seed_order=special.riccati_seed_order(degree, x),
        )
        assert float(jnp.max(special.riccati_wronskian_residual(s, c))) < 1e-14

    @pytest.mark.parametrize("x", [0.7, 3.0, 12.0])
    def test_lowest_orders_match_closed_forms(self, x):
        """Against textbook expressions, which involve no recurrence."""
        s, c = special.riccati_bessel_basis(
            jnp.asarray(x), degree=4, seed_order=special.riccati_seed_order(4, x)
        )
        expected_s = [
            jnp.sin(x),
            jnp.sin(x) / x - jnp.cos(x),
            (3.0 / x**2 - 1.0) * jnp.sin(x) - 3.0 * jnp.cos(x) / x,
        ]
        expected_c = [
            jnp.cos(x),
            jnp.cos(x) / x + jnp.sin(x),
            (3.0 / x**2 - 1.0) * jnp.cos(x) + 3.0 * jnp.sin(x) / x,
        ]
        for order in range(3):
            assert float(s[order]) == pytest.approx(
                float(expected_s[order]), rel=1e-12, abs=0.0
            )
            assert float(c[order]) == pytest.approx(
                float(expected_c[order]), rel=1e-12, abs=0.0
            )

    def test_small_argument_power_law(self):
        """``S_l ~ x^(l+1)/(2l+1)!!``, which constrains the ORDER LABELLING.

        The Wronskian cannot detect an off-by-one in the order index; this can.
        """
        x = 0.02
        s, _ = special.riccati_bessel_basis(
            jnp.asarray(x), degree=5, seed_order=special.riccati_seed_order(5, x)
        )
        double_factorial = 1.0
        for order in range(4):
            if order > 0:
                double_factorial *= 2 * order + 1
            assert float(s[order]) == pytest.approx(
                x ** (order + 1) / double_factorial, rel=1e-4, abs=0.0
            )

    def test_negative_degree_raises(self):
        with pytest.raises(ValueError, match="degree must be nonnegative"):
            special.riccati_bessel_basis(jnp.asarray(1.0), degree=-1)

    def test_jit_and_vmap_agree_with_eager(self):
        """Both transformations must preserve the values exactly."""
        x = jnp.linspace(0.5, 20.0, 7)
        seed = special.riccati_seed_order(8, 20.0)
        eager = special.riccati_bessel_basis(x, degree=8, seed_order=seed)
        jitted = jax.jit(
            lambda v: special.riccati_bessel_basis(v, degree=8, seed_order=seed)
        )(x)
        for lhs, rhs in zip(eager, jitted):
            assert jnp.allclose(lhs, rhs, rtol=1e-13, atol=0.0)

    @pytest.mark.parametrize("x", [0.5, 3.0, 50.0, 120.0])
    def test_single_order_matches_the_basis_to_within_two_ulp(self, x):
        """Two implementations of one quantity must not drift.

        ``riccati_bessel_at_order`` exists only to avoid materializing lower
        orders a caller never reads -- roughly 250 MB at ``order = 30`` and
        ``n = 1e6``.

        **This asserted bitwise equality until 2026-08-03, and the relaxation is
        deliberate rather than a concession.** The two paths compute the same
        formula from provably identical inputs: with a matched seed their raw
        downward sweeps agree to **0 ULP**, measured at every ``(x, order)`` here.
        What differs is only that the basis normalises an ARRAY and
        ``at_order`` a SCALAR, so XLA selects different instruction sequences
        (FMA contraction in one and not the other) and the last bit can move.

        Bitwise equality therefore pins XLA's instruction selection, not the
        algorithm -- and a contract that can break on a compiler upgrade, while
        the mathematics is untouched, is pinning the wrong thing. ``C`` is still
        exact, because both paths compute it by the same scalar recurrence.

        The invariant that actually matters -- the two never *drift* -- is what
        two ULP still enforces. A genuine divergence (a changed seed, a changed
        recurrence, a normalisation applied in one path only) moves the result by
        orders of magnitude, not by one bit.
        """
        degree = 14
        seed = special.riccati_seed_order(degree, x)
        s, c = special.riccati_bessel_basis(
            jnp.asarray(x), degree=degree, seed_order=seed
        )
        for order in range(degree + 1):
            s1, c1 = special.riccati_bessel_at_order(
                jnp.asarray(x), order=order, seed_order=seed
            )
            got, want = float(s1), float(s[order])
            ulp = abs(got - want) / math.ulp(abs(want)) if want != 0.0 else 0.0
            assert ulp <= 2.0, (
                f"S_{order}(x={x}) differs by {ulp:.1f} ULP between "
                f"riccati_bessel_at_order and riccati_bessel_basis "
                f"({got!r} vs {want!r}). One or two ULP is instruction selection; "
                "more than that means the two implementations have genuinely "
                "drifted -- check the seed, the recurrence and the normalisation."
            )
            # C is computed by the identical scalar recurrence in both paths, so
            # it has no array/scalar asymmetry and must still be exact.
            assert float(c1) == float(c[order])

    def test_negative_order_raises(self):
        with pytest.raises(ValueError, match="order must be nonnegative"):
            special.riccati_bessel_at_order(jnp.asarray(1.0), order=-1)

    # ---- derivatives -----------------------------------------------------
    #
    # None of these existed until 2026-08-03, and their absence is exactly why
    # the function shipped returning finite VALUES with NaN DERIVATIVES over most
    # of its useful domain. Miller's sweep was seeded at 1e-280; the primal needs
    # only the ratio sin_x / s_asc[0] and so never noticed, but differentiating
    # that ratio carries 1 / s_asc[0]**2, and (1e-280)**2 = 1e-560 underflows
    # float64 to exactly zero. A forward-only test suite cannot see this.

    @pytest.mark.parametrize("x", [0.5, 2.0, 8.6, 15.0, 27.1, 38.3, 50.0])
    def test_the_derivative_is_finite_across_the_domain(self, x):
        """``jax.grad`` must return numbers, at the seed order we tell people to use.

        Parametrised over ``x`` specifically: the failure was *argument*
        dependent, not order dependent. The sweep ends near its seed wherever it
        has little growth -- the oscillatory region ``l < x`` -- so the NaN
        appeared at large ``x`` and hid at small ``x``. A single-point derivative
        test would have passed and proved nothing.
        """
        seed = special.riccati_seed_order(3, 60.0)

        def f(v):
            return special.riccati_bessel_basis(v, degree=3, seed_order=seed)[0]

        d = jax.jacfwd(f)(jnp.asarray(x))
        assert bool(jnp.all(jnp.isfinite(d))), (
            f"dS/dx is non-finite at x={x}. If the Miller seed or the final "
            "normalisation changed, check whether s_asc[0]**2 underflows -- the "
            "value stays finite and only the tangent dies, so nothing else "
            "catches it."
        )

    @pytest.mark.parametrize("x", [2.0, 8.6, 27.1])
    def test_the_derivative_matches_central_differences(self, x):
        """Finite is not enough -- it must be the RIGHT number.

        Guards against a repair that silences the NaN by zeroing or clamping the
        tangent, which would pass the finiteness test above while being wrong.
        """
        seed = special.riccati_seed_order(3, 60.0)

        def f(v):
            return special.riccati_bessel_basis(v, degree=3, seed_order=seed)[0]

        auto = jax.jacfwd(f)(jnp.asarray(x))
        h = 1.0e-6
        fd = (f(jnp.asarray(x + h)) - f(jnp.asarray(x - h))) / (2.0 * h)
        # 1e-7 is loose against the ~1e-9 agreement measured on 2026-08-03; it is
        # set by the central-difference truncation error, not by the autodiff.
        rel = jnp.abs(auto - fd) / jnp.maximum(jnp.abs(fd), 1e-12)
        assert float(jnp.max(rel)) < 1e-7, (
            f"dS/dx disagrees with central differences at x={x}: "
            f"max relative error {float(jnp.max(rel)):.3e}"
        )

    def test_the_single_order_path_is_differentiable_too(self):
        """``riccati_bessel_at_order`` carried the identical defect."""
        seed = special.riccati_seed_order(3, 60.0)
        for order in (0, 1, 3):
            d = jax.jacfwd(
                lambda v, o=order: special.riccati_bessel_at_order(
                    v, order=o, seed_order=seed
                )[0]
            )(jnp.asarray(27.1))
            assert bool(jnp.all(jnp.isfinite(d))), f"dS_{order}/dx is non-finite"

    def test_the_second_derivative_is_finite(self):
        """Consumers differentiate this more than once.

        micrax's thermal jet takes the Beth-Uhlenbeck scattering integral to
        third order in temperature, and ``delta_l(E)`` sits inside it -- so a
        first-order-only repair would move the failure one order out rather than
        removing it.
        """
        seed = special.riccati_seed_order(3, 60.0)

        def f(v):
            return special.riccati_bessel_basis(v, degree=3, seed_order=seed)[0]

        d2 = jax.jacfwd(jax.jacfwd(f))(jnp.asarray(27.1))
        assert bool(jnp.all(jnp.isfinite(d2))), "d2S/dx2 is non-finite"

    # ---- a documented limitation, not a passing grade ---------------------

    @pytest.mark.parametrize("sin_x_scale, max_residual", [(1e-3, 1e-12), (1e-6, 1e-9)])
    def test_accuracy_degrades_as_one_over_sin_x_near_multiples_of_pi(
        self, sin_x_scale, max_residual
    ):
        """The basis loses relative accuracy like ``eps / |sin x|`` at ``x = n pi``.

        **This pins a known defect rather than a guarantee.** The normalisation is
        ``s_asc * (sin_x / s_asc[0])``, and at ``x = n pi`` BOTH ``sin_x`` and the
        recurred ``s_asc[0]`` vanish, so the ratio is a 0/0 whose relative error
        grows as ``1 / |sin x|``. Measured 2026-08-03 at degree 30: Wronskian
        residual ``1.3e-13`` at ``|sin x| = 1e-3``, ``1.7e-10`` at ``1e-6``, and
        ``O(1)`` once ``sin x`` reaches machine epsilon.

        It is pre-existing and is NOT what the 2026-08-03 seed/normalisation work
        fixed -- that addressed NaN derivatives. It is recorded because ``x = k
        r_max`` sweeps through multiples of pi on any energy grid, and a reader
        who sees only the derivative fix would reasonably assume the function is
        now sound everywhere.

        In practice it is benign for quadrature: the damaged region has width
        ``~eps`` in ``x`` and the integrand is bounded, so a smooth measure barely
        samples it. It would NOT be benign for a root-find or an interpolation
        anchored near ``n pi``.

        The fix, when someone wants it, is to normalise against whichever of
        ``S_0 = sin x`` and ``S_1 = sin x / x - cos x`` is larger in magnitude:
        at ``x = n pi``, ``S_1 -> -cos x = +-1``, which is maximal exactly where
        ``S_0`` vanishes. **If this test starts failing because the residual got
        SMALLER, that is the fix landing -- tighten the bound, do not delete it.**
        """
        degree = 30
        x = float(math.pi - sin_x_scale)  # sin(pi - d) = sin d ~ d
        s, c = special.riccati_bessel_basis(
            jnp.asarray(x),
            degree=degree,
            seed_order=special.riccati_seed_order(degree, 60.0),
        )
        residual = float(jnp.max(jnp.abs(special.riccati_wronskian_residual(s, c))))
        assert residual < max_residual, (
            f"residual {residual:.3e} at |sin x| ~ {sin_x_scale:.0e} exceeds the "
            f"recorded {max_residual:.0e}; accuracy near n*pi got WORSE"
        )

    # ---- the mid-sweep rescale must not split the returned array ----------
    #
    # Miller's downward sweep divides by ``_RICCATI_RESCALE`` whenever it would
    # overflow. Until 2026-08-03 that division reached the carry and every LATER
    # output but never the orders already stacked, so a rescale firing inside the
    # retained window ``[0, degree]`` returned an array carrying two scales that
    # differ by the rescale factor exactly. Nothing forward-only notices: every
    # entry is finite, smooth and individually plausible.
    #
    # It needs a seed order well above the degree to appear, which is the
    # production regime (micrax's H-H solve: degree 11, seed_order 2118) and NOT
    # the regime the other tests here use.

    _CORRUPTED_BAND_DEGREE = 11
    _CORRUPTED_BAND_SEED = 2118

    def _basis_over(self, x):
        return jax.vmap(
            lambda v: special.riccati_bessel_basis(
                v,
                degree=self._CORRUPTED_BAND_DEGREE,
                seed_order=self._CORRUPTED_BAND_SEED,
            )
        )(x)

    def test_wronskian_holds_across_the_rescale_band_at_production_seed_order(self):
        """Dense sweep through the band where the mid-sweep rescale fires.

        ``x`` below roughly 5 makes the sweep grow fast enough per order that a
        rescale lands inside ``[0, degree]``. Measured on the pre-fix code over
        these 2000 points: 323 arguments corrupt, worst residual ``1.0e+150`` --
        which is the rescale factor itself, not round-off. The identity ``S_l
        C_{l-1} - S_{l-1} C_l = -1`` is exact for every order and argument, so
        any deviation is a defect and the tolerance is a numerics budget only.
        """
        x = jnp.geomspace(1.0e-3, 5.0, 2000)
        s, c = self._basis_over(x)
        residual = jax.vmap(special.riccati_wronskian_residual)(s, c)
        worst = float(jnp.max(jnp.abs(residual)))
        assert worst < 1e-10, (
            f"Wronskian residual {worst:.3e} over x in [1e-3, 5]. A residual near "
            f"{special._RICCATI_RESCALE:.3e} (or a power-of-two multiple of it) "
            "means a rescale fired inside the retained window and the returned "
            "array mixes two scales -- check that every stacked output is put "
            "back on a common scale after the sweep."
        )

    def test_the_rescale_band_result_is_not_vacuous(self):
        """Guards the sweep above against passing on zeros or constants.

        A repair that returned zeros, or that collapsed the array to one value,
        would satisfy the Wronskian nowhere -- but a repair that quietly returned
        ``-1``-preserving junk, or that a future refactor shortened to an empty
        axis, would. Pin the shape, the finiteness, the known closed form of
        ``S_0`` and ``C_0``, and the fact that the orders actually differ.
        """
        x = jnp.geomspace(1.0e-3, 5.0, 64)
        s, c = self._basis_over(x)
        degree = self._CORRUPTED_BAND_DEGREE
        assert s.shape == (x.shape[0], degree + 1)
        assert c.shape == (x.shape[0], degree + 1)
        assert bool(jnp.all(jnp.isfinite(s))) and bool(jnp.all(jnp.isfinite(c)))
        # Closed forms, which involve no recurrence.
        assert jnp.allclose(s[:, 0], jnp.sin(x), rtol=1e-12, atol=0.0)
        assert jnp.allclose(c[:, 0], jnp.cos(x), rtol=1e-12, atol=0.0)
        # S_l ~ x^(l+1)/(2l+1)!! falls steeply in l where x < 1, so below that the
        # orders must strictly decrease -- they cannot all be one repeated value.
        # (Above x ~ 1 the orders oscillate and monotonicity is not expected.)
        small = s[x < 0.2]
        assert small.shape[0] > 0
        assert bool(jnp.all(jnp.abs(small[:, :-1]) > jnp.abs(small[:, 1:])))
        assert bool(jnp.all(jnp.max(jnp.abs(s), axis=0) > 0.0))

    def test_the_derivative_survives_the_rescale_band(self):
        """The 2026-08-03 derivative repair must not regress in the fixed band.

        The scale bookkeeping and the ``stop_gradient`` normalisation touch the
        same expression, so a fix to one can silently break the other.
        """
        seed = self._CORRUPTED_BAND_SEED

        def f(v):
            return special.riccati_bessel_basis(v, degree=3, seed_order=seed)[0]

        for x in (0.05, 0.5, 2.0, 4.5):
            auto = jax.jacfwd(f)(jnp.asarray(x))
            assert bool(jnp.all(jnp.isfinite(auto))), f"dS/dx non-finite at x={x}"
            h = 1.0e-7 * x
            fd = (f(jnp.asarray(x + h)) - f(jnp.asarray(x - h))) / (2.0 * h)
            rel = jnp.abs(auto - fd) / jnp.maximum(jnp.abs(fd), 1e-300)
            assert float(jnp.max(rel)) < 1e-6, (
                f"dS/dx disagrees with central differences at x={x}: "
                f"max relative error {float(jnp.max(rel)):.3e}"
            )


# ---- the log basis: where the value basis provably cannot go ---------------


def test_the_log_basis_agrees_with_the_value_basis_where_both_are_valid():
    """Equivalence first, on the domain the existing basis actually spans.

    A new representation that is only checked where the old one FAILS has not
    been checked at all -- agreement in the well-conditioned region is what makes
    the extrapolation into the ill-conditioned one credible.
    """
    from jaxstro.numerics.special import (
        riccati_bessel_basis,
        riccati_bessel_log_basis,
        riccati_seed_order,
    )

    x = jnp.asarray([0.5, 2.0, 7.3, 25.0])
    degree = 12
    seed = riccati_seed_order(degree, 25.0)

    S, C = riccati_bessel_basis(x, degree=degree, seed_order=seed)
    sign_s, log_s, sign_c, log_c = riccati_bessel_log_basis(
        x, degree=degree, seed_order=seed
    )

    for name, got, want in (
        ("S", sign_s * jnp.exp(log_s), S),
        ("C", sign_c * jnp.exp(log_c), C),
    ):
        rel = jnp.max(jnp.abs(got - want) / (jnp.abs(want) + 1e-300))
        assert float(rel) < 1e-12, f"{name} log basis disagrees by {float(rel):.2e}"


def test_the_log_basis_is_finite_where_the_value_basis_returns_zero_and_nan():
    """**The defect this function was written for, pinned at its own argument.**

    For ``l >> x`` the two solutions leave float64 in opposite directions:
    ``S_l ~ x^(l+1)/(2l+1)!!`` underflows to zero while ``C_l ~ (2l-1)!!/x^l``
    overflows to inf. Measured here at ``l = 72``, ``x = 2e-3`` -- the
    configuration where micrax's H-H channel integral returned NaN on 2026-08-05
    for ``l = 68..72`` at 32 and 64 quadrature nodes per panel, and finite values
    at 16, because finer panels sample smaller ``k``.

    The log form must be finite and must bracket the true magnitudes, and the
    value form must still fail -- if it stops failing, the underflow moved and
    this test is measuring the wrong thing.
    """
    from jaxstro.numerics.special import (
        riccati_bessel_basis,
        riccati_bessel_log_basis,
        riccati_seed_order,
    )

    x = jnp.asarray([2.0e-3, 1.0e-4])
    degree = 72
    seed = riccati_seed_order(degree, 25.0)

    S, C = riccati_bessel_basis(x, degree=degree, seed_order=seed)
    assert bool(jnp.all(S[degree] == 0.0)), (
        "S no longer underflows here -- the log basis is being pinned at an "
        "argument that no longer exercises the defect. Find the new one."
    )
    assert not bool(jnp.all(jnp.isfinite(C[degree]))), (
        "C no longer overflows here -- same problem, other side."
    )

    _, log_s, _, log_c = riccati_bessel_log_basis(x, degree=degree, seed_order=seed)
    assert bool(jnp.all(jnp.isfinite(log_s))), "log|S| is not finite"
    assert bool(jnp.all(jnp.isfinite(log_c))), "log|C| is not finite"

    # The asymptotic magnitudes, as an independent check that these are the RIGHT
    # finite numbers rather than merely finite ones:
    #     log|S_l| ~ (l+1) log x - log (2l+1)!!
    #     log|C_l| ~ log (2l-1)!! - l log x
    import math

    for i, xv in enumerate((2.0e-3, 1.0e-4)):
        ln_dfact_hi = sum(math.log(2 * m + 1) for m in range(degree + 1))  # (2l+1)!!
        ln_dfact_lo = ln_dfact_hi - math.log(2 * degree + 1)  # (2l-1)!!
        want_s = (degree + 1) * math.log(xv) - ln_dfact_hi
        want_c = ln_dfact_lo - degree * math.log(xv)
        assert abs(float(log_s[degree, i]) - want_s) < 0.05, (
            f"log|S_72({xv})| = {float(log_s[degree, i]):.3f}, asymptotic {want_s:.3f}"
        )
        assert abs(float(log_c[degree, i]) - want_c) < 0.05, (
            f"log|C_72({xv})| = {float(log_c[degree, i]):.3f}, asymptotic {want_c:.3f}"
        )


def test_the_log_basis_is_exact_at_the_zeros_of_its_own_normalisation():
    """``x = n pi`` makes ``S_0 = sin x`` vanish while ``S_l`` do not.

    Checked against the CLOSED FORMS, deliberately, not against
    :func:`riccati_bessel_basis` -- that function is itself wrong here, by 3.36x
    at ``x = pi`` and NaN at ``2 pi``, because it normalises the Miller sweep by
    ``sin_x / s_asc[0]``. So this is not a consistency check between two
    implementations; it is a check against arithmetic.

        ``S_0 = sin x``
        ``S_1 = sin x / x - cos x``
        ``S_2 = (3/x^2 - 1) sin x - (3/x) cos x``

    The defect this pins was live in micrax on 2026-08-05: ``x = k r_max`` sweeps
    through ``n pi`` continuously, and at ``x = 10 pi`` the ``l = 4`` phase shift
    read 2.2115 against a smooth trend of 2.4022. The cause was
    ``r_1 = S_0 / S_1`` being formed as ``3/x - 1/r_2`` -- two terms agreeing to
    sixteen digits when ``S_0 -> 0``, so 100% relative error, inherited by every
    higher order through the cumulative sum.

    The cure is that ``S_0`` and ``S_1`` cannot both be small (``S_0 = 0`` forces
    ``S_1 = -cos x = +-1``), so both are written in closed form and the
    accumulation starts at order 2, never touching ``r_1``.
    """
    import math

    from jaxstro.numerics.special import riccati_bessel_log_basis, riccati_seed_order

    xs = [math.pi, 2.0 * math.pi, 3.0 * math.pi, math.pi + 1e-12, math.pi - 1e-12]
    x = jnp.asarray(xs)
    degree = 6
    sign_s, log_s, _, _ = riccati_bessel_log_basis(
        x, degree=degree, seed_order=riccati_seed_order(degree, 20.0)
    )
    got = sign_s * jnp.exp(log_s)

    assert bool(jnp.all(jnp.isfinite(log_s))), "log|S| went non-finite at a zero of S_0"

    for i, xv in enumerate(xs):
        closed = (
            math.sin(xv),
            math.sin(xv) / xv - math.cos(xv),
            (3.0 / xv**2 - 1.0) * math.sin(xv) - (3.0 / xv) * math.cos(xv),
        )
        for ell, want in enumerate(closed):
            err = abs(float(got[ell, i]) - want) / max(abs(want), 1e-12)
            assert err < 1e-10, (
                f"x = {xv!r}, l = {ell}: got {float(got[ell, i])!r}, closed form "
                f"{want!r} (rel {err:.2e})"
            )


def test_the_value_basis_is_exact_at_the_zeros_of_sin():
    """``x = n pi`` broke the NORMALISATION, not the recurrence.

    Miller's sweep fixes every ratio and no overall scale, so it must be tied to
    one known value. Tying it to ``S_0 = sin x`` fails exactly where ``S_0``
    vanishes: the sweep's own last step is ``S_0 = (3/x) S_1 - S_2``, which at
    ``x = pi`` is ``0.9549 - 0.9549``. The array was then normalised by the one
    value in it computed to no significant digits.

    Measured before the fix, against closed forms: ``S_1(pi) = 0.297774`` for a
    true ``1.000000`` -- a factor of 3.36 -- and every order NaN at ``2 pi``.
    Live in micrax, whose matching evaluates at ``x = k r_max`` and sweeps
    through ``n pi`` continuously.

    The anchor is now the larger of ``|S_0|`` and ``|S_1|``, which cannot both be
    small (``S_0 = 0`` forces ``S_1 = -cos x = +-1``).

    **Small ``x`` is checked in the same test on purpose.** The obvious extra
    step -- also take ``S_1`` from its closed form -- makes things WORSE, because
    ``sin x / x - cos x`` cancels catastrophically as ``x -> 0``. It was tried,
    and it pushed the Wronskian residual from 3.5e-14 to 4.9e-10. So this pins
    both ends: the sweep owns order 1, the closed form owns order 0, and neither
    choice is arbitrary.
    """
    import math

    from jaxstro.numerics.special import riccati_bessel_basis, riccati_seed_order

    xs = [math.pi, 2.0 * math.pi, 3.0 * math.pi, 2.0, 7.3, 0.5, 1.0e-3]
    x = jnp.asarray(xs)
    degree = 8
    s, c = riccati_bessel_basis(
        x, degree=degree, seed_order=riccati_seed_order(degree, 30.0)
    )
    assert bool(jnp.all(jnp.isfinite(s))), "S went non-finite"
    assert bool(jnp.all(jnp.isfinite(c))), "C went non-finite"

    for i, xv in enumerate(xs):
        closed = [
            math.sin(xv),
            math.sin(xv) / xv - math.cos(xv),
            (3.0 / xv**2 - 1.0) * math.sin(xv) - (3.0 / xv) * math.cos(xv),
        ]
        if xv < 0.01:  # the closed forms themselves cancel here; use the series
            closed[1] = xv**2 / 3.0 - xv**4 / 30.0
            closed[2] = xv**3 / 15.0 - xv**5 / 210.0
        for ell, want in enumerate(closed):
            err = abs(float(s[ell, i]) - want) / max(abs(want), 1e-300)
            assert err < 1e-12, (
                f"x = {xv!r}, l = {ell}: got {float(s[ell, i])!r}, expected "
                f"{want!r} (rel {err:.2e})"
            )


def test_the_basis_holds_on_a_DENSE_sweep_not_just_at_chosen_points():
    """**The guard shape that would have caught all four Riccati-Bessel defects.**

    Four of the seven commits ever made to this module are fixes to the same
    operation -- tying Miller's downward sweep, which fixes every ratio and no
    overall scale, to one known absolute value:

    ==========  =======================================================
    ``8365c85`` the normalisation's derivative carried ``1/s[0]**2`` and
                underflowed: finite values, NaN derivatives
    ``e56d5eb`` a rescale fired inside the retained window, so the array
                carried two scales
    ``165a4d0`` the anchor was ``S_0``, which vanishes at ``x = n pi``
    ``8a2e06e`` (log basis) ``r_1`` formed through a cancellation, same
                zeros
    ==========  =======================================================

    The recurrence has never been wrong. The seam has been wrong four times.

    **Every one was found by a caller, not by this file**, and the reason is
    visible in how they are tested: point checks pick convenient arguments
    (0.5, 2, 7.3, 25), while micrax evaluates at ``x = k r_max`` and sweeps
    continuously through thousands. A special function's failures live at
    SPECIFIC arguments -- zeros, thresholds, regime boundaries -- and nobody
    picks those by hand. The one dense test in this file
    (``test_wronskian_holds_across_the_rescale_band_at_production_seed_order``)
    is also the only one that ever caught a regression before a caller did, and
    it caught one during the 165a4d0 fix itself.

    So this sweeps densely through eighteen zeros of ``sin x`` and gates on
    CLOSED FORMS -- an oracle that is exact at every argument, not a reference
    implementation that could share a bug.
    """

    from jaxstro.numerics.special import riccati_bessel_basis, riccati_seed_order

    x = jnp.linspace(0.05, 56.0, 3000)  # spans 17 zeros of sin x
    degree = 8
    s, c = riccati_bessel_basis(
        x, degree=degree, seed_order=riccati_seed_order(degree, 60.0)
    )
    assert bool(jnp.all(jnp.isfinite(s))), "S non-finite somewhere on the sweep"
    assert bool(jnp.all(jnp.isfinite(c))), "C non-finite somewhere on the sweep"

    sin_x, cos_x = jnp.sin(x), jnp.cos(x)
    closed = jnp.stack(
        [
            sin_x,
            sin_x / x - cos_x,
            (3.0 / x**2 - 1.0) * sin_x - (3.0 / x) * cos_x,
        ]
    )
    # Scaled by the LOCAL envelope: near a zero of one order the others are O(1),
    # so a pure relative test would divide by ~0 and report noise as failure.
    envelope = jnp.maximum(jnp.max(jnp.abs(closed), axis=0), 1.0e-12)
    err = jnp.max(jnp.abs(s[:3] - closed) / envelope)
    worst = int(jnp.argmax(jnp.max(jnp.abs(s[:3] - closed) / envelope, axis=0)))
    assert float(err) < 1e-12, (
        f"worst deviation from closed form {float(err):.3e} at x = "
        f"{float(x[worst]):.6f} (sin x = {float(sin_x[worst]):.3e}) -- a "
        "normalisation defect looks exactly like this and point checks miss it."
    )


class TestOcpFreeEnergyPC00:
    """PC00 eq. (16) one-component-plasma free energy against a 60-digit reference."""

    @staticmethod
    def _fixture():
        import json
        import pathlib

        path = (
            pathlib.Path(__file__).resolve().parents[1]
            / "fixtures/pc00/ocp_reference.json"
        )
        return json.loads(path.read_text())

    def test_coefficients_are_table_i_ref6(self):
        assert special._PC00_A1 == -0.9070
        assert special._PC00_A2 == 0.62954
        assert special._PC00_B1 == 4.56e-3
        assert special._PC00_B2 == 211.6
        assert special._PC00_B3 == -1.0e-4
        assert special._PC00_B4 == 4.62e-3
        assert special._PC00_A3 == pytest.approx(0.2771045956622158, rel=1e-15)

    def test_value_matches_60_digit_reference(self):
        rows = [r for r in self._fixture()["rows"] if float(r["gamma"]) >= 1e-3]
        g = jnp.array([float(r["gamma"]) for r in rows])
        ref = jnp.array([float(r["f"]) for r in rows])
        err = jnp.abs(special.ocp_free_energy_pc00(g) / ref - 1.0)
        assert float(err.max()) < 1e-9

    def test_derivatives_match_reference_and_ad(self):
        rows = [r for r in self._fixture()["rows"] if float(r["gamma"]) >= 1e-3]
        g = jnp.array([float(r["gamma"]) for r in rows])
        for name, fn in (
            ("f1", special.ocp_free_energy_pc00_d1),
            ("f2", special.ocp_free_energy_pc00_d2),
        ):
            ref = jnp.array([float(r[name]) for r in rows])
            assert float(jnp.abs(fn(g) / ref - 1.0).max()) < 1e-9
        grad = jax.vmap(jax.grad(special.ocp_free_energy_pc00))(g)
        hess = jax.vmap(jax.hessian(special.ocp_free_energy_pc00))(g)
        assert (
            float(jnp.abs(special.ocp_free_energy_pc00_d1(g) / grad - 1.0).max())
            < 1e-12
        )
        assert (
            float(jnp.abs(special.ocp_free_energy_pc00_d2(g) / hess - 1.0).max())
            < 1e-12
        )

    def test_debye_huckel_approach_scales_as_sqrt_gamma(self):
        # f / f_DH - 1 = c sqrt(gamma): c = 0.018726 as gamma -> 0 (mpmath, 60 digits).
        for r in self._fixture()["dh"]:
            g = float(r["gamma"])
            if g <= 1e-8:
                c = float(r["f_over_dh_minus_1"]) / g**0.5
                assert c == pytest.approx(
                    0.018726, abs=1e-4
                )  # c(1e-8) = 0.018683; bound set from the measurement
        # The float64 evaluation reproduces the deviation where rounding is below it.
        g = jnp.array([1e-6, 1e-4])
        f = special.ocp_free_energy_pc00(g)
        dev = f / (-(g**1.5) / math.sqrt(3.0)) - 1.0
        ref = jnp.array(
            [
                float(r["f_over_dh_minus_1"])
                for r in self._fixture()["dh"]
                if float(r["gamma"]) in (1e-6, 1e-4)
            ]
        )
        assert float(jnp.abs(dev - ref).max()) < 1e-6

    def test_zero_and_d1_finite_at_origin(self):
        z = jnp.array(0.0)
        assert float(special.ocp_free_energy_pc00(z)) == 0.0
        assert float(special.ocp_free_energy_pc00_d1(z)) == 0.0
