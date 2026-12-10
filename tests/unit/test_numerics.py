# tests/test_numerics.py
"""
Tests for jaxstro.numerics modules.

Verifies numerical utilities work correctly with JAX transforms.
"""

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import pytest

from jaxstro import quad
from jaxstro.numerics import (
    compensated,
    interpolation,
    rootfinding,
    stats,
)


class TestSafeLog:
    """Tests for safe_log function."""

    def test_positive_values(self):
        """safe_log should match log for positive values."""
        x = jnp.array([1.0, 2.0, 10.0])
        result = stats.safe_log(x)
        expected = jnp.log(x)
        assert jnp.allclose(result, expected)

    def test_zero_finite(self):
        """safe_log(0) should be finite (not -inf)."""
        result = stats.safe_log(jnp.array(0.0))
        assert jnp.isfinite(result)

    def test_negative_finite(self):
        """safe_log of negative values should be finite."""
        result = stats.safe_log(jnp.array(-1.0))
        assert jnp.isfinite(result)

    def test_jit_compatible(self):
        """safe_log should work under jit."""
        f = jax.jit(stats.safe_log)
        result = f(jnp.array([0.0, 1.0, 2.0]))
        assert jnp.all(jnp.isfinite(result))

    def test_vmap_compatible(self):
        """safe_log should work under vmap."""
        xs = jnp.array([[0.0, 1.0], [2.0, 3.0]])
        result = jax.vmap(stats.safe_log)(xs)
        assert result.shape == (2, 2)


class TestSafeExp:
    """Tests for safe_exp function."""

    def test_normal_values(self):
        """safe_exp should match exp for normal values."""
        x = jnp.array([0.0, 1.0, 10.0])
        result = stats.safe_exp(x)
        expected = jnp.exp(x)
        assert jnp.allclose(result, expected)

    def test_large_values_clipped(self):
        """safe_exp should clip large exponents."""
        result = stats.safe_exp(jnp.array(1000.0))
        # Should be exp(100), not inf
        expected = jnp.exp(100.0)
        assert jnp.allclose(result, expected)

    def test_custom_max(self):
        """safe_exp should respect custom max_exp."""
        result = stats.safe_exp(jnp.array(100.0), max_exp=50.0)
        expected = jnp.exp(50.0)
        assert jnp.allclose(result, expected)

    def test_safe_primitives_are_finite_with_default_float32(self):
        """Public safe primitives must not rely on the test suite's global x64 mode."""
        script = """
import jax
import jax.numpy as jnp

from jaxstro.numerics.stats import relative_error, safe_div, safe_exp

x = jnp.array(1.0, dtype=jnp.float32)
zero = jnp.array(0.0, dtype=jnp.float32)
assert not jax.config.x64_enabled
assert bool(jnp.isfinite(safe_exp(jnp.array(100.0, dtype=jnp.float32))))
assert bool(jnp.isfinite(safe_div(x, zero)))
assert bool(jnp.isfinite(relative_error(x, zero)))
assert bool(jnp.isfinite(jax.grad(lambda d: safe_div(x, d))(zero)))
"""
        env = os.environ.copy()
        env["JAX_ENABLE_X64"] = "0"
        result = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            capture_output=True,
            env=env,
            text=True,
        )
        assert result.returncode == 0, result.stderr

    def test_integer_inputs_respect_x64(self):
        """Catches hardcoded float32 promotion for integer inputs when x64 is enabled."""
        out = stats.safe_exp(jnp.array([0, 1]))
        assert out.dtype == jnp.asarray(0.0).dtype


class TestSafeDiv:
    """Tests for safe_div function."""

    def test_normal_division(self):
        """safe_div should match regular division for normal values."""
        result = stats.safe_div(jnp.array(10.0), jnp.array(2.0))
        assert jnp.allclose(result, 5.0)

    def test_zero_denominator_finite(self):
        """safe_div with zero denominator should be finite."""
        result = stats.safe_div(jnp.array(1.0), jnp.array(0.0))
        assert jnp.isfinite(result)

    def test_differentiable(self):
        """safe_div should be differentiable."""

        def f(x):
            return stats.safe_div(x, x + 1.0)

        grad_f = jax.grad(f)
        result = grad_f(jnp.array(1.0))
        assert jnp.isfinite(result)


class TestRelativeError:
    """Tests for relative_error function."""

    def test_same_values(self):
        """relative_error of identical values should be 0."""
        x = jnp.array([1.0, 2.0, 3.0])
        result = stats.relative_error(x, x)
        assert jnp.allclose(result, 0.0)

    def test_known_error(self):
        """relative_error should compute correct value."""
        result = stats.relative_error(jnp.array(1.1), jnp.array(1.0))
        assert jnp.allclose(result, 0.1)

    def test_zero_old_value(self):
        """relative_error with zero old value should be finite."""
        result = stats.relative_error(jnp.array(1.0), jnp.array(0.0))
        assert jnp.isfinite(result)

    def test_always_positive(self):
        """relative_error should always be non-negative."""
        result = stats.relative_error(jnp.array(0.5), jnp.array(1.0))
        assert result >= 0


class TestCheckConvergence:
    """Tests for check_convergence function."""

    def test_converged(self):
        """check_convergence should return True for small changes."""
        x_old = jnp.array([1.0, 2.0, 3.0])
        x_new = jnp.array([1.0000001, 2.0000001, 3.0000001])
        assert stats.check_convergence(x_new, x_old, tol=1e-5)

    def test_not_converged(self):
        """check_convergence should return False for large changes."""
        x_old = jnp.array([1.0, 2.0, 3.0])
        x_new = jnp.array([1.1, 2.0, 3.0])
        assert not stats.check_convergence(x_new, x_old, tol=1e-5)

    def test_uses_max_error(self):
        """check_convergence should use maximum error across array."""
        x_old = jnp.array([1.0, 1.0])
        x_new = jnp.array([1.0000001, 1.1])  # Second element has 10% error
        assert not stats.check_convergence(x_new, x_old, tol=1e-5)


class TestLogsumexp:
    """Tests for logsumexp function."""

    def test_basic(self):
        """logsumexp should compute log(sum(exp(x)))."""
        x = jnp.array([0.0, 0.0])  # log(exp(0) + exp(0)) = log(2)
        result = stats.logsumexp(x)
        assert jnp.allclose(result, jnp.log(2.0))

    def test_stability(self):
        """logsumexp should handle large values stably."""
        x = jnp.array([1000.0, 1000.0])
        result = stats.logsumexp(x)
        # log(2 * exp(1000)) = 1000 + log(2)
        expected = 1000.0 + jnp.log(2.0)
        assert jnp.allclose(result, expected)


class TestInterp1d:
    """Tests for interp1d function."""

    def test_exact_points(self):
        """Interpolation at grid points should be exact."""
        x = jnp.array([0.0, 1.0, 2.0])
        y = jnp.array([0.0, 1.0, 4.0])
        result = interpolation.interp1d(x, y, x)
        assert jnp.allclose(result, y)

    def test_midpoint(self):
        """Linear interpolation at midpoint."""
        x = jnp.array([0.0, 2.0])
        y = jnp.array([0.0, 4.0])
        result = interpolation.interp1d(x, y, jnp.array(1.0))
        assert jnp.allclose(result, 2.0)

    def test_extrapolation_clamped(self):
        """Values outside range should be clamped by default."""
        x = jnp.array([0.0, 1.0])
        y = jnp.array([0.0, 1.0])
        result = interpolation.interp1d(x, y, jnp.array(-1.0))
        assert jnp.allclose(result, 0.0)  # Clamped to first value


class TestTabulatedFunction1D:
    """Tests for TabulatedFunction1D class."""

    def test_callable(self):
        """TabulatedFunction1D should be callable."""
        x = jnp.array([0.0, 1.0, 2.0])
        y = jnp.array([0.0, 1.0, 4.0])
        f = interpolation.TabulatedFunction1D(x, y)
        result = f(jnp.array(0.5))
        assert jnp.allclose(result, 0.5)

    def test_pytree(self):
        """TabulatedFunction1D should be a valid pytree."""
        x = jnp.array([0.0, 1.0])
        y = jnp.array([0.0, 1.0])
        f = interpolation.TabulatedFunction1D(x, y)

        # Should work in jit
        @jax.jit
        def use_table(table, x_new):
            return table(x_new)

        result = use_table(f, jnp.array(0.5))
        assert jnp.allclose(result, 0.5)


class TestCumulativeSimpson:
    """Tests for cumulative Simpson panel integration."""

    def test_cumulative_simpson_panel_endpoints_exact_for_cubic(self):
        x = jnp.linspace(0.0, 4.0, 9)
        y = x**3

        result = quad.cumulative_simpson(y, x)

        expected = x[::2] ** 4 / 4.0
        assert result.shape == expected.shape
        assert jnp.allclose(result, expected, atol=1e-12)

    def test_cumulative_simpson_supports_axis_and_dx(self):
        x = jnp.linspace(0.0, 4.0, 9)
        y = jnp.stack([x**2, 2.0 * x**2], axis=0)

        result = quad.cumulative_simpson(y, dx=0.5, axis=-1)

        expected = jnp.stack([x[::2] ** 3 / 3.0, 2.0 * x[::2] ** 3 / 3.0], axis=0)
        assert result.shape == (2, 5)
        assert jnp.allclose(result, expected, atol=1e-12)

    def test_cumulative_simpson_rejects_even_sample_count(self):
        with pytest.raises(ValueError, match="odd number"):
            quad.cumulative_simpson(jnp.ones(4))


class TestBisect:
    """Tests for bisect rootfinding."""

    def test_sqrt2(self):
        """Find sqrt(2) via bisection."""

        @jax.jit
        def find_root(a, b):
            return rootfinding.bisect(lambda x: x**2 - 2.0, a, b)

        root = find_root(jnp.array(1.0), jnp.array(2.0))
        assert jnp.allclose(root, jnp.sqrt(2.0), atol=1e-7)

    def test_linear(self):
        """Find root of linear function."""

        @jax.jit
        def find_root(a, b):
            return rootfinding.bisect(lambda x: 2.0 * x - 1.0, a, b)

        root = find_root(jnp.array(0.0), jnp.array(1.0))
        assert jnp.allclose(root, 0.5, atol=1e-7)

    def test_vmap_compatible(self):
        """bisect should work with vmap over brackets."""

        @jax.jit
        def find_roots(a_arr, b_arr):
            def solve_one(a, b):
                return rootfinding.bisect(lambda x: x**2 - 2.0, a, b)

            return jax.vmap(solve_one)(a_arr, b_arr)

        a_arr = jnp.array([1.0, 1.0])
        b_arr = jnp.array([2.0, 3.0])
        roots = find_roots(a_arr, b_arr)
        assert jnp.allclose(roots, jnp.sqrt(2.0), atol=1e-7)

    def test_grad_compatible(self):
        """bisect should be differentiable w.r.t. brackets."""

        @jax.jit
        def find_root(a, b):
            return rootfinding.bisect(lambda x: x**2 - 2.0, a, b)

        # Gradient w.r.t. left bracket should exist and be finite
        grad_fn = jax.grad(find_root, argnums=0)
        g = grad_fn(jnp.array(1.0), jnp.array(2.0))
        assert jnp.isfinite(g)


class TestBracketExpand:
    """Tests for bracket expansion around an initial point."""

    def test_finds_sign_change_with_static_expansion_count(self):
        lo, hi, found = rootfinding.bracket_expand(
            lambda x: x**2 - 4.0,
            x0=0.0,
            step=0.25,
            growth=2.0,
            max_steps=6,
        )
        assert bool(found)
        assert lo <= -2.0
        assert hi >= 2.0
        assert rootfinding.bisect(lambda x: x**2 - 4.0, lo, hi) == pytest.approx(-2.0)

    def test_reports_missing_bracket_without_throwing(self):
        lo, hi, found = rootfinding.bracket_expand(
            lambda x: x**2 + 1.0,
            x0=0.0,
            step=0.5,
            growth=2.0,
            max_steps=4,
        )
        assert not bool(found)
        assert jnp.isfinite(lo)
        assert jnp.isfinite(hi)

    def test_jit_and_vmap_compatible(self):
        @jax.jit
        def solve_many(x0):
            return jax.vmap(
                lambda guess: rootfinding.bracket_expand(
                    lambda x: x - 3.0,
                    guess,
                    step=0.5,
                    growth=2.0,
                    max_steps=5,
                )
            )(x0)

        lo, hi, found = solve_many(jnp.array([0.0, 2.5, 5.0]))
        assert jnp.all(found)
        assert jnp.all(lo <= 3.0)
        assert jnp.all(hi >= 3.0)

    def test_rejects_invalid_static_controls(self):
        with pytest.raises(ValueError, match="max_steps"):
            rootfinding.bracket_expand(lambda x: x, 0.0, max_steps=0)
        with pytest.raises(ValueError, match="step"):
            rootfinding.bracket_expand(lambda x: x, 0.0, step=0.0)
        with pytest.raises(ValueError, match="growth"):
            rootfinding.bracket_expand(lambda x: x, 0.0, growth=1.0)

    def test_integer_inputs_respect_x64(self):
        """Catches hardcoded float32 promotion in bracket_expand when x64 is enabled."""
        lo, hi, found = rootfinding.bracket_expand(
            lambda x: x - 2.5, x0=0, step=1, growth=2
        )
        expected_dtype = jnp.asarray(0.0).dtype
        assert bool(found)
        assert lo.dtype == expected_dtype
        assert hi.dtype == expected_dtype


class TestSafeguardedBracketPrimitives:
    """Contracts for auditable sign-bracket state and proposals."""

    @staticmethod
    def _assert_state_equal(actual, expected):
        for actual_leaf, expected_leaf in zip(actual, expected, strict=True):
            assert jnp.array_equal(actual_leaf, expected_leaf, equal_nan=True)

    def test_initializes_sign_change_and_endpoint_roots(self):
        bracket = rootfinding.initialize_bracket(0.0, 2.0, -1.0, 1.0)
        lo_root = rootfinding.initialize_bracket(0.0, 2.0, 0.0, 1.0)
        hi_root = rootfinding.initialize_bracket(0.0, 2.0, -1.0, 0.0)
        missing = rootfinding.initialize_bracket(0.0, 2.0, 1.0, 2.0)

        assert bool(bracket.bracketed)
        assert bool(lo_root.bracketed)
        assert bool(hi_root.bracketed)
        assert not bool(missing.bracketed)

    def test_updates_each_side_without_losing_bracket(self):
        state = rootfinding.initialize_bracket(0.0, 4.0, -2.0, 2.0)
        replace_lo = rootfinding.update_bracket(state, 1.0, -1.0)
        replace_hi = rootfinding.update_bracket(state, 3.0, 1.0)

        assert bool(replace_lo.bracketed)
        assert replace_lo.lo == 1.0
        assert replace_lo.hi == 4.0
        assert replace_lo.f_lo == -1.0
        assert replace_lo.f_hi == 2.0
        assert bool(replace_hi.bracketed)
        assert replace_hi.lo == 0.0
        assert replace_hi.hi == 3.0
        assert replace_hi.f_lo == -2.0
        assert replace_hi.f_hi == 1.0

    def test_exact_interior_root_collapses_bracket(self):
        state = rootfinding.initialize_bracket(0.0, 4.0, -2.0, 2.0)
        updated = rootfinding.update_bracket(state, 2.0, 0.0)

        assert bool(updated.bracketed)
        assert updated.lo == 2.0
        assert updated.hi == 2.0
        assert updated.f_lo == 0.0
        assert updated.f_hi == 0.0

    def test_invalid_or_nonfinite_update_is_exact_noop(self):
        state = rootfinding.initialize_bracket(0.0, 4.0, -2.0, 2.0)

        self._assert_state_equal(
            rootfinding.update_bracket(state, 2.0, 0.0, valid=False), state
        )
        self._assert_state_equal(rootfinding.update_bracket(state, jnp.nan, 0.0), state)
        self._assert_state_equal(rootfinding.update_bracket(state, 2.0, jnp.inf), state)
        self._assert_state_equal(rootfinding.update_bracket(state, 5.0, 3.0), state)

    def test_accepts_well_conditioned_safely_interior_secant(self):
        state = rootfinding.initialize_bracket(0.0, 3.0, -2.0, 1.0)
        proposal = rootfinding.propose_bracketed(state, safeguard_fraction=0.1)

        assert proposal.x == pytest.approx(2.0)
        assert proposal.kind == rootfinding.PROPOSAL_SECANT
        assert not bool(proposal.safeguarded)

    def test_integer_endpoint_evidence_promotes_to_inexact_dtype(self):
        state = rootfinding.initialize_bracket(0, 3, -2, 1)
        proposal = rootfinding.propose_bracketed(state, safeguard_fraction=0.1)

        assert jnp.issubdtype(state.lo.dtype, jnp.inexact)
        assert proposal.x == pytest.approx(2.0)
        assert proposal.kind == rootfinding.PROPOSAL_SECANT

    @pytest.mark.parametrize(
        "state",
        [
            pytest.param(
                lambda: rootfinding.BracketState(0.0, 2.0, 1.0, 1.0, True),
                id="degenerate-denominator",
            ),
            pytest.param(
                lambda: rootfinding.BracketState(-1.0, 1.0, -1.0e308, 1.0e308, True),
                id="nonfinite-interpolation",
            ),
            pytest.param(
                lambda: rootfinding.BracketState(0.0, 2.0, 1.0, 2.0, True),
                id="out-of-bracket-interpolation",
            ),
            pytest.param(
                lambda: rootfinding.initialize_bracket(0.0, 2.0, -1.0e-12, 1.0),
                id="inadequate-progress",
            ),
        ],
    )
    def test_rejects_unsafe_secant_with_midpoint_fallback(self, state):
        proposal = rootfinding.propose_bracketed(state(), safeguard_fraction=0.1)

        assert proposal.x == pytest.approx(1.0 if state().lo == 0.0 else 0.0)
        assert proposal.kind == rootfinding.PROPOSAL_MIDPOINT
        assert bool(proposal.safeguarded)

    def test_endpoint_root_tie_breaking_and_missing_kind_are_deterministic(self):
        both_roots = rootfinding.BracketState(1.0, 2.0, 0.0, 0.0, True)
        missing = rootfinding.initialize_bracket(0.0, 2.0, 1.0, 2.0)

        root_proposal = rootfinding.propose_bracketed(
            both_roots, safeguard_fraction=0.1
        )
        missing_proposal = rootfinding.propose_bracketed(
            missing, safeguard_fraction=0.1
        )

        assert root_proposal.x == 1.0
        assert root_proposal.kind == rootfinding.PROPOSAL_LO_ENDPOINT
        assert not bool(root_proposal.safeguarded)
        assert jnp.isnan(missing_proposal.x)
        assert missing_proposal.kind == rootfinding.PROPOSAL_NONE
        assert not bool(missing_proposal.safeguarded)

    def test_primitives_compose_with_jit(self):
        @jax.jit
        def refine(lo, hi, f_lo, f_hi, x, fx):
            state = rootfinding.initialize_bracket(lo, hi, f_lo, f_hi)
            updated = rootfinding.update_bracket(state, x, fx)
            return rootfinding.propose_bracketed(updated, safeguard_fraction=0.1)

        proposal = refine(0.0, 4.0, -2.0, 2.0, 1.0, -1.0)
        assert proposal.x == pytest.approx(2.0)
        assert proposal.kind == rootfinding.PROPOSAL_SECANT


class TestSafeguardedBracketedRoot:
    """Value-first fixed-scan solver contracts and telemetry."""

    @staticmethod
    def _solve(f, lo=0.0, hi=4.0, **kwargs):
        controls = {
            "max_steps": 64,
            "atol": 1.0e-12,
            "rtol": 1.0e-12,
            "safeguard_fraction": 0.1,
        }
        controls.update(kwargs)
        return rootfinding.safeguarded_bracketed_root(f, lo, hi, **controls)

    def test_linear_root_converges_with_deterministic_secant_trace(self):
        result = self._solve(lambda x: x - 2.0)

        assert bool(result.bracketed)
        assert bool(result.converged)
        assert result.root == pytest.approx(2.0)
        assert result.residual == pytest.approx(0.0)
        assert int(result.n_evaluations) == 3
        assert result.trace.proposal.shape == (64,)
        assert result.trace.residual.shape == (64,)
        assert result.trace.lo.shape == (64,)
        assert result.trace.hi.shape == (64,)
        assert result.trace.f_lo.shape == (64,)
        assert result.trace.f_hi.shape == (64,)
        assert result.trace.proposal_kind.shape == (64,)
        assert result.trace.executed.shape == (64,)
        assert result.trace.admissible.shape == (64,)
        assert result.trace.converged.shape == (64,)
        assert int(result.trace.proposal_kind[0]) == rootfinding.PROPOSAL_SECANT
        assert bool(result.trace.executed[0])
        assert bool(result.trace.admissible[0])
        assert bool(result.trace.converged[0])
        assert jnp.all(jnp.isnan(result.trace.proposal[1:]))
        assert jnp.all(jnp.isnan(result.trace.residual[1:]))
        assert jnp.all(result.trace.proposal_kind[1:] == rootfinding.PROPOSAL_NONE)
        assert not bool(jnp.any(result.trace.executed[1:]))
        assert not bool(jnp.any(result.trace.admissible[1:]))
        assert not bool(jnp.any(result.trace.converged[1:]))

    @pytest.mark.parametrize(
        ("f", "lo", "hi", "expected"),
        [
            pytest.param(lambda x: x - 1.0, 1.0, 3.0, 1.0, id="lo-root"),
            pytest.param(lambda x: x - 3.0, 1.0, 3.0, 3.0, id="hi-root"),
        ],
    )
    def test_exact_endpoint_root_executes_no_scan_evaluations(
        self, f, lo, hi, expected
    ):
        result = self._solve(f, lo=lo, hi=hi, max_steps=8)

        assert bool(result.bracketed)
        assert bool(result.converged)
        assert result.root == expected
        assert result.residual == 0.0
        assert int(result.n_evaluations) == 2
        assert not bool(jnp.any(result.trace.executed))
        assert jnp.all(jnp.isnan(result.trace.proposal))

    def test_missing_bracket_returns_typed_failure_without_fabricated_root(self):
        result = self._solve(lambda x: x**2 + 1.0, lo=-1.0, hi=1.0, max_steps=8)

        assert not bool(result.bracketed)
        assert not bool(result.converged)
        assert jnp.isnan(result.root)
        assert jnp.isnan(result.residual)
        assert int(result.n_evaluations) == 2
        assert not bool(jnp.any(result.trace.executed))
        assert jnp.all(result.trace.proposal_kind == rootfinding.PROPOSAL_NONE)

    def test_iteration_exhaustion_returns_best_evidence_but_not_success(self):
        result = self._solve(
            lambda x: x**2 - 2.0,
            lo=0.0,
            hi=2.0,
            max_steps=1,
            atol=0.0,
            rtol=0.0,
        )

        assert bool(result.bracketed)
        assert not bool(result.converged)
        assert jnp.isfinite(result.root)
        assert jnp.isfinite(result.residual)
        assert int(result.n_evaluations) == 3
        assert bool(result.trace.executed[0])
        assert not bool(result.trace.converged[0])

    def test_width_convergence_returns_evaluated_point_inside_final_bracket(self):
        def residual(x):
            scale = 0.05 + 25.0 * jnp.exp(-(((x - 0.25) / 0.1) ** 2))
            scale += 0.95 / (1.0 + jnp.exp(-20.0 * (x - 0.5)))
            return (x - 1.3) * scale

        result = self._solve(
            residual,
            lo=0.0,
            hi=2.0,
            max_steps=16,
            atol=0.5,
            rtol=0.0,
        )
        executed = result.trace.executed
        final_lo = result.trace.lo[executed][-1]
        final_hi = result.trace.hi[executed][-1]

        assert bool(result.converged)
        assert final_lo <= result.root <= final_hi
        assert abs(float(result.root) - 1.3) <= 0.5
        assert result.residual == pytest.approx(float(residual(result.root)))

    def test_initially_tolerance_certified_bracket_executes_no_scan_evaluation(self):
        result = self._solve(
            lambda x: x - 1.0,
            lo=0.9999999,
            hi=1.0000001,
            max_steps=8,
            atol=1.0e-6,
            rtol=0.0,
        )

        assert bool(result.converged)
        assert int(result.n_evaluations) == 2
        assert not bool(jnp.any(result.trace.executed))
        assert 0.9999999 <= result.root <= 1.0000001

    def test_exact_interior_root_and_post_update_bracket_are_recorded(self):
        result = self._solve(lambda x: x - 2.0, max_steps=4)

        assert result.trace.lo[0] == 2.0
        assert result.trace.hi[0] == 2.0
        assert result.trace.f_lo[0] == 0.0
        assert result.trace.f_hi[0] == 0.0

    @pytest.mark.parametrize(
        ("f", "lo", "hi", "expected", "max_steps"),
        [
            pytest.param(
                lambda x: x**2 - 2.0,
                0.0,
                2.0,
                jnp.sqrt(2.0),
                64,
                id="quadratic",
            ),
            pytest.param(
                lambda x: (x - 1.0) ** 3,
                0.0,
                3.0,
                1.0,
                64,
                id="flat-slope",
            ),
            pytest.param(
                lambda x: jnp.where(x < 0.3, 2.0 * (x - 0.3), 0.5 * (x - 0.3)),
                0.0,
                1.0,
                0.3,
                96,
                id="monotone-kink",
            ),
            pytest.param(
                lambda h: (0.7 - h) - h,
                0.0,
                1.0,
                0.35,
                64,
                id="oscillatory-fixed-point-residual",
            ),
        ],
    )
    def test_representative_analytic_roots(self, f, lo, hi, expected, max_steps):
        result = self._solve(f, lo=lo, hi=hi, max_steps=max_steps)

        assert bool(result.converged)
        assert result.root == pytest.approx(float(expected), abs=2.0e-10)
        assert abs(float(result.residual)) <= 1.0e-9

    def test_nonfinite_trial_is_executed_but_inadmissible(self):
        def residual(x):
            return jnp.where(x == 1.0, jnp.nan, x - 0.25)

        result = self._solve(
            residual,
            lo=0.0,
            hi=2.0,
            max_steps=8,
            atol=0.0,
            rtol=0.0,
            safeguard_fraction=0.49,
        )

        assert bool(result.trace.executed[0])
        assert not bool(result.trace.admissible[0])
        assert int(jnp.sum(result.trace.executed)) == 1
        assert int(result.n_evaluations) == 3
        assert not bool(result.converged)

    def test_integer_endpoints_return_typed_float_failure_or_root_evidence(self):
        result = self._solve(lambda x: x**2 - 2, lo=0, hi=2, max_steps=64)

        assert jnp.issubdtype(result.root.dtype, jnp.inexact)
        assert bool(result.converged)
        assert result.root == pytest.approx(float(jnp.sqrt(2.0)), abs=2.0e-10)

    def test_no_function_evaluations_occur_after_convergence(self):
        calls = []

        def residual(x):
            calls.append(x)
            return x - 2.0

        with jax.disable_jit():
            result = self._solve(residual, max_steps=8)

        assert bool(result.converged)
        assert len(calls) == 3
        assert int(result.n_evaluations) == len(calls)

    def test_jit_vmap_and_float64_contract(self):
        @jax.jit
        def solve(target):
            return rootfinding.safeguarded_bracketed_root(
                lambda x: x**2 - target,
                0.0,
                4.0,
                max_steps=64,
                atol=1.0e-12,
                rtol=1.0e-12,
                safeguard_fraction=0.1,
            )

        targets = jnp.array([1.0, 2.0, 9.0], dtype=jnp.float64)
        results = jax.vmap(solve)(targets)

        assert results.root.dtype == jnp.float64
        assert results.trace.proposal.dtype == jnp.float64
        assert results.root.shape == (3,)
        assert results.trace.proposal.shape == (3, 64)
        assert jnp.all(results.converged)
        assert jnp.allclose(results.root, jnp.sqrt(targets), atol=2.0e-10)


class TestBisectMany:
    """Tests for explicit vectorized independent bisection solves."""

    def test_solves_independent_brackets(self):
        targets = jnp.array([2.0, 3.0, 5.0])
        roots = rootfinding.bisect_many(
            lambda x: x**2 - targets,
            jnp.zeros_like(targets),
            jnp.full_like(targets, 3.0),
            max_steps=60,
        )
        assert jnp.allclose(roots, jnp.sqrt(targets), atol=1e-10)

    def test_jit_compatible(self):
        @jax.jit
        def solve(targets):
            return rootfinding.bisect_many(
                lambda x: x**2 - targets,
                jnp.zeros_like(targets),
                jnp.full_like(targets, 4.0),
            )

        targets = jnp.array([1.0, 4.0, 9.0])
        assert jnp.allclose(solve(targets), jnp.sqrt(targets), atol=1e-7)


class TestMonotoneInverseInterp:
    """Tests for inverse interpolation of monotone tables."""

    def test_inverts_piecewise_linear_monotone_table(self):
        x = jnp.array([0.0, 1.0, 2.0, 4.0])
        y = jnp.array([0.0, 0.2, 0.8, 1.0])
        y_new = jnp.array([0.1, 0.5, 0.9])
        result = rootfinding.monotone_inverse_interp(x, y, y_new)
        expected = jnp.array([0.5, 1.5, 3.0])
        assert jnp.allclose(result, expected)

    def test_clamps_queries_outside_monotone_range(self):
        x = jnp.array([2.0, 4.0, 8.0])
        y = jnp.array([0.0, 0.5, 1.0])
        result = rootfinding.monotone_inverse_interp(x, y, jnp.array([-0.1, 0.25, 1.2]))
        assert jnp.allclose(result, jnp.array([2.0, 3.0, 8.0]))

    def test_jit_vmap_and_grad_compatible(self):
        x = jnp.array([0.0, 1.0, 3.0])
        y = jnp.array([0.0, 0.25, 1.0])

        @jax.jit
        def evaluate(q):
            return rootfinding.monotone_inverse_interp(x, y, q)

        queries = jnp.array([0.1, 0.5, 0.9])
        vmapped = jax.vmap(lambda q: rootfinding.monotone_inverse_interp(x, y, q))(
            queries
        )
        assert jnp.allclose(evaluate(queries), vmapped)

        grad = jax.grad(lambda q: rootfinding.monotone_inverse_interp(x, y, q))(
            jnp.array(0.5)
        )
        assert jnp.isfinite(grad)

    def test_rejects_invalid_tables_eagerly(self):
        with pytest.raises(ValueError, match="same length"):
            rootfinding.monotone_inverse_interp(jnp.arange(3.0), jnp.arange(4.0), 0.5)
        with pytest.raises(ValueError, match="strictly increasing"):
            rootfinding.monotone_inverse_interp(
                jnp.array([0.0, 1.0, 2.0]),
                jnp.array([0.0, 0.5, 0.5]),
                0.2,
            )


class TestNewton:
    """Tests for newton rootfinding (auto-grad version)."""

    def test_sqrt2(self):
        """Find sqrt(2) via Newton's method with auto derivative."""

        @jax.jit
        def find_root(x0):
            return rootfinding.newton(lambda x: x**2 - 2.0, x0)

        root = find_root(jnp.array(1.5))
        assert jnp.allclose(root, jnp.sqrt(2.0), atol=1e-9)

    def test_vmap_compatible(self):
        """newton should work with vmap over initial guesses."""

        @jax.jit
        def find_roots(x0_arr):
            def solve_one(x0):
                return rootfinding.newton(lambda x: x**2 - 2.0, x0)

            return jax.vmap(solve_one)(x0_arr)

        x0_arr = jnp.array([1.5, 2.0, 1.0])
        roots = find_roots(x0_arr)
        assert jnp.allclose(roots, jnp.sqrt(2.0), atol=1e-9)

    def test_grad_compatible(self):
        """newton should be differentiable w.r.t. initial guess."""

        @jax.jit
        def find_root(x0):
            return rootfinding.newton(lambda x: x**2 - 2.0, x0)

        # Gradient should exist and be finite
        grad_fn = jax.grad(find_root)
        g = grad_fn(jnp.array(1.5))
        assert jnp.isfinite(g)


class TestNewtonWithGrad:
    """Tests for newton_with_grad rootfinding (explicit derivative)."""

    def test_sqrt2(self):
        """Find sqrt(2) via Newton's method with explicit derivative."""

        @jax.jit
        def find_root(x0):
            return rootfinding.newton_with_grad(
                lambda x: x**2 - 2.0, lambda x: 2.0 * x, x0
            )

        root = find_root(jnp.array(1.5))
        assert jnp.allclose(root, jnp.sqrt(2.0), atol=1e-9)

    def test_grad_compatible(self):
        """newton_with_grad should be differentiable w.r.t. initial guess."""

        @jax.jit
        def find_root(x0):
            return rootfinding.newton_with_grad(
                lambda x: x**2 - 2.0, lambda x: 2.0 * x, x0
            )

        # Gradient should exist and be finite
        grad_fn = jax.grad(find_root)
        g = grad_fn(jnp.array(1.5))
        assert jnp.isfinite(g)


class TestCertifiedPPF:
    """certified_ppf: converged bracketed inverse CDF with an implicit derivative.

    Analytic oracles:
      exponential  F = 1 - exp(-lam x),           x = -log1p(-u)/lam
      power law    F = (x^k - a^k)/(b^k - a^k),   x = (a^k + u (b^k - a^k))^(1/k), k = 1 - alpha
    """

    @staticmethod
    def _exp_cdf(x, lam):
        return -jnp.expm1(-lam * x)

    @staticmethod
    def _pl_cdf(x, p):
        alpha, a, b = p
        k = 1.0 - alpha
        return (x**k - a**k) / (b**k - a**k)

    @staticmethod
    def _pl_ppf(u, p):
        alpha, a, b = p
        k = 1.0 - alpha
        return (a**k + u * (b**k - a**k)) ** (1.0 / k)

    U = jnp.array([1e-12, 1e-6, 0.01, 0.3, 0.5, 0.9, 0.99, 1 - 1e-6, 1 - 1e-12])

    def test_exponential_matches_closed_form_to_few_ulp(self):
        lam = 1.7
        x = rootfinding.certified_ppf(
            lambda x, p: self._exp_cdf(x, p), lam, self.U, 0.0, 100.0, atol=1e-300
        )
        exact = -jnp.log1p(-self.U) / lam
        # Error bound: rounding of F (~eps) propagated by 1/f, plus ulps of x.
        eps = jnp.finfo(jnp.float64).eps
        bound = 8 * eps * (jnp.abs(exact) + 1.0 / (lam * (1.0 - self.U)))
        assert jnp.all(jnp.abs(x - exact) <= bound)

    def test_salpeter_power_law_relative_error_in_mass(self):
        p = (2.35, 0.08, 100.0)
        x = rootfinding.certified_ppf(self._pl_cdf, p, self.U, p[1], p[2])
        exact = self._pl_ppf(self.U, p)
        assert jnp.all(jnp.isfinite(x))
        rel = jnp.abs(x / exact - 1.0)
        # Attainable accuracy: eps relative in x, plus CDF rounding eps/(f x).
        dens = jax.vmap(jax.grad(self._pl_cdf), in_axes=(0, None))(exact, p)
        bound = 8 * jnp.finfo(jnp.float64).eps * (1.0 + 1.0 / (dens * exact))
        assert jnp.all(rel <= bound), (rel, bound)

    def test_endpoints_are_exact(self):
        p = (2.35, 0.08, 100.0)
        x = rootfinding.certified_ppf(self._pl_cdf, p, jnp.array([0.0, 1.0]), p[1], p[2])
        assert x[0] == p[1] and x[1] == p[2]

    def test_no_bracket_is_nan_not_a_clipped_value(self):
        x = rootfinding.certified_ppf(
            lambda x, p: self._exp_cdf(x, p), 1.0, jnp.array([-0.1, 1.1]), 0.0, 100.0
        )
        assert jnp.all(jnp.isnan(x))

    def test_nonconvergence_is_nan(self):
        x = rootfinding.certified_ppf(
            lambda x, p: self._exp_cdf(x, p), 1.0, jnp.array([0.37]), 0.0, 100.0,
            max_iter=2,
        )
        assert jnp.isnan(x[0])

    def test_derivative_wrt_u_matches_closed_form(self):
        lam = 1.3
        u = jnp.array([1e-6, 0.4, 0.999])
        ad = jax.vmap(jax.grad(lambda ui: rootfinding.certified_ppf(
            lambda x, p: self._exp_cdf(x, p), lam, ui, 0.0, 100.0, atol=1e-300)))(u)
        assert jnp.allclose(ad, 1.0 / (lam * (1.0 - u)), rtol=1e-12, atol=0.0)

    def test_derivative_wrt_power_law_slope_matches_high_precision(self):
        """d x / d alpha against a 50-digit reference.

        Near u -> 0 or 1, dF/dalpha is O(min(u, 1-u)) and is computed as a
        difference of O(1) terms, so the attainable relative accuracy in float64
        is ~eps / min(u, 1-u) for ANY float64 formula (closed form included).
        """
        mp = pytest.importorskip("mpmath")
        mp.mp.dps = 50
        alpha0, a, b = 2.35, 0.08, 100.0
        u = [1e-6, 0.2, 0.5, 0.95, 1 - 1e-9]

        def ref(ui):
            ua, am, bm = mp.mpf(ui), mp.mpf(a), mp.mpf(b)
            f = lambda al: (am ** (1 - al) + ua * (bm ** (1 - al) - am ** (1 - al))) ** (  # noqa: E731
                1 / (1 - al)
            )
            return float(mp.diff(f, mp.mpf(alpha0)))

        exact = jnp.array([ref(ui) for ui in u])
        uj = jnp.array(u)

        def solve(alpha):
            return rootfinding.certified_ppf(self._pl_cdf, (alpha, a, b), uj, a, b)

        ad = jax.jacfwd(solve)(alpha0)
        eps = jnp.finfo(jnp.float64).eps
        bound = 8 * eps * (1.0 + 1.0 / jnp.minimum(uj, 1.0 - uj))
        assert jnp.all(jnp.abs(ad / exact - 1.0) <= bound), (ad / exact - 1.0, bound)
        ad_rev = jax.grad(lambda al: jnp.sum(solve(al)))(alpha0)
        assert jnp.allclose(ad_rev, jnp.sum(ad), rtol=1e-13)

    def test_derivative_wrt_support_bound_in_cdf(self):
        """d x / d m_min enters through F (lo/hi are search bounds only)."""
        u = jnp.array([0.1, 0.5, 0.9])

        def solve(a):
            p = (2.35, a, 100.0)
            return rootfinding.certified_ppf(self._pl_cdf, p, u, a, 100.0)

        ad = jax.jacfwd(solve)(0.08)
        exact = jax.jacfwd(lambda a: self._pl_ppf(u, (2.35, a, 100.0)))(0.08)
        assert jnp.allclose(ad, exact, rtol=1e-10)

    def test_second_derivative_wrt_u(self):
        lam = 0.9
        f = lambda ui: rootfinding.certified_ppf(  # noqa: E731
            lambda x, p: self._exp_cdf(x, p), lam, ui, 0.0, 100.0, atol=1e-300)
        d2 = jax.grad(jax.grad(f))(0.3)
        assert jnp.allclose(d2, 1.0 / (lam * (1.0 - 0.3) ** 2), rtol=1e-10)

    def test_invariant_under_rescaling_x(self):
        u = jnp.linspace(0.05, 0.95, 19)

        def solve(scale):
            return rootfinding.certified_ppf(
                lambda x, p: self._exp_cdf(x, p), 1.7 / scale, u, 0.0, 100.0 * scale,
                atol=1e-300 * scale,
            ) / scale

        assert jnp.allclose(solve(1.0), solve(2.0e33), rtol=1e-14, atol=0.0)

    def test_jit_and_explicit_pdf(self):
        lam = 0.8
        u = jnp.linspace(0.05, 0.95, 40)

        @jax.jit
        def solve(u):
            return rootfinding.certified_ppf(
                lambda x, p: self._exp_cdf(x, p), lam, u, 0.0, 200.0,
                pdf=lambda x, p: p * jnp.exp(-p * x), atol=1e-300,
            )

        assert jnp.allclose(solve(u), -jnp.log1p(-u) / lam, rtol=1e-14)


class TestTrapz:
    """Tests for trapezoidal integration."""

    def test_constant(self):
        """Integral of constant should be constant * length."""
        y = jnp.ones(5)
        x = jnp.linspace(0.0, 1.0, 5)
        result = quad.trapezoid(y, x)
        assert jnp.allclose(result, 1.0)

    def test_linear(self):
        """Integral of x from 0 to 1 should be 0.5."""
        x = jnp.linspace(0.0, 1.0, 101)
        y = x
        result = quad.trapezoid(y, x)
        assert jnp.allclose(result, 0.5, atol=1e-4)


class TestCumulativeTrapz:
    """Tests for cumulative trapezoidal integration."""

    def test_starts_at_zero(self):
        """Cumulative integral should start at 0."""
        y = jnp.ones(5)
        x = jnp.linspace(0.0, 1.0, 5)
        result = quad.cumulative_trapezoid(y, x)
        assert result[0] == 0.0

    def test_ends_at_total(self):
        """Cumulative integral should end at total integral."""
        y = jnp.ones(5)
        x = jnp.linspace(0.0, 1.0, 5)
        cumulative = quad.cumulative_trapezoid(y, x)
        total = quad.trapezoid(y, x)
        assert jnp.allclose(cumulative[-1], total)


class TestJAXTransforms:
    """Tests for JAX transform compatibility."""

    def test_grad_through_safe_functions(self):
        """Gradients should work through safe_* functions."""

        def f(x):
            return stats.safe_log(stats.safe_exp(x))

        grad_f = jax.grad(f)
        result = grad_f(jnp.array(1.0))
        # d/dx log(exp(x)) = 1
        assert jnp.allclose(result, 1.0)

    def test_vmap_interpolation(self):
        """vmap should work over interpolation queries."""
        x = jnp.array([0.0, 1.0, 2.0])
        y = jnp.array([0.0, 1.0, 4.0])
        x_new = jnp.array([[0.5], [1.5]])

        result = jax.vmap(lambda xn: interpolation.interp1d(x, y, xn))(x_new)
        assert result.shape == (2, 1)


class TestCompensatedAccuracy:
    """Accuracy tests for Neumaier compensated summation.

    The whole point of the module is to beat naive float summation under
    catastrophic cancellation. The classic witness is [1e16, 1, -1e16, 1]:
    naive float64 summation loses the small terms and returns 0.0, while
    Neumaier summation recovers the exact answer 2.0.
    """

    def test_catastrophic_cancellation_array(self):
        terms = jnp.array([1e16, 1.0, -1e16, 1.0])
        # Sanity: naive summation does not recover 2.0 (loses the small terms).
        naive = jnp.sum(terms)
        assert not jnp.allclose(naive, 2.0)
        # Neumaier recovers the exact answer.
        result = compensated.compensated_sum_array(terms)
        assert jnp.allclose(result, 2.0)

    def test_catastrophic_cancellation_variadic(self):
        result = compensated.compensated_sum(
            jnp.array(1e16), jnp.array(1.0), jnp.array(-1e16), jnp.array(1.0)
        )
        assert jnp.allclose(result, 2.0)

    def test_compensated_dot_cancellation(self):
        a = jnp.array([1e16, 1.0, -1e16, 1.0])
        b = jnp.array([1.0, 1.0, 1.0, 1.0])
        # Naive dot loses precision and does NOT recover the exact 2.0.
        assert not jnp.allclose(jnp.dot(a, b), 2.0)
        result = compensated.compensated_dot(a, b)
        assert jnp.allclose(result, 2.0)

    def test_vector_sum_cancellation(self):
        vecs = jnp.array([[1e16, 1.0], [1.0, -1e16], [-1e16, 1e16], [1.0, 1.0]])
        result = compensated.compensated_vector_sum(vecs)
        assert jnp.allclose(result, jnp.array([2.0, 2.0]))

    def test_grad_through_compensated_sum(self):
        # Compensated sum is linear in its inputs; gradient should be all-ones.
        def f(terms):
            return compensated.compensated_sum_array(terms)

        g = jax.grad(f)(jnp.array([1e16, 1.0, -1e16, 1.0]))
        assert jnp.allclose(g, jnp.ones(4))


class TestSimpson:
    """Tests for Simpson's rule, including uniform-spacing validation."""

    def test_sin_integral(self):
        # ∫_0^π sin(x) dx = 2.
        x = jnp.linspace(0.0, jnp.pi, 101)
        y = jnp.sin(x)
        result = quad.simpson(y, x)
        assert jnp.allclose(result, 2.0, atol=1e-6)

    def test_polynomial_exact(self):
        # Simpson is exact for cubics: ∫_0^2 x^3 dx = 4.
        x = jnp.linspace(0.0, 2.0, 5)
        y = x**3
        result = quad.simpson(y, x)
        assert jnp.allclose(result, 4.0, atol=1e-10)

    def test_default_dx(self):
        # Without x, dx defaults to 1; ∫ over indices 0..2 of [1,1,1] = 2.
        y = jnp.ones(3)
        result = quad.simpson(y)
        assert jnp.allclose(result, 2.0)

    def test_even_points_raises(self):
        with pytest.raises(ValueError, match="odd number"):
            quad.simpson(jnp.ones(4))

    def test_too_few_points_raises(self):
        with pytest.raises(ValueError, match="odd number"):
            quad.simpson(jnp.ones(1))

    def test_nonuniform_spacing_is_exact_for_quadratics(self):
        x = jnp.array([0.0, 1.0, 3.0])  # spacings 1.0 and 2.0 differ
        assert jnp.allclose(quad.simpson(x**2, x), 9.0, rtol=1e-13)

    def test_uniform_spacing_ok(self):
        x = jnp.array([0.0, 1.0, 2.0])  # uniform
        y = x**2
        result = quad.simpson(y, x)
        # ∫_0^2 x^2 dx = 8/3.
        assert jnp.allclose(result, 8.0 / 3.0)

    def test_jit_compatible(self):
        # Under jit the eager uniformity check is skipped (tracers); the
        # numerics must still work for a uniform grid.
        x = jnp.linspace(0.0, jnp.pi, 101)
        y = jnp.sin(x)
        result = jax.jit(lambda x, y: quad.simpson(y, x))(x, y)
        assert jnp.allclose(result, 2.0, atol=1e-6)


class TestInterp1dValidation:
    """Monotonic-x validation for interp1d."""

    def test_non_monotonic_raises(self):
        x = jnp.array([0.0, 2.0, 1.0])  # not strictly increasing
        y = jnp.array([0.0, 1.0, 2.0])
        with pytest.raises(ValueError, match="strictly increasing"):
            interpolation.interp1d(x, y, jnp.array(0.5))

    def test_repeated_x_raises(self):
        x = jnp.array([0.0, 1.0, 1.0, 2.0])  # not strictly increasing (tie)
        y = jnp.array([0.0, 1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="strictly increasing"):
            interpolation.interp1d(x, y, jnp.array(0.5))

    def test_monotonic_x_ok(self):
        x = jnp.array([0.0, 1.0, 2.0])
        y = jnp.array([0.0, 1.0, 4.0])
        result = interpolation.interp1d(x, y, jnp.array(1.5))
        assert jnp.allclose(result, 2.5)

    def test_jit_skips_check(self):
        # Under jit the eager check is skipped; a valid monotonic grid works.
        x = jnp.array([0.0, 1.0, 2.0])
        y = jnp.array([0.0, 1.0, 4.0])
        result = jax.jit(lambda xn: interpolation.interp1d(x, y, xn))(jnp.array(0.5))
        assert jnp.allclose(result, 0.5)


def test_certified_ppf_ftol_stops_at_cdf_precision():
    """A CDF with rounding noise above rtol*|x|*pdf: ftol stops at the noise level.

    The perturbed CDF F(x) + 3 eps sin(1e15 x) has a residual floor of ~3 eps;
    with ftol = 8 eps the solve stops within a few Newton steps and the quantile
    is within (8 eps u)/f of the exact one; without it, the solver bisects the
    noise.
    """
    eps = float(jnp.finfo(jnp.float64).eps)

    def cdf(x, k):
        return 1.0 - jnp.exp(-k * x) + 3.0 * eps * jnp.sin(1e15 * x)

    def pdf(x, k):
        return k * jnp.exp(-k * x)

    k = 2.0
    u = jnp.linspace(0.05, 0.99, 50)
    exact = -jnp.log1p(-u) / k
    x = rootfinding.certified_ppf(cdf, k, u, 0.0, 40.0, pdf=pdf, ftol=8 * eps)
    # In CDF units: noise 3 eps + stop 8 eps u + rounding of 1 - exp(-kx) and of
    # the reference; measured max 11.8 eps.
    assert bool(jnp.all(jnp.abs(x - exact) * pdf(exact, k) <= 16 * eps))
    res = rootfinding._ppf_rtsafe(
        lambda x: cdf(x, k) - u[-1], lambda x: pdf(x, k), exact[-1] * 1.01,
        0.0, 40.0, atol=0.0, rtol=4 * eps, max_iter=200, ftol=8 * eps, target=u[-1],
    )
    assert bool(res.converged) and int(res.n_iter) <= 6


def test_certified_ppf_exact_support_skips_end_evaluations():
    """With exact_support the bracket comes from F(lo) = 0, F(hi) = 1: same roots
    and derivatives as the evaluated bracket, two fewer CDF calls, NaN outside."""
    calls = []

    def cdf(x, k):
        jax.debug.callback(lambda: calls.append(1))
        return jnp.sin(0.5 * jnp.pi * x) ** k

    u = jnp.asarray([1e-3, 0.3, 0.9, 1.0])
    ref = rootfinding.certified_ppf(cdf, 2.0, u, 0.0, 1.0)
    n_ref = len(calls)
    calls.clear()
    got = rootfinding.certified_ppf(cdf, 2.0, u, 0.0, 1.0, exact_support=True)
    assert bool(jnp.all(got == ref))
    assert len(calls) < n_ref
    g_ref = jax.grad(lambda k: rootfinding.certified_ppf(cdf, k, 0.3, 0.0, 1.0))(2.0)
    g_got = jax.grad(
        lambda k: rootfinding.certified_ppf(cdf, k, 0.3, 0.0, 1.0, exact_support=True)
    )(2.0)
    assert float(g_got) == float(g_ref)
    bad = rootfinding.certified_ppf(
        cdf, 2.0, jnp.asarray([-0.1, 1.1]), 0.0, 1.0, exact_support=True
    )
    assert bool(jnp.all(jnp.isnan(bad)))
