import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import pytest  # noqa: E402

from jaxstro.numerics import (  # noqa: E402
    KEPLER_STATUS_CONVERGED,
    KEPLER_STATUS_INVALID_INPUT,
    KEPLER_STATUS_MAX_STEPS,
    KEPLER_STATUS_NONFINITE_ITERATION,
    KEPLER_STATUS_SINGULAR_RADIUS,
    UniversalKeplerResult,
    universal_kepler_step,
)
from jaxstro.numerics.kepler import (  # noqa: E402
    _stumpff_pair,
    _stumpff_series,
    _terminal_status,
)


def test_kepler_statuses_are_exhaustive_and_distinct() -> None:
    statuses = {
        KEPLER_STATUS_CONVERGED,
        KEPLER_STATUS_INVALID_INPUT,
        KEPLER_STATUS_NONFINITE_ITERATION,
        KEPLER_STATUS_SINGULAR_RADIUS,
        KEPLER_STATUS_MAX_STEPS,
    }
    assert len(statuses) == 5
    assert UniversalKeplerResult._fields == (
        "position",
        "velocity",
        "universal_anomaly",
        "residual",
        "iterations",
        "status",
        "valid",
    )


@pytest.mark.parametrize(
    ("z", "expected_c", "expected_s"),
    [
        (0.0, 0.5, 1.0 / 6.0),
        (1.0e-16, 0.5, 1.0 / 6.0),
        (-1.0e-16, 0.5, 1.0 / 6.0),
    ],
)
def test_stumpff_limits_are_finite(
    z: float,
    expected_c: float,
    expected_s: float,
) -> None:
    actual_c, actual_s = _stumpff_pair(jnp.asarray(z))
    assert float(actual_c) == pytest.approx(expected_c, abs=1.0e-15)
    assert float(actual_s) == pytest.approx(expected_s, abs=1.0e-15)


def _outer_stumpff_pair(z: jax.Array) -> tuple[jax.Array, jax.Array]:
    root = jnp.sqrt(jnp.abs(z))
    positive = (
        (1.0 - jnp.cos(root)) / z,
        (root - jnp.sin(root)) / root**3,
    )
    negative = (
        (jnp.cosh(root) - 1.0) / (-z),
        (jnp.sinh(root) - root) / root**3,
    )
    return jax.tree.map(
        lambda pos, neg: jnp.where(z > 0.0, pos, neg), positive, negative
    )


@pytest.mark.parametrize("boundary", [1.0, -1.0])
@pytest.mark.parametrize("component", [0, 1])
def test_stumpff_series_matches_outer_value_and_derivative(
    boundary: float,
    component: int,
) -> None:
    z = jnp.asarray(boundary)
    series_value = _stumpff_series(z)[component]
    outer_value = _outer_stumpff_pair(z)[component]
    series_derivative = jax.grad(lambda x: _stumpff_series(x)[component])(z)
    outer_derivative = jax.grad(lambda x: _outer_stumpff_pair(x)[component])(z)

    assert float(series_value) == pytest.approx(float(outer_value), abs=1.0e-12)
    assert float(series_derivative) == pytest.approx(
        float(outer_derivative), abs=1.0e-9
    )


def test_universal_kepler_closes_one_circular_period() -> None:
    r0 = jnp.array([1.0, 0.0, 0.0])
    v0 = jnp.array([0.0, 1.0, 0.0])

    result = universal_kepler_step(
        r0,
        v0,
        jnp.array(1.0),
        jnp.array(2.0 * jnp.pi),
    )

    assert bool(result.valid)
    assert int(result.status) == KEPLER_STATUS_CONVERGED
    assert jnp.allclose(result.position, r0, rtol=0.0, atol=1.0e-11)
    assert jnp.allclose(result.velocity, v0, rtol=0.0, atol=1.0e-11)
    assert abs(float(result.residual)) <= 1.0e-12


@pytest.mark.parametrize("mu", [0.0, -1.0, jnp.nan])
def test_universal_kepler_invalid_mu_returns_original_state(mu: float) -> None:
    r0 = jnp.array([1.0, 0.0, 0.0])
    v0 = jnp.array([0.0, 1.0, 0.0])

    result = universal_kepler_step(r0, v0, jnp.asarray(mu), jnp.array(0.1))

    assert not bool(result.valid)
    assert int(result.status) == KEPLER_STATUS_INVALID_INPUT
    assert jnp.array_equal(result.position, r0)
    assert jnp.array_equal(result.velocity, v0)


def _invariant_errors(
    r0: jax.Array,
    v0: jax.Array,
    r1: jax.Array,
    v1: jax.Array,
    mu: float = 1.0,
) -> tuple[float, float]:
    energy_0 = 0.5 * jnp.dot(v0, v0) - mu / jnp.linalg.norm(r0)
    energy_1 = 0.5 * jnp.dot(v1, v1) - mu / jnp.linalg.norm(r1)
    energy_scale = jnp.maximum(jnp.abs(energy_0), mu / jnp.linalg.norm(r0))
    angular_0 = jnp.cross(r0, v0)
    angular_1 = jnp.cross(r1, v1)
    angular_scale = jnp.maximum(jnp.linalg.norm(angular_0), 1.0e-15)
    return (
        float(jnp.abs(energy_1 - energy_0) / energy_scale),
        float(jnp.linalg.norm(angular_1 - angular_0) / angular_scale),
    )


def _reverse_state_error(
    r0: jax.Array,
    v0: jax.Array,
    r1: jax.Array,
    v1: jax.Array,
    dt: float,
) -> float:
    reverse = universal_kepler_step(r1, v1, jnp.array(1.0), jnp.asarray(-dt))
    assert bool(reverse.valid)
    position_error = jnp.linalg.norm(reverse.position - r0) / jnp.linalg.norm(r0)
    velocity_scale = jnp.maximum(jnp.linalg.norm(v0), 1.0)
    velocity_error = jnp.linalg.norm(reverse.velocity - v0) / velocity_scale
    return float(jnp.maximum(position_error, velocity_error))


def test_universal_kepler_closes_eccentric_ellipse() -> None:
    eccentricity = 0.6
    r0 = jnp.array([1.0 - eccentricity, 0.0, 0.0])
    v0 = jnp.array([0.0, jnp.sqrt((1.0 + eccentricity) / (1.0 - eccentricity)), 0.0])

    result = universal_kepler_step(r0, v0, jnp.array(1.0), jnp.array(2.0 * jnp.pi))

    assert bool(result.valid)
    assert jnp.allclose(result.position, r0, rtol=0.0, atol=1.0e-11)
    assert jnp.allclose(result.velocity, v0, rtol=0.0, atol=1.0e-11)
    assert abs(float(result.residual)) <= 1.0e-12


def test_universal_kepler_reduces_high_eccentricity_elliptic_periods() -> None:
    """A long elliptic span must not consume Newton iterations on full revolutions."""

    eccentricity = 0.9674073088129677
    eccentric_anomaly = 2.945243112740431
    root = jnp.sqrt(1.0 - eccentricity**2)
    position = jnp.array(
        [
            jnp.cos(eccentric_anomaly) - eccentricity,
            root * jnp.sin(eccentric_anomaly),
            0.0,
        ]
    )
    velocity = jnp.array(
        [
            -jnp.sin(eccentric_anomaly)
            / (1.0 - eccentricity * jnp.cos(eccentric_anomaly)),
            root
            * jnp.cos(eccentric_anomaly)
            / (1.0 - eccentricity * jnp.cos(eccentric_anomaly)),
            0.0,
        ]
    )
    physical_span = 1.5326297078617077 * 2.0 * jnp.pi
    result = universal_kepler_step(
        position,
        velocity,
        jnp.array(1.0),
        physical_span,
        max_steps=24,
    )
    reduced = universal_kepler_step(
        position,
        velocity,
        jnp.array(1.0),
        physical_span - 2.0 * 2.0 * jnp.pi,
        max_steps=24,
    )

    assert bool(result.valid)
    assert bool(reduced.valid)
    assert int(result.iterations) <= 24
    assert abs(float(result.residual)) <= 1.0e-12
    assert jnp.allclose(result.position, reduced.position, rtol=0.0, atol=2.0e-12)
    assert jnp.allclose(result.velocity, reduced.velocity, rtol=0.0, atol=2.0e-12)


def test_universal_kepler_safeguards_the_measured_high_eccentricity_c6_state() -> None:
    """A valid principal-period elliptic root must not fail from Newton's basin."""

    position = jnp.array(
        [-0.00042334855727825527, 0.00026507012466628344, -0.00015288078263919758]
    )
    velocity = jnp.array([-1.5658384271531207, -0.3079699761582919, -1.477716290587468])
    gravitational_parameter = jnp.array(0.03688718844216691)
    physical_span = jnp.array(-0.00022273080331458925)

    result = universal_kepler_step(
        position,
        velocity,
        gravitational_parameter,
        physical_span,
    )

    assert bool(result.valid)
    assert abs(float(result.residual)) <= 1.0e-12


def test_universal_kepler_safeguards_the_late_c6_phase() -> None:
    """The elliptic safeguard brackets roots from arbitrary initial anomaly."""

    position = jnp.array(
        [-0.00017649377360673402, 4.849373129617307e-05, -0.00010764558873455066]
    )
    velocity = jnp.array([11.994174801287707, -6.38593588293568, 5.127192500252846])
    result = universal_kepler_step(
        position,
        velocity,
        jnp.array(0.03688718844216691),
        jnp.array(0.00019389842628891388),
    )

    assert bool(result.valid)
    assert abs(float(result.residual)) <= 1.0e-12


def test_universal_kepler_preserves_hyperbolic_invariants_and_reverses() -> None:
    r0 = jnp.array([1.0, 0.0, 0.0])
    v0 = jnp.array([0.0, 1.6, 0.0])
    dt = 0.75

    result = universal_kepler_step(r0, v0, jnp.array(1.0), jnp.asarray(dt))

    assert bool(result.valid)
    energy_error, angular_error = _invariant_errors(
        r0,
        v0,
        result.position,
        result.velocity,
    )
    assert energy_error <= 1.0e-11
    assert angular_error <= 1.0e-11
    assert abs(float(result.residual)) <= 1.0e-12
    assert _reverse_state_error(r0, v0, result.position, result.velocity, dt) <= 1.0e-11


@pytest.mark.parametrize("energy_sign", [-1.0, 1.0])
def test_universal_kepler_handles_near_parabolic_limits(energy_sign: float) -> None:
    r0 = jnp.array([1.0, 0.0, 0.0])
    v0 = jnp.array([0.0, jnp.sqrt(2.0) * (1.0 + energy_sign * 1.0e-8), 0.0])

    result = universal_kepler_step(r0, v0, jnp.array(1.0), jnp.array(0.2))

    assert bool(result.valid)
    energy_error, angular_error = _invariant_errors(
        r0,
        v0,
        result.position,
        result.velocity,
    )
    assert energy_error <= 1.0e-11
    assert angular_error <= 1.0e-11
    assert abs(float(result.residual)) <= 1.0e-12


def test_universal_kepler_is_scale_equivalent() -> None:
    r0 = jnp.array([1.0, 0.0, 0.0])
    v0 = jnp.array([0.0, 1.6, 0.0])
    base = universal_kepler_step(r0, v0, jnp.array(1.0), jnp.array(0.75))
    length_scale = 17.0
    time_scale = 5.0
    scaled = universal_kepler_step(
        length_scale * r0,
        length_scale / time_scale * v0,
        jnp.array(length_scale**3 / time_scale**2),
        jnp.array(time_scale * 0.75),
    )

    assert bool(base.valid) and bool(scaled.valid)
    assert jnp.allclose(
        scaled.position / length_scale,
        base.position,
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    assert jnp.allclose(
        scaled.velocity / (length_scale / time_scale),
        base.velocity,
        rtol=1.0e-12,
        atol=1.0e-12,
    )


def test_universal_kepler_exhausted_budget_returns_original_state() -> None:
    r0 = jnp.array([1.0, 0.0, 0.0])
    v0 = jnp.array([0.0, 1.6, 0.0])

    result = universal_kepler_step(
        r0,
        v0,
        jnp.array(1.0),
        jnp.array(0.75),
        max_steps=0,
    )

    assert not bool(result.valid)
    assert int(result.status) == KEPLER_STATUS_MAX_STEPS
    assert jnp.array_equal(result.position, r0)
    assert jnp.array_equal(result.velocity, v0)


@pytest.mark.parametrize(
    ("r0", "v0", "mu", "dt"),
    [
        (jnp.zeros(3), jnp.array([0.0, 1.0, 0.0]), 1.0, 0.1),
        (jnp.array([1.0, 0.0, 0.0]), jnp.array([0.0, 1.0, 0.0]), 1.0, jnp.nan),
    ],
)
def test_universal_kepler_rejects_other_invalid_inputs(
    r0: jax.Array,
    v0: jax.Array,
    mu: float,
    dt: float,
) -> None:
    result = universal_kepler_step(r0, v0, jnp.asarray(mu), jnp.asarray(dt))
    assert not bool(result.valid)
    assert int(result.status) == KEPLER_STATUS_INVALID_INPUT
    assert jnp.array_equal(result.position, r0, equal_nan=True)
    assert jnp.array_equal(result.velocity, v0, equal_nan=True)


def test_universal_kepler_types_nonfinite_iteration() -> None:
    r0 = jnp.array([1.0, 0.0, 0.0])
    v0 = jnp.array([0.0, 2.0, 0.0])

    result = universal_kepler_step(r0, v0, jnp.array(1.0), jnp.array(1.0e308))

    assert not bool(result.valid)
    assert int(result.status) == KEPLER_STATUS_NONFINITE_ITERATION
    assert jnp.array_equal(result.position, r0)
    assert jnp.array_equal(result.velocity, v0)


def test_universal_kepler_fails_closed_when_radial_collision_root_is_unresolved() -> (
    None
):
    r0 = jnp.array([1.0, 0.0, 0.0])
    v0 = jnp.zeros(3)
    free_fall_collision_time = jnp.pi / (2.0 * jnp.sqrt(2.0))

    result = universal_kepler_step(
        r0,
        v0,
        jnp.array(1.0),
        free_fall_collision_time,
    )

    assert not bool(result.valid)
    assert int(result.status) == KEPLER_STATUS_MAX_STEPS
    assert jnp.array_equal(result.position, r0)
    assert jnp.array_equal(result.velocity, v0)


def test_terminal_status_types_positive_singular_radius_evidence() -> None:
    status = _terminal_status(
        input_valid=jnp.asarray(True),
        finite=jnp.asarray(True),
        singular=jnp.asarray(True),
        converged=jnp.asarray(False),
    )
    assert int(status) == KEPLER_STATUS_SINGULAR_RADIUS


def test_universal_kepler_jit_matches_eager_status_and_state() -> None:
    r0 = jnp.array([1.0, 0.0, 0.0])
    v0 = jnp.array([0.0, 1.6, 0.0])
    eager = universal_kepler_step(r0, v0, jnp.array(1.0), jnp.array(0.75))

    compiled = jax.jit(universal_kepler_step)(
        r0,
        v0,
        jnp.array(1.0),
        jnp.array(0.75),
    )

    assert int(compiled.status) == int(eager.status)
    assert int(compiled.iterations) == int(eager.iterations)
    assert jnp.allclose(compiled.position, eager.position, rtol=0.0, atol=1.0e-13)
    assert jnp.allclose(compiled.velocity, eager.velocity, rtol=0.0, atol=1.0e-13)


def test_universal_kepler_vmap_matches_scalar_lanes() -> None:
    positions = jnp.array([[1.0, 0.0, 0.0], [0.4, 0.0, 0.0]])
    velocities = jnp.array([[0.0, 1.6, 0.0], [0.0, 2.0, 0.0]])
    mus = jnp.ones(2)
    dts = jnp.array([0.75, 0.4])

    batched = jax.vmap(universal_kepler_step)(positions, velocities, mus, dts)
    scalar = [
        universal_kepler_step(positions[i], velocities[i], mus[i], dts[i])
        for i in range(2)
    ]

    assert jnp.array_equal(
        batched.status,
        jnp.stack([result.status for result in scalar]),
    )
    assert jnp.array_equal(
        batched.iterations,
        jnp.stack([result.iterations for result in scalar]),
    )
    assert jnp.allclose(
        batched.position,
        jnp.stack([result.position for result in scalar]),
        rtol=0.0,
        atol=1.0e-13,
    )
    assert jnp.allclose(
        batched.velocity,
        jnp.stack([result.velocity for result in scalar]),
        rtol=0.0,
        atol=1.0e-13,
    )


def _hyperbolic_radius_after(r0, v0, mu: float, dt: float) -> float:
    """|r(dt)| from the hyperbolic Kepler equation e sinh F - F = M, solved by
    mpmath at 50 digits from the float64 state: independent of the universal
    variable and of its Stumpff functions."""

    import mpmath

    with mpmath.workdps(50):
        r = [mpmath.mpf(float(x)) for x in r0]
        v = [mpmath.mpf(float(x)) for x in v0]
        mu_ = mpmath.mpf(mu)
        radius = mpmath.sqrt(sum(x * x for x in r))
        radial = sum(x * y for x, y in zip(r, v))
        a = mu_ / (sum(x * x for x in v) - 2 * mu_ / radius)
        e_sinh, e_cosh = radial / mpmath.sqrt(mu_ * a), 1 + radius / a
        e = mpmath.sqrt(e_cosh**2 - e_sinh**2)
        anomaly = mpmath.asinh(e_sinh / e)
        mean = e * mpmath.sinh(anomaly) - anomaly + mpmath.sqrt(mu_ / a**3) * dt
        F = mpmath.findroot(
            lambda x: e * mpmath.sinh(x) - x - mean, mpmath.asinh(mean / e)
        )
        return float(a * (e * mpmath.cosh(F) - 1))


# (radial speed, tangential speed, span) at r = mu = 1, from the 27 pairs of
# gravax's 256-star cluster that failed on 2026-11-30 (E r / mu = 15 to 2e4).
_HEAD_ON_FLYBYS = [
    (-5.68, 0.34, 1.545e-2),
    (-7.36, 0.34, 1.035e-3),
    (-20.84, 0.53, 1.556e-3),
    (-197.5, 12.8, 3.255e-4),
]


@pytest.mark.parametrize(("radial", "tangential", "dt"), _HEAD_ON_FLYBYS)
def test_universal_kepler_converges_on_short_head_on_hyperbolic_spans(
    radial: float, tangential: float, dt: float
) -> None:
    """Catches the hyperbolic long-time start used on a short span: a fast,
    nearly head-on flyby over a span short against its approach time.  The
    asymptotic guess left a time-of-flight residual of up to 5.8e3 and the
    solve exhausted the default 12 Newton steps (gravax, 2026-11-30).  The
    separation after the span is checked against the hyperbolic Kepler
    equation at 50 digits."""

    r0 = jnp.array([1.0, 0.0, 0.0])
    v0 = jnp.array([radial, tangential, 0.0])

    result = universal_kepler_step(r0, v0, jnp.array(1.0), jnp.asarray(dt))

    assert bool(result.valid), int(result.status)
    assert int(result.iterations) <= 8
    expected = _hyperbolic_radius_after(r0, v0, 1.0, dt)
    actual = float(jnp.linalg.norm(result.position))
    assert actual == pytest.approx(expected, rel=1.0e-12)
