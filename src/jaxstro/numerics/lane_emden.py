r"""Differentiable Lane-Emden solver: self-gravitating isothermal and polytropic spheres.

Two branches of the same self-gravitating-sphere problem, kept as two right-hand sides
rather than one parametrized family:

+-----------+---------------------------------------+--------------------------------+
|           | isothermal (Bonnor-Ebert)             | polytropic (P = K rho^gamma)   |
+===========+=======================================+================================+
| ODE       | psi'' + (2/xi) psi' = e^{-psi}        | theta'' + (2/xi) theta' = -th^n|
| origin    | psi(0) = 0, psi'(0) = 0               | theta(0) = 1, theta'(0) = 0    |
| density   | rho = rho_c e^{-psi}                  | rho = rho_c theta^n            |
| mass      | m(xi) = xi^2 psi'                     | m(xi) = -xi^2 theta'           |
| edge      | none -- set by external pressure      | xi_1, the first zero of theta  |
+-----------+---------------------------------------+--------------------------------+

The isothermal case is the n -> infinity *singular limit* of the polytropic one, not a
large value of ``n``: under the change of variables the source term ``theta^n`` becomes
``e^{-psi}``. Evaluating ``theta^n`` at large n is both numerically hopeless and
non-differentiable in n, which is why the two live side by side here.

Numerics are borrowed, not hand-rolled: diffrax ``Tsit5`` with
``PIDController(rtol=1e-8, atol=1e-10)``, the same adaptive-ODE idiom used elsewhere in
the ecosystem (e.g. progenax's king/michie/limepy profiles). Gradients flow through the
solve and through the ``polytrope_xi1`` event root (implicit function theorem).

**Origin start.** The ODEs are singular at xi=0 (the ``2/xi`` term), so integration
starts at ``XI_0 = 1e-6`` seeded with the series expansion rather than the bare
boundary condition. For the isothermal branch, substituting
``psi = a2 xi^2 + a4 xi^4`` into the ODE gives ``6 a2 = 1`` and ``20 a4 = -a2``, i.e.

    psi(xi) = xi^2/6 - xi^4/120 + O(xi^6),      psi'(xi) = xi/3 - xi^3/30 + O(xi^5)

and the polytropic branch has the analogous ``theta = 1 - xi^2/6 + n xi^4/120``.

JAX-native and differentiable in ``n`` and in ``xi_max``; ``n_points`` and ``xi_out``
are STATIC (they size or fix the output grid).

Promoted to jaxstro from progenax's gravoturb profiles so hydrax and progenax share one
canonical implementation. See docs/plans/2026-07-24-lane-emden-promotion-design.md and
docs/provenance/registry/lane_emden.yaml.
"""

from typing import NamedTuple

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix
from jaxtyping import Array, Float

# Integration starts here rather than at the singular origin (see module docstring).
XI_0 = 1e-6

# diffrax settings -- adaptive Tsit5, matching the ecosystem's stiff-safe ODE idiom.
_RTOL = 1e-8
_ATOL = 1e-10
_DT0 = 1e-4
_MAX_STEPS = 100_000


class LaneEmdenSolution(NamedTuple):
    """Tabulated Lane-Emden solution on a dimensionless radius grid.

    Attributes:
        xi: dimensionless radius, strictly increasing, starting at ``XI_0``.
        y: ``psi`` (isothermal) or ``theta`` (polytropic).
        dy: the first derivative of ``y`` with respect to ``xi``.
        m: dimensionless enclosed mass -- ``xi^2 psi'`` or ``-xi^2 theta'``. Strictly
            increasing wherever the density is positive.
        dm: ``dm/dxi``, available in closed form from the ODE itself rather than by
            differencing. For the isothermal branch ``m = xi^2 psi'`` gives
            ``dm/dxi = 2 xi psi' + xi^2 psi''``, and substituting
            ``xi^2 psi'' = xi^2 e^{-psi} - 2 xi psi'`` collapses it to ``xi^2 e^{-psi}``
            -- which is just ``4 pi r^2 rho`` in dimensionless form, as it must be. The
            polytropic branch is ``xi^2 theta^n``. Used as the analytic Newton derivative
            in the differentiable half-mass inversion.
    """

    xi: Float[Array, " n"]
    y: Float[Array, " n"]
    dy: Float[Array, " n"]
    m: Float[Array, " n"]
    dm: Float[Array, " n"]


def _isothermal_rhs(xi, state, args):
    """``psi'' + (2/xi) psi' = e^{-psi}`` as a first-order system."""
    psi, u = state
    return jnp.array([u, jnp.exp(-psi) - 2.0 * u / xi])


def _polytropic_rhs(xi, state, args):
    """``theta'' + (2/xi) theta' = -theta^n`` as a first-order system.

    ``theta`` is floored at zero inside the power: past the first zero the polytropic
    source term is not physical, and ``theta^n`` for non-integer ``n`` would be NaN.
    Callers should terminate at ``xi_1`` (see :func:`polytrope_xi1`) rather than rely on
    the floored continuation.
    """
    (n,) = args
    theta, u = state
    positive = theta > 0.0
    theta_safe = jnp.where(positive, theta, 1.0)
    source = jnp.where(positive, theta_safe**n, 0.0)
    return jnp.array([u, -source - 2.0 * u / xi])


def _isothermal_y0():
    """Series-seeded state at ``XI_0``: ``psi = xi^2/6 - xi^4/120``."""
    xi = XI_0
    psi = xi**2 / 6.0 - xi**4 / 120.0
    dpsi = xi / 3.0 - xi**3 / 30.0
    return jnp.array([psi, dpsi])


def _polytropic_y0(n):
    """Series-seeded state at ``XI_0``: ``theta = 1 - xi^2/6 + n xi^4/120``."""
    xi = XI_0
    theta = 1.0 - xi**2 / 6.0 + n * xi**4 / 120.0
    dtheta = -xi / 3.0 + n * xi**3 / 30.0
    return jnp.array([theta, dtheta])


def _output_points(xi_max, n_points, xi_out):
    """Resolve the output grid, validating explicit points against the solve range.

    Explicit points are a *mesh specification* (static, like ``n_points``), so they are
    validated eagerly. ``xi_max`` may be traced — it is a differentiable input — so its
    bound is only checked when it is concrete.
    """
    if xi_out is None:
        return jnp.linspace(XI_0, xi_max, n_points)

    xi_out = jnp.asarray(xi_out, dtype=float)
    xi_max_arr = jnp.asarray(xi_max, dtype=xi_out.dtype)
    traced_errors = (
        jax.errors.ConcretizationTypeError,
        jax.errors.TracerArrayConversionError,
        TypeError,
    )
    try:
        lo: float | None = float(jnp.min(xi_out))
        hi: float | None = float(jnp.max(xi_out))
    except traced_errors:
        lo = hi = None
    try:
        upper: float | None = float(xi_max)
    except traced_errors:  # xi_max is traced; bound checked at runtime via eqx.error_if
        upper = None
    if (lo is not None and lo < XI_0) or (
        hi is not None and upper is not None and hi > upper * (1.0 + 1e-12)
    ):
        raise ValueError(
            f"xi_out must lie within the integration range [{XI_0}, xi_max]; got "
            f"[{lo}, {hi}]"
            + ("" if upper is None else f" against xi_max={upper}.")
            + " Saving outside the solve range would silently extrapolate."
        )
    # Repair round-off only. diffrax checks the bounds exactly, and the natural way to
    # build a refined mesh -- jnp.geomspace(a, xi_max, n) -- can land its endpoint an ULP
    # past xi_max (measured: 0.2 -> 0.20000000000000004). Genuine out-of-range input was
    # already rejected above (or below via eqx.error_if when traced under jit/grad).
    if lo is None:
        xi_out = eqx.error_if(
            xi_out,
            jnp.min(xi_out) < XI_0,
            "xi_out must lie within the integration range [XI_0, xi_max]; "
            "saving outside the solve range would silently extrapolate.",
        )
    if hi is None or upper is None:
        xi_out = eqx.error_if(
            xi_out,
            jnp.max(xi_out) > xi_max_arr * (1.0 + 1e-12),
            "xi_out must lie within the integration range [XI_0, xi_max]; "
            "saving outside the solve range would silently extrapolate.",
        )
    return jnp.clip(xi_out, XI_0, xi_max_arr)


def _solve(term, y0, xi_max, n_points, args, xi_out=None):
    """Run the shared diffrax solve and return ``(xi, y, dy)``."""
    saveat = diffrax.SaveAt(ts=_output_points(xi_max, n_points, xi_out))
    solution = diffrax.diffeqsolve(
        term,
        diffrax.Tsit5(),
        t0=XI_0,
        t1=xi_max,
        dt0=_DT0,
        y0=y0,
        args=args,
        saveat=saveat,
        stepsize_controller=diffrax.PIDController(rtol=_RTOL, atol=_ATOL),
        max_steps=_MAX_STEPS,
    )
    return solution.ts, solution.ys[:, 0], solution.ys[:, 1]


def solve_isothermal(
    xi_max: float, n_points: int = 2000, xi_out=None
) -> LaneEmdenSolution:
    r"""Solve the isothermal Lane-Emden equation for a Bonnor-Ebert sphere.

    Args:
        xi_max: dimensionless truncation radius. Unlike a polytrope this is a genuine
            physical input -- an isothermal sphere has no zero, so its edge is set by the
            confining external pressure.
        n_points: size of the output grid (STATIC; sets the ``linspace`` length).
            Ignored when ``xi_out`` is given.
        xi_out: optional explicit output points (STATIC), e.g. a geometric mesh
            refined toward the centre. The ODE is *evaluated* at these points rather
            than interpolated onto them, which matters whenever the caller differences
            the enclosed mass: ``dm = diff(m)`` amplifies interpolation error by
            ``1/dxi``. Costs nothing — the adaptive controller holds its tolerance
            regardless of the output grid.

    Returns:
        :class:`LaneEmdenSolution` with ``y = psi`` and ``m = xi^2 psi'``.
    """
    xi, psi, dpsi = _solve(
        diffrax.ODETerm(_isothermal_rhs),
        _isothermal_y0(),
        xi_max,
        n_points,
        None,
        xi_out=xi_out,
    )
    return LaneEmdenSolution(
        xi=xi, y=psi, dy=dpsi, m=xi**2 * dpsi, dm=xi**2 * jnp.exp(-psi)
    )


def solve_polytrope(
    n, xi_max: float, n_points: int = 2000, xi_out=None
) -> LaneEmdenSolution:
    r"""Solve the polytropic Lane-Emden equation of index ``n``.

    Args:
        n: polytropic index (traced/differentiable). Relates to the adiabatic index by
            ``n = 1/(gamma - 1)``.
        xi_max: upper limit of integration. For ``n < 5`` the physical solution ends at
            ``xi_1 < xi_max`` (see :func:`polytrope_xi1`); beyond that the returned
            ``theta`` is the floored continuation and is not physical.
        n_points: size of the output grid (STATIC).

    Returns:
        :class:`LaneEmdenSolution` with ``y = theta`` and ``m = -xi^2 theta'``.
    """
    n = jnp.asarray(n, dtype=float)
    xi, theta, dtheta = _solve(
        diffrax.ODETerm(_polytropic_rhs),
        _polytropic_y0(n),
        xi_max,
        n_points,
        (n,),
        xi_out=xi_out,
    )
    positive = theta > 0.0
    theta_safe = jnp.where(positive, theta, 1.0)
    return LaneEmdenSolution(
        xi=xi,
        y=theta,
        dy=dtheta,
        m=-(xi**2) * dtheta,
        dm=xi**2 * jnp.where(positive, theta_safe**n, 0.0),
    )


def polytrope_xi1(n, xi_search_max: float = 50.0) -> Float[Array, ""]:
    r"""Locate ``xi_1``, the first zero of ``theta`` -- the polytrope's outer edge.

    Uses ``diffrax.Event`` with an optimistix root finder rather than an ``argmin`` over
    a grid: the event root is differentiable in ``n`` through the implicit function
    theorem, whereas ``argmin`` has no gradient at all.

    Only defined for ``n < 5``. At ``n >= 5`` the solution is strictly positive and the
    sphere has infinite extent, so no event fires and the integration runs to
    ``xi_search_max``; callers must reject that regime.

    Args:
        n: polytropic index (traced/differentiable).
        xi_search_max: give-up radius for the search (STATIC).

    Returns:
        Scalar ``xi_1``.
    """
    n = jnp.asarray(n, dtype=float)

    def _theta_is_zero(t, y, args, **kwargs):
        return y[0]

    solution = diffrax.diffeqsolve(
        diffrax.ODETerm(_polytropic_rhs),
        diffrax.Tsit5(),
        t0=XI_0,
        t1=xi_search_max,
        dt0=_DT0,
        y0=_polytropic_y0(n),
        args=(n,),
        stepsize_controller=diffrax.PIDController(rtol=_RTOL, atol=_ATOL),
        event=diffrax.Event(
            _theta_is_zero, root_finder=optimistix.Newton(rtol=_RTOL, atol=_ATOL)
        ),
        max_steps=_MAX_STEPS,
    )
    return solution.ts[-1]
