"""Reimers (1975) and Schroeder & Cuntz (2005) mass-loss laws for cool giants.

Units: luminosity in Lsun, radius in Rsun, mass in Msun, effective temperature in
K; the rate is in Msun/yr. The inputs are the star's instantaneous surface
quantities (the current mass, not the initial mass).

Provenance (moved from startrax 2026-10-09, Anna's decision W0; the formulas and
coefficients are unchanged):

- Reimers: ``Mdot = eta * 4e-13 * L R / M``, with ``eta`` the dimensionless
  efficiency. The coefficient 4e-13 Msun/yr is the one printed in Hurley, Pols &
  Tout 2000 (MNRAS 315, 543) Eq. (106); startrax records it as
  ``VAL-H00-REIMERS-COEFFICIENT`` (verification level cross-verified).
- Schroeder & Cuntz 2005 (ApJL 630, L73) Eq. 4, the physical Reimers relation:
  ``Mdot = eta_SC * L R / M * (Teff / 4000 K)**3.5 * (1 + g_sun / (4300 g))``,
  with g the surface gravity, so ``g_sun / g = R**2 / M`` in solar units. The
  fitted normalisation is ``eta_SC = 8e-14 Msun/yr`` (the paper quotes
  8(+/-1)e-14); startrax record ``VAL-SC05-ETA`` (agent-verified). The paper
  calls the Teff band of relevance 3000-4500 K (Sect. 2), calibrated on
  globular-cluster red giants.

Neither law has a default efficiency here: the caller passes ``eta``. The
constants below are the published values, for callers that adopt them and for
cross-checks against a record.

Cranmer & Saar (2011, ApJ 741, 54; arXiv:1108.4369) "BOREAS", built from the
paper's equations (its IDL code is not used): ``cranmer_saar11_wind`` follows
Alfven-wave turbulence from the photosphere to a hot coronal wind (Sect. 3.1)
and a cold wave-pressure wind (Sect. 3.2) and sums them with Eq. 35. Inputs are
R, M, T_eff, P_rot, the photospheric density rho_* and [Fe/H]; L enters only
through T_eff. rho_* is an input because the paper takes it from AESOPUS
Rosseland opacities (its Eq. 2), a table jaxstro does not own. Units are CGS
inside; the interface is solar units, the rate is in Msun/yr.

Differentiability: Reimers and Schroeder & Cuntz are smooth in every argument for
positive inputs; ``jax.grad`` with respect to ``eta`` is exact (the rate is
linear in it). No input is clipped; a non-positive mass or radius returns
non-finite values and the caller is responsible for the domain.

``cranmer_saar11_wind`` has two scalar roots (the wave reflection coefficient of
the hot model and the Alfven Mach number at the cold critical point). Each is
solved by ``implicit_bracketed_root`` and carries the derivative of the
mathematical root (implicit function theorem) when the certificate passes; when
it does not the root, and so the rate, is NaN. Four explicit derivative
boundaries remain, all in the paper: the basal floor of f_*, the switch of the
turnover-time factor at g = g_sun, the cap F_H,TR <= F_A,TR and the cap
F_cond <= xi F_H,TR.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from jaxstro.constants import G_CGS, K_B, M_U, MSUN_G, RSUN_CM, YR_S
from jaxstro.numerics.rootfinding import (
    ImplicitRootAssumptions,
    implicit_bracketed_root,
)

#: Reimers coefficient [Msun/yr per (Lsun Rsun / Msun)], Hurley et al. 2000 Eq. (106).
REIMERS_COEFFICIENT_MSUN_PER_YR: float = 4.0e-13

#: Schroeder & Cuntz 2005 fitted normalisation eta_SC [Msun/yr] (paper: 8 +/- 1 e-14).
SC05_ETA_FIT_MSUN_PER_YR: float = 8.0e-14

#: Schroeder & Cuntz 2005, Sect. 2: Teff band of relevance of Eq. 4 [K].
SC05_TEFF_MIN_K: float = 3000.0
SC05_TEFF_MAX_K: float = 4500.0

_SC05_TEFF_NORM_K = 4000.0
_SC05_GRAVITY_DIVISOR = 4300.0


def reimers_mdot(
    luminosity: ArrayLike,
    radius: ArrayLike,
    mass: ArrayLike,
    *,
    eta: ArrayLike,
) -> Array:
    """Reimers mass-loss rate [Msun/yr]: ``eta * 4e-13 * L R / M``.

    Args:
        luminosity: L [Lsun].
        radius: R [Rsun].
        mass: current stellar mass M [Msun].
        eta: dimensionless efficiency (no default; Hurley et al. 2000 adopt 0.5).
    """
    lum = jnp.asarray(luminosity, float)
    rad = jnp.asarray(radius, float)
    mas = jnp.asarray(mass, float)
    return jnp.asarray(eta, float) * REIMERS_COEFFICIENT_MSUN_PER_YR * lum * rad / mas


def schroeder_cuntz05_mdot(
    luminosity: ArrayLike,
    radius: ArrayLike,
    mass: ArrayLike,
    teff: ArrayLike,
    *,
    eta: ArrayLike,
) -> Array:
    """Schroeder & Cuntz (2005) Eq. 4 mass-loss rate [Msun/yr].

    ``eta * L R / M * (Teff/4000 K)**3.5 * (1 + R**2 / (4300 M))``, where
    ``R**2 / M = g_sun / g`` in solar units. The band of relevance is
    ``SC05_TEFF_MIN_K <= teff <= SC05_TEFF_MAX_K``; the function does not
    enforce it, so the caller reports an extrapolation as one.

    Args:
        luminosity: L [Lsun].
        radius: R [Rsun].
        mass: current stellar mass M [Msun].
        teff: effective temperature [K].
        eta: normalisation eta_SC [Msun/yr] (no default; the paper's fit is
            ``SC05_ETA_FIT_MSUN_PER_YR``).
    """
    lum = jnp.asarray(luminosity, float)
    rad = jnp.asarray(radius, float)
    mas = jnp.asarray(mass, float)
    teff_k = jnp.asarray(teff, float)
    gsun_over_g = rad**2 / mas
    return (
        jnp.asarray(eta, float)
        * lum
        * rad
        / mas
        * (teff_k / _SC05_TEFF_NORM_K) ** 3.5
        * (1.0 + gsun_over_g / _SC05_GRAVITY_DIVISOR)
    )


# ---------------------------------------------------------------------------
# Cranmer & Saar (2011)
# ---------------------------------------------------------------------------

#: Standard-model constants, calibrated on the Sun (Sect. 5): alpha_0 of Eq. 15,
#: the flux height factor h of Eq. 28 and the exponent theta of f_TR = f_*^theta.
CS11_ALPHA_0: float = 0.5
CS11_H: float = 0.5
CS11_THETA: float = 1.0 / 3.0

#: Basal filling factor (Sect. 4) and the cap F_cond <= xi F_H,TR (Sect. 3.1).
CS11_F_BASAL: float = 1.0e-4
CS11_XI: float = 0.9

#: Exponent p of the giant turnover-time factor (g_sun/g)^p. Table 3 and Sect. 5.2
#: use 0.18 (the narrowest f_* against Ro); Sect. 4 gives 0.23 as the first estimate.
CS11_GIANT_TAU_EXPONENT: float = 0.18
CS11_GIANT_TAU_EXPONENT_SECTION4: float = 0.23

_CS11_B_OVER_BEQ = 1.13  # Eq. 6
_CS11_ROSSBY_SUN = 1.96  # Sect. 4, from Eq. 36
_CS11_LAMBDA_PERP_SUN_CM = 300.0e5  # Eq. 17
_CS11_H_SUN_CM = 139.0e5  # Eq. 17
_CS11_T_TR_K = 2.0e5  # Sect. 3.1
_CS11_C_RAD_SUN_CM_S = 14.0e5  # Eq. 30
_CS11_MIN_REFLECTION = 1.0e-9  # lower end of the reflection-coefficient bracket

#: Hydrogen atom mass 1.00782503223 u (Wang et al. 2021, AME2020), in g.
_M_H_G = 1.00782503223 * M_U
_G_SUN_CGS = G_CGS * MSUN_G / RSUN_CM**2

# Root solve: bracket width <= 1e-14 + 1e-12 |x|; the derivative certificate needs a final
# width <= 1e-9, |residual| <= 1e-10 and |slope| >= 0.5 (both residuals have slope >= 1).
_ROOT_STEPS = 100
_ROOT_ATOL = 1.0e-14
_ROOT_RTOL = 1.0e-12
_ROOT_RESIDUAL_ATOL = 1.0e-10
_ROOT_WIDTH_ATOL = 1.0e-9
_ROOT_SLOPE_FLOOR = 0.5


def cs11_mean_molecular_weight(teff: ArrayLike) -> Array:
    """Mean molecular weight of the photosphere, Eq. 3: 7/4 + tanh((3500 K - T_eff)/600 K)/2."""
    return 1.75 + 0.5 * jnp.tanh((3500.0 - jnp.asarray(teff, float)) / 600.0)


def cs11_alfven_flux(teff: ArrayLike, log_g: ArrayLike) -> Array:
    """Photospheric kink/Alfven wave energy flux F_A* [erg cm-2 s-1], Eqs. 7-10.

    Args:
        teff: effective temperature [K].
        log_g: log10 of the surface gravity [cm s-2].
    """
    teff_k = jnp.asarray(teff, float)
    g_tilde = jnp.asarray(log_g, float)
    f0 = 5.724e9 * jnp.exp(-g_tilde / 11.48)
    t0 = 1000.0 * (5.624 + 0.6002 * g_tilde)
    eps = 6.774 + 0.5057 * g_tilde
    x = teff_k / t0
    return f0 * x**eps * jnp.exp(-(x**25))


def cs11_turnover_time(teff: ArrayLike) -> Array:
    """Convective turnover time [d] of the ZAMS fit, Eq. 36 (stated range 3300-7000 K)."""
    teff_k = jnp.asarray(teff, float)
    return 314.24 * jnp.exp(-teff_k / 1952.5 - (teff_k / 6250.0) ** 18) + 0.002


def cs11_filling_factor(
    rossby: ArrayLike, *, f_basal: ArrayLike = CS11_F_BASAL
) -> Array:
    """Open-flux filling factor f_* of Eq. 38 with the basal floor, from Ro = P_rot/tau_c.

    f_min = 0.5 / [1 + (x/0.16)^2.6]^1.3 with x = Ro/Ro_sun and Ro_sun = 1.96; the
    paper replaces f_min by ``f_basal`` where it falls below it (Sect. 5.2).
    """
    x = jnp.asarray(rossby, float) / _CS11_ROSSBY_SUN
    f_min = 0.5 / (1.0 + (x / 0.16) ** 2.6) ** 1.3
    return jnp.maximum(f_min, jnp.asarray(f_basal, float))


def cs11_lambda_max(feh: ArrayLike) -> Array:
    """Maximum of the radiative loss curve [erg cm3 s-1], Eq. 21, with Z/Z_sun = 10^[Fe/H]."""
    z_ratio = 10.0 ** jnp.asarray(feh, float)
    return 1.0e-23 * (7.4 + 42.0 * z_ratio**1.13)


class CranmerSaar11Wind(NamedTuple):
    """Cranmer & Saar 2011 rates and the intermediate quantities of their Table 3."""

    mdot: Array  # Msun/yr, Eq. 35
    mdot_hot: Array  # Msun/yr, Eq. 26, before the exp(-4 M_A,TR^2) factor
    mdot_cold: Array  # Msun/yr, Sect. 3.2
    mach_a_tr: Array  # u_TR / V_A,TR, Eq. 34
    rossby: Array  # Ro = P_rot / (tau_c (g_sun/g)^p)
    f_open: Array  # f_*, Eq. 38 with the basal floor
    b_star: Array  # photospheric field B_* [G], Eq. 6
    f_h_tr: Array  # heat flux at the transition region [erg cm-2 s-1], capped at F_A,TR
    v_perp_star: Array  # photospheric wave amplitude [cm s-1], Eq. 11
    rho_tr: Array  # density at the transition region [g cm-3], Eq. 22
    reflection: Array  # wave reflection coefficient at the transition region, Eq. 16
    mach_a_crit: Array  # Alfven Mach number at the cold critical point


def _s_reflection(r: Array) -> Array:
    """alpha_TR/alpha_* of Eq. 15: sqrt(2) R (1+R) / (1+R^2)^(3/2), equal to 1 at R = 1."""
    return jnp.sqrt(2.0) * r * (1.0 + r) / (1.0 + r * r) ** 1.5


def _reflection_residual(r: Array, w0: Array) -> Array:
    """R - (1-w)/(1+w) with w = u_inf / V_A,TR = w0 s(R)^(2/7) (Eqs. 16, 22).

    V_A,TR = B_TR / sqrt(4 pi rho_TR) and rho_TR ~ s^(4/7), so V_A,TR = V_0 s^(-2/7) and
    w0 = u_inf / V_0. w increases with R on (0, 1], so the residual increases strictly
    and has one root; it is negative at 1e-9 and positive at 1 for every w0 < 336.
    """
    w = w0 * _s_reflection(r) ** (2.0 / 7.0)
    return r - (1.0 - w) / (1.0 + w)


def _critical_mach_residual(x: Array, log_c: Array) -> Array:
    """ln[M (1+M)^3 / (1+3M)] - ln C at M = exp(x): Eqs. 13 and 33 at the critical point.

    Eliminating v_perp and rho between Eq. 33, the wave-action constant of Eq. 13 and
    M_A = u_crit / V_A gives M (1+M)^3/(1+3M) = C. The left side increases strictly,
    from 0 to infinity, with slope in ln M between 1 and 4.
    """
    m = jnp.exp(x)
    return x + 3.0 * jnp.log1p(m) - jnp.log1p(3.0 * m) - log_c


def _root(residual, args, lo, hi) -> Array:
    out = implicit_bracketed_root(
        residual,
        args,
        lo,
        hi,
        assumptions=ImplicitRootAssumptions(jnp.asarray(True), jnp.asarray(True)),
        max_steps=_ROOT_STEPS,
        atol=_ROOT_ATOL,
        rtol=_ROOT_RTOL,
        derivative_residual_atol=_ROOT_RESIDUAL_ATOL,
        derivative_width_atol=_ROOT_WIDTH_ATOL,
        derivative_slope_floor=_ROOT_SLOPE_FLOOR,
    )
    return out.root


def _hot_wind(
    rad_cm,
    v_esc,
    rho_star,
    b_star,
    f_a_star,
    v_perp,
    h_star,
    f_star,
    lam_max,
    alpha0,
    h,
    theta,
):
    """Hot coronal wind of Sect. 3.1: (Mdot_hot [g/s], M_A,TR, F_H,TR, rho_TR, R)."""
    lam_perp = _CS11_LAMBDA_PERP_SUN_CM * h_star / _CS11_H_SUN_CM  # Eq. 17
    q_star = alpha0 * rho_star * v_perp**3 / lam_perp  # Eq. 14 at R = 1
    f_tr = f_star**theta
    b_tr = b_star * f_star ** (1.0 - theta)  # Eq. 19
    # Eq. 22 with alpha_TR = alpha_*: rho_0, and the Alfven speed V_0 it gives.
    rho_0 = (q_star * _M_H_G**2 / (rho_star**0.25 * lam_max)) ** (4.0 / 7.0)
    rho_0 = rho_0 * f_star ** (2.0 * (1.0 - theta) / 7.0)
    v_0 = b_tr / jnp.sqrt(4.0 * jnp.pi * rho_0)
    refl = _root(_reflection_residual, v_esc / v_0, _CS11_MIN_REFLECTION, 1.0)
    s = _s_reflection(refl)
    rho_tr = rho_0 * s ** (4.0 / 7.0)
    v_a_tr = v_0 * s ** (-2.0 / 7.0)
    # Eq. 23, then Eq. 28 with the cap F_H,TR <= F_A,TR = f_* F_A* / f_TR.
    q_tr = (s * q_star) ** (8.0 / 7.0) * (_M_H_G**2 / (rho_star**2 * lam_max)) ** (
        1.0 / 7.0
    )
    q_tr = q_tr * f_star ** (4.0 * (1.0 - theta) / 7.0)
    f_h = jnp.minimum(q_tr * rad_cm * h, f_a_star * f_star ** (1.0 - theta))
    # F_cond = c_rad P_TR (Eqs. 29-30) with P_TR = 2 rho_TR k T_TR / m_H, capped at xi F_H,TR.
    c_rad = _CS11_C_RAD_SUN_CM_S * jnp.sqrt(lam_max / cs11_lambda_max(0.0))
    p_tr = 2.0 * rho_tr * K_B * _CS11_T_TR_K / _M_H_G
    f_cond = jnp.minimum(c_rad * p_tr, CS11_XI * f_h)
    area = 4.0 * jnp.pi * rad_cm**2 * f_tr
    mdot_hot = area / v_esc**2 * (f_h - f_cond)  # Eq. 26
    mach_tr = mdot_hot / (area * rho_tr) / v_a_tr  # Eq. 34
    return mdot_hot, mach_tr, f_h, rho_tr, refl


def _cold_wind(rad_cm, gm, v_esc, rho_star, b_star, v_perp, f_star):
    """Cold wave-driven wind of Sect. 3.2: (Mdot_cold [g/s], M_A at the critical point)."""
    r_crit = rad_cm * 1.75 / (1.0 + (v_perp / v_esc) ** 2)  # Eq. 31
    u_crit = jnp.sqrt(gm / (2.0 * r_crit))  # Eq. 32
    # f = 1 at the critical point and B A = const with A = 4 pi r^2 f (Eq. 12).
    b_crit = b_star * f_star * (rad_cm / r_crit) ** 2
    c = jnp.sqrt(4.0 * jnp.pi * rho_star) * v_perp**2 / (4.0 * u_crit * b_crit)
    lo = jnp.log(jnp.minimum(c / 16.0, 1.0))
    hi = jnp.log(1.0 + 8.0 * c + (4.0 * c) ** (1.0 / 3.0))
    m_a = jnp.exp(_root(_critical_mach_residual, jnp.log(c), lo, hi))
    rho_crit = (m_a * b_crit / u_crit) ** 2 / (4.0 * jnp.pi)  # M_A = u / V_A
    return 4.0 * jnp.pi * r_crit**2 * u_crit * rho_crit, m_a


def cranmer_saar11_wind(
    radius: ArrayLike,
    mass: ArrayLike,
    teff: ArrayLike,
    prot: ArrayLike,
    rho_photosphere: ArrayLike,
    *,
    feh: ArrayLike,
    giant_tau_exponent: ArrayLike = CS11_GIANT_TAU_EXPONENT,
    alpha0: ArrayLike = CS11_ALPHA_0,
    h: ArrayLike = CS11_H,
    theta: ArrayLike = CS11_THETA,
    f_open: ArrayLike | None = None,
    mean_molecular_weight: ArrayLike | None = None,
) -> CranmerSaar11Wind:
    """Cranmer & Saar (2011) mass-loss rate of a cool star, Eq. 35, for one star.

    ``Mdot = Mdot_cold + Mdot_hot exp(-4 M_A,TR^2)``. The star is scalar; use
    ``jax.vmap`` for a sample. The rate is NaN when a root certificate fails (see the
    module docstring). Domain: stated by the paper for the main sequence to the red
    giant branch, 3300-7000 K for Eq. 36; the paper's own test stars (EV Lac, V Hya,
    89 Her) lie outside it.

    Args:
        radius: R [Rsun].
        mass: M [Msun].
        teff: effective temperature [K].
        prot: rotation period [d].
        rho_photosphere: photospheric density rho_* at tau_Ross = 2/3 [g cm-3]; the paper
            solves kappa_R rho_* H_* = 2/3 with AESOPUS opacities (Eq. 2).
        feh: [Fe/H], standing for log10(Z/Z_sun) (Sect. 2.1).
        giant_tau_exponent: p of the turnover-time factor (g_sun/g)^p, applied for
            g < g_sun only.
        alpha0, h, theta: the Sun-calibrated constants of the standard model.
        f_open: open-flux filling factor f_*; ``None`` takes it from the Rossby number
            (Eqs. 36 and 38 with the basal floor). A value replaces that closure, as
            when the paper treats f_* as a free parameter (Sect. 5.2); ``rossby`` is
            still returned from P_rot. Whether it is given is a static choice.
        mean_molecular_weight: mu of Eqs. 4 and 5; ``None`` takes the fit of Eq. 3. The
            values of the paper's Table 3 follow from mu = 1.25 at every T_eff, not from
            Eq. 3 below 4200 K (tests/validation/test_winds_cs11_table3.py); a static
            choice like ``f_open``.
    """
    rad_cm = jnp.asarray(radius, float) * RSUN_CM
    gm = G_CGS * jnp.asarray(mass, float) * MSUN_G
    teff_k = jnp.asarray(teff, float)
    rho_star = jnp.asarray(rho_photosphere, float)
    g = gm / rad_cm**2  # Eq. 1
    v_esc = jnp.sqrt(2.0 * gm / rad_cm)
    mu = (
        cs11_mean_molecular_weight(teff_k)
        if mean_molecular_weight is None
        else jnp.asarray(mean_molecular_weight, float)
    )
    h_star = K_B * teff_k / (mu * _M_H_G * g)  # Eq. 4
    b_eq = jnp.sqrt(8.0 * jnp.pi * rho_star * K_B * teff_k / (mu * _M_H_G))  # Eq. 5
    b_star = _CS11_B_OVER_BEQ * b_eq
    f_a_star = cs11_alfven_flux(teff_k, jnp.log10(g))
    v_a_star = b_star / jnp.sqrt(4.0 * jnp.pi * rho_star)
    v_perp = jnp.sqrt(f_a_star / (rho_star * v_a_star))  # Eq. 11
    tau_c = cs11_turnover_time(teff_k) * jnp.maximum(
        _G_SUN_CGS / g, 1.0
    ) ** jnp.asarray(giant_tau_exponent, float)
    rossby = jnp.asarray(prot, float) / tau_c
    f_star = (
        cs11_filling_factor(rossby) if f_open is None else jnp.asarray(f_open, float)
    )
    lam_max = cs11_lambda_max(feh)
    mdot_hot, mach_tr, f_h, rho_tr, refl = _hot_wind(
        rad_cm, v_esc, rho_star, b_star, f_a_star, v_perp, h_star, f_star, lam_max,
        jnp.asarray(alpha0, float), jnp.asarray(h, float), jnp.asarray(theta, float),
    )  # fmt: skip
    mdot_cold, mach_crit = _cold_wind(
        rad_cm, gm, v_esc, rho_star, b_star, v_perp, f_star
    )
    to_msun_yr = YR_S / MSUN_G
    total = mdot_cold + mdot_hot * jnp.exp(-4.0 * mach_tr**2)  # Eq. 35
    return CranmerSaar11Wind(
        total * to_msun_yr,
        mdot_hot * to_msun_yr,
        mdot_cold * to_msun_yr,
        mach_tr,
        rossby,
        f_star,
        b_star,
        f_h,
        v_perp,
        rho_tr,
        refl,
        mach_crit,
    )
