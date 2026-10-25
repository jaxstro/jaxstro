"""V1 for jaxstro.winds.cranmer_saar11_wind (Cranmer & Saar 2011, ApJ 741, 54, arXiv:1108.4369).

Each test checks one piece against its own equation, a limit of it, or a value the paper prints for the Sun.
Units: CGS inside the checks, solar units at the interface, rate in Msun/yr. The photospheric density of each
star is inverted from the B_* of the paper's Table 3 through Eqs. 5-6 (the paper takes it from AESOPUS
opacities, which jaxstro does not own); the star list is the Sun and three stars of Tables 2-3.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxstro.constants import G_CGS, K_B, M_U, MSUN_G, RSUN_CM
from jaxstro.winds import (
    CS11_GIANT_TAU_EXPONENT,
    CS11_THETA,
    cranmer_saar11_wind,
    cs11_alfven_flux,
    cs11_filling_factor,
    cs11_lambda_max,
    cs11_mean_molecular_weight,
    cs11_turnover_time,
)

M_H = 1.00782503223 * M_U

# name: (R/Rsun, M/Msun, T_eff/K, P_rot/d, [Fe/H], B_* of Table 3 / G)
STARS = {
    "Sun": (1.0, 1.0, 5770.0, 25.3, 0.0, 1513.05),
    "alpha Boo": (23.0, 1.10, 4290.0, 447.0, -0.53, 411.54),
    "61 Cyg A": (0.665, 0.69, 4425.0, 35.4, -0.193, 2145.92),
    "HD 119516": (8.60, 0.626, 5440.0, 39.8, -2.50, 483.08),
}


def _rho_star(teff, b_star):
    """rho_* from B_* = 1.13 sqrt(8 pi rho_* k T / (mu m_H)) (Eqs. 5-6)."""
    mu = float(cs11_mean_molecular_weight(teff))
    return (b_star / 1.13) ** 2 * mu * M_H / (8.0 * math.pi * K_B * teff)


def _inputs():
    cols = list(zip(*STARS.values()))
    radius, mass, teff, prot, feh, b_star = (np.array(c) for c in cols)
    rho = np.array([_rho_star(t, b) for t, b in zip(teff, b_star)])
    return radius, mass, teff, prot, rho, feh


def _wind(radius, mass, teff, prot, rho, feh):
    return cranmer_saar11_wind(radius, mass, teff, prot, rho, feh=feh)


_wind_batch = jax.jit(jax.vmap(_wind))


def _log_mdot(x):
    """x = (R, M, T_eff, P_rot, rho_*, [Fe/H]) of one star."""
    return jnp.log(_wind(*x).mdot)


_jac_batch = jax.jit(jax.vmap(jax.jacfwd(_log_mdot)))
_log_mdot_batch = jax.jit(jax.vmap(_log_mdot))


@pytest.fixture(scope="module")
def stars():
    radius, mass, teff, prot, rho, feh = _inputs()
    out = _wind_batch(radius, mass, teff, prot, rho, feh)
    return (
        dict(zip(STARS, range(len(STARS)))),
        out,
        (radius, mass, teff, prot, rho, feh),
    )


def test_solar_values_the_paper_prints():
    """A wrong coefficient in Eqs. 3, 7-10, 17, 36 or 38, checked on the Sun.

    The paper gives F_A* = 1.5e8 erg cm-2 s-1 and v_perp* = 0.28 km/s (Sect. 3.1, from Cranmer et al.
    2007), Ro_sun = 1.96 (Sect. 4) and, in Table 3, Ro = 1.960 and log f_min = -2.996 for P_rot =
    25.3 d, T_eff = 5770 K. Bounds are half a unit of the last printed digit.
    """
    g_sun = G_CGS * MSUN_G / RSUN_CM**2
    f_a = float(cs11_alfven_flux(5770.0, math.log10(g_sun)))
    assert abs(f_a - 1.5e8) <= 0.05e8, f_a
    ro = 25.3 / float(cs11_turnover_time(5770.0))
    assert abs(ro - 1.960) <= 0.0005, ro
    assert abs(math.log10(float(cs11_filling_factor(ro))) - (-2.996)) <= 0.0005


def test_filling_factor_limits_and_the_basal_floor():
    """A wrong exponent or constant in Eq. 38, or a floor applied as a sum instead of a maximum.

    f_min(Ro -> 0) = 0.5 exactly; at large Ro the log-slope is -2.6 x 1.3 = -3.38 (the paper quotes
    Ro^-3.4); once f_min < 1e-4 the factor is exactly the basal value.
    """
    assert float(cs11_filling_factor(1.0e-6)) == pytest.approx(0.5, rel=1e-12)
    ro = np.array([1.0e2, 1.0e3])
    f = np.asarray(cs11_filling_factor(ro, f_basal=0.0))
    slope = np.log(f[1] / f[0]) / np.log(ro[1] / ro[0])
    assert slope == pytest.approx(-3.38, abs=2e-3)
    assert float(cs11_filling_factor(30.0)) == 1.0e-4


def test_lambda_max_solar_value_and_metal_scaling():
    """A wrong constant in Eq. 21: Lambda_max(Z_sun) = 49.4e-23 and the Z^1.13 growth of its 42 term."""
    assert float(cs11_lambda_max(0.0)) == pytest.approx(49.4e-23, rel=1e-12)
    # [Fe/H] = 1: 7.4 + 42 x 10^1.13 in units of 1e-23.
    assert float(cs11_lambda_max(1.0)) == pytest.approx(
        (7.4 + 42.0 * 10.0**1.13) * 1e-23, rel=1e-12
    )


def test_giant_turnover_factor_acts_only_below_solar_gravity(stars):
    """The (g_sun/g)^p factor applied to dwarfs, or dropped for giants (Sect. 4).

    Ro of a star with g > g_sun is P_rot / tau_c(T_eff); below g_sun it is divided by
    (g_sun/g)^p with p = CS11_GIANT_TAU_EXPONENT.
    """
    idx, out, (radius, mass, teff, prot, _, _) = stars
    g = G_CGS * mass * MSUN_G / (radius * RSUN_CM) ** 2
    g_sun = G_CGS * MSUN_G / RSUN_CM**2
    tau = np.asarray(cs11_turnover_time(teff))
    factor = np.maximum(g_sun / g, 1.0) ** CS11_GIANT_TAU_EXPONENT
    assert np.asarray(out.rossby) == pytest.approx(prot / (tau * factor), rel=1e-12)
    assert factor[idx["61 Cyg A"]] == 1.0 and factor[idx["alpha Boo"]] > 3.0


def test_hot_model_roots_satisfy_eqs_16_20_23(stars):
    """A wrong reflection root, or Eqs. 22 and 23 and the cooling balance of Eq. 20 not mutually consistent.

    Substituting the returned R and rho_TR back: R = (V_A - u_inf)/(V_A + u_inf) with V_A = B_TR /
    sqrt(4 pi rho_TR), B_TR = B_* f_*^(1-theta) (Eqs. 16, 19); and, where the cap F_H,TR <= F_A,TR is not
    active, Q_TR = F_H,TR/(R_* h) = rho_TR^2 Lambda_max / m_H^2 (Eq. 20). Eq. 23 enters the code and Eq. 20
    the check, so the identity holds only if Eqs. 22 and 23 are consistent.
    """
    _, out, (radius, mass, teff, _, _, feh) = stars
    theta = CS11_THETA
    gm = G_CGS * mass * MSUN_G
    f_open = np.asarray(out.f_open)
    b_tr = np.asarray(out.b_star) * f_open ** (1.0 - theta)
    v_a = b_tr / np.sqrt(4.0 * np.pi * np.asarray(out.rho_tr))
    v_esc = np.sqrt(2.0 * gm / (radius * RSUN_CM))
    refl = (v_a - v_esc) / (v_a + v_esc)
    assert np.asarray(out.reflection) == pytest.approx(refl, abs=1e-10)
    log_g = np.log10(gm / (radius * RSUN_CM) ** 2)
    f_a_tr = np.asarray(cs11_alfven_flux(teff, log_g)) * f_open ** (1.0 - theta)
    f_h = np.asarray(out.f_h_tr)
    capped = f_h >= f_a_tr * (1.0 - 1e-12)
    q_cool = np.asarray(out.rho_tr) ** 2 * np.asarray(cs11_lambda_max(feh)) / M_H**2
    q_tr = f_h / (radius * RSUN_CM * 0.5)
    assert q_tr[~capped] == pytest.approx(q_cool[~capped], rel=1e-9)
    assert np.all(q_tr[capped] <= q_cool[capped] * (1.0 + 1e-9))
    assert not np.all(capped), "at least the Sun is uncapped, so Eq. 20 is exercised"


def test_cold_critical_point_conserves_wave_action(stars):
    """An error in the reduction of Eqs. 13, 31-33 to the scalar equation for M_A at the critical point.

    Rebuild the critical point from the returned M_A without the reduction: u_crit from Eqs. 31-32,
    V_A = u/M_A, rho from V_A = B_crit/sqrt(4 pi rho), v_perp from Eq. 33; then the wave action of Eq. 13,
    rho v_perp^2 V_A (1+M_A)^2 A with A = 4 pi r^2 f, equals its photospheric value rho_* v_perp*^2 V_A*
    4 pi R_*^2 f_*.
    """
    _, out, (radius, mass, _, _, rho_star, _) = stars
    rad = radius * RSUN_CM
    gm = G_CGS * mass * MSUN_G
    v_perp_s = np.asarray(out.v_perp_star)
    r_c = rad * 1.75 / (1.0 + (v_perp_s / np.sqrt(2.0 * gm / rad)) ** 2)
    u_c = np.sqrt(gm / (2.0 * r_c))
    m_a = np.asarray(out.mach_a_crit)
    v_a_c = u_c / m_a
    b_c = np.asarray(out.b_star) * np.asarray(out.f_open) * (rad / r_c) ** 2
    rho_c = (b_c / v_a_c) ** 2 / (4.0 * np.pi)
    v_perp_c = np.sqrt(4.0 * u_c**2 * (1.0 + m_a) / (1.0 + 3.0 * m_a))  # Eq. 33
    action_c = rho_c * v_perp_c**2 * v_a_c * (1.0 + m_a) ** 2 * 4.0 * np.pi * r_c**2
    v_a_s = np.asarray(out.b_star) / np.sqrt(4.0 * np.pi * rho_star)
    action_s = (
        rho_star * v_perp_s**2 * v_a_s * 4.0 * np.pi * rad**2 * np.asarray(out.f_open)
    )
    assert action_c == pytest.approx(action_s, rel=1e-9)
    mdot_c = 4.0 * np.pi * r_c**2 * u_c * rho_c * (3.15576e7 / MSUN_G)
    assert np.asarray(out.mdot_cold) == pytest.approx(mdot_c, rel=1e-9)


def test_solar_hot_wind_matches_the_papers_solar_calibration(stars):
    """A wrong power or factor in Eqs. 22-28 on the Sun, the paper's calibration star.

    Sect. 3.1 gives, for f_* = 0.001, alpha_0 = 0.5, theta = 1/3, h = 0.5: rho_TR ~ 5e-16 g cm-3,
    Q_TR ~ 4e-5 erg cm-3 s-1 and Mdot ~ 3.5e-14 Msun/yr. The paper's f_* here is 0.001 and the code's
    1.009e-3 (Ro = 1.960 from Eq. 38), a 0.9 % difference. The printed numbers carry one digit (two for
    Mdot, which is Q_TR times fixed factors and so inherits Q_TR's half-digit, +/-12.5 %).
    """
    idx, out, (radius, *_rest) = stars
    i = idx["Sun"]
    assert abs(float(out.rho_tr[i]) - 5.0e-16) <= 0.5e-16
    q_tr = float(out.f_h_tr[i]) / (RSUN_CM * 0.5)
    assert abs(q_tr - 4.0e-5) <= 0.5e-5
    assert abs(float(out.mdot_hot[i]) / 3.5e-14 - 1.0) <= 0.125


def test_ad_matches_central_differences_of_the_certified_roots(stars):
    """A tangent that differentiates the root solver's iterations instead of the root (implicit function theorem).

    d ln Mdot / d ln x for x = (R, M, T_eff, P_rot, rho_*) by forward-mode AD through both roots against
    central differences of the rate at x (1 +/- 1e-5). The Sun row is moved to R = 1.05 Rsun: the Sun sits
    exactly on the g = g_sun switch of the turnover-time factor, where AD returns the mean of the two
    one-sided slopes and the central difference differs from it by a term linear in the step. Away from the
    switches the difference is quadratic in the step: 1.6e-5 at 1e-4, 1.6e-7 at 1e-5, root-width noise
    (5e-8 at 1e-5) below that. The giant's basal floor makes d/dP_rot exactly 0 for alpha Boo in both. The bound
    is 1e-6. [Fe/H] is not differentiated.
    """
    _, _, x = stars
    xs = np.stack(x, axis=-1)
    xs[0, 0] = 1.05
    jac = np.asarray(_jac_batch(xs))[:, :5] * xs[:, :5]  # d ln mdot / d ln x
    eps = 1.0e-5
    fd = np.zeros_like(jac)
    for k in range(5):
        up, dn = xs.copy(), xs.copy()
        up[:, k] *= 1.0 + eps
        dn[:, k] *= 1.0 - eps
        fd[:, k] = (
            np.asarray(_log_mdot_batch(up)) - np.asarray(_log_mdot_batch(dn))
        ) / (math.log1p(eps) - math.log1p(-eps))
    assert jac == pytest.approx(fd, abs=1e-6)


def test_unbracketed_reflection_root_gives_nan_not_a_wrong_rate():
    """A finite rate returned when the hot-model root is not bracketed (V_esc / V_0 above 336).

    A 1e4 Msun, 1e-3 Rsun star has V_esc ~ 6e9 cm/s against a V_A,TR of order 1e7; the root is outside
    [1e-9, 1] and the certificate must fail closed.
    """
    rho = _rho_star(5770.0, 1513.05)
    out = jax.jit(
        lambda: cranmer_saar11_wind(1.0e-3, 1.0e4, 5770.0, 25.3, rho, feh=0.0)
    )()
    assert bool(jnp.isnan(out.mdot))
