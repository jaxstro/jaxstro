"""V2 for Schroeder & Cuntz 2005 Eq. 4 (jaxstro.winds.schroeder_cuntz05_mdot) against the predicted
rates of Schroeder & Cuntz 2007 (arXiv:astro-ph/0702172v1) Table 8, from the L, T_eff, R, M of Table 7.

Reference: tests/validation/data/winds/sc07_tables_7_8.json (scripts/build_winds_fixtures.py). Table 7
prints log10 L to 0.01 dex, T_eff and R to integers (R and M of alpha Sco, alpha Ori to integers) and M
to 0.01 Msun; Table 8 prints log10 Mdot to 0.01 dex.

Tolerance (Anna, 2026-10-24, per-star printed-digit envelope): the comparison passes when
|dlog10 Mdot| <= 0.005 dex (the printed digit of Table 8) + sum_i |d log10 Mdot / d x_i| h_i, with h_i the
half unit of the last printed digit of input x_i, for x = (log10 L, R, M, T_eff). The derivatives are those of
the law itself (jax.jacfwd). A residual above the envelope would be unexplained.

Not attributed by this comparison: SC07 Sect. 1.3 propagates input uncertainties with 50 Gaussian draws
per case (the printed +/- values); whether Table 8 lists the central evaluation or the mean of the draws is
not stated. Every residual below is inside the printed-digit envelope, so no draw-noise term is needed.
"""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxstro.winds import reimers_mdot, schroeder_cuntz05_mdot

DATA = Path(__file__).resolve().parent / "data" / "winds" / "sc07_tables_7_8.json"
ETA_SC05 = 8.0e-14  # SC07 Eq. 1
ETA_R75 = 0.5  # SC07 Table 8 note: eta_R = 2e-13 Msun/yr = 0.5 x the 4e-13 Reimers coefficient


def _half_ulp(printed):
    """Half unit of the last printed digit of a decimal string."""
    decimals = len(printed.split(".")[1]) if "." in printed else 0
    return 0.5 * 10.0**-decimals


def _values(table, key):
    return np.array([float(s) for s in table[key]])


def _half(table, key):
    return np.array([_half_ulp(s) for s in table[key]])


@jax.jit
def _sc05_log10(log_l, radius, mass, teff, eta):
    """log10 Mdot and its derivatives with respect to (log10 L, R, M, T_eff), one value per star."""

    def f(x):
        return jnp.log10(
            schroeder_cuntz05_mdot(10.0 ** x[0], x[1], x[2], x[3], eta=eta)
        )

    x = jnp.stack([log_l, radius, mass, teff], axis=-1)
    return jax.vmap(f)(x), jax.vmap(jax.jacfwd(f))(x)


@jax.jit
def _r75_log10(log_l, radius, mass):
    def f(x):
        return jnp.log10(reimers_mdot(10.0 ** x[0], x[1], x[2], eta=ETA_R75))

    x = jnp.stack([log_l, radius, mass], axis=-1)
    return jax.vmap(f)(x), jax.vmap(jax.jacfwd(f))(x)


@pytest.fixture(scope="module")
def sc07():
    d = json.loads(DATA.read_text())
    t7, t8 = d["table_7"], d["table_8"]
    inputs = [_values(t7, k) for k in ("log_l", "radius_rsun", "mass_msun", "teff_k")]
    half = [_half(t7, k) for k in ("log_l", "radius_rsun", "mass_msun", "teff_k")]
    return t7, t8, inputs, half


def _envelope(grad, half_in, half_out=0.005):
    """Printed-digit bound on |dlog10 Mdot|: Table 8's digit plus the propagated half-digits of the inputs."""
    return half_out + np.sum(
        np.abs(np.asarray(grad)) * np.stack(half_in, axis=-1), axis=-1
    )


def _residuals(sc07, eta):
    t7, t8, inputs, half = sc07
    log_l, radius, mass, teff = inputs
    got, grad = _sc05_log10(log_l, radius, mass, teff, eta)
    return np.asarray(got) - _values(t8, "SC05"), _envelope(grad, half)


def test_sc05_reproduces_sc07_table8_within_printed_digits(sc07):
    """A wrong T_eff exponent, gravity term, mass or radius power, or normalisation in Eq. 4.

    The seven rows span L = 170 to 6.5e4 Lsun, R = 23 to 703 Rsun and T_eff = 2800 to 4290 K, so each
    wrong exponent moves some rows by more than its envelope (0.013 to 0.053 dex).
    """
    res, env = _residuals(sc07, ETA_SC05)
    names = sc07[1]["stars"]
    over = [(n, float(r), float(e)) for n, r, e in zip(names, res, env) if abs(r) > e]
    assert not over, f"outside the printed-digit envelope: {over}"


def test_table8_was_made_with_eta_8e14_not_the_other_calibrations(sc07):
    """Attributing the normalisation: SC07 Eq. 1 uses 8e-14 Msun/yr, not 6.9e-14 or 8.5e-14.

    log10(6.9/8) = -0.064 dex exceeds the envelope of every star (largest 0.053 dex); log10(8.5/8) =
    +0.026 dex exceeds it for three of the seven. A table made with either alternative would fail.
    """
    for eta, min_failures in ((6.9e-14, 7), (8.5e-14, 3)):
        res, env = _residuals(sc07, eta)
        assert int(np.sum(np.abs(res) > env)) >= min_failures, eta


def test_reimers_row_checks_the_transcribed_inputs_and_the_reimers_law(sc07):
    """A wrong Reimers coefficient or eta convention, or a mistyped L, R or M in the fixture.

    The R75 row of Table 8 (eta_R = 2e-13 Msun/yr) is a different function of the same L, R, M as
    the SC05 row, so a transcription error in an input would move one row and not the other.
    """
    t7, t8, (log_l, radius, mass, _), half = sc07
    got, grad = _r75_log10(log_l, radius, mass)
    env = _envelope(grad, half[:3])
    res = np.asarray(got) - _values(t8, "R75")
    assert np.all(np.abs(res) <= env), res
