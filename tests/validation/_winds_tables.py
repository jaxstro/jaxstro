"""Comparison of jaxstro.winds.cranmer_saar11_wind with Table 3 of Cranmer & Saar 2011 (arXiv:1108.4369v1).

Shared by tests/validation/test_winds_cs11_table3.py and scripts/plot_winds_validation.py. Reference data:
tests/validation/data/winds/cs11_tables_2_3.json (scripts/build_winds_fixtures.py).

Inputs are the Table 2 values of each star (R, M, T_eff, P_rot, [Fe/H]) and the photospheric density inverted
from the B_* of Table 3 through Eqs. 5-6 (the paper takes rho_* from AESOPUS opacities, which jaxstro does not
own). Two stages separate the closures:

- Stage A, rotation: Ro and log f_* from (R, M, T_eff, P_rot) through Eqs. 36 and 38 and the giant factor.
- Stage B, wind: log F_H,TR, log(Mdot_hot/Mdot_cold), log M_A,TR and -log Mdot from Table 3's own f_* (its
  printed log f_min), so that a rotation-closure mismatch in Stage A does not enter the wind columns.

Tolerance (Anna, 2026-10-24, printed-digit envelope): per star and column, |residual| <= half the last
printed digit of the Table 3 value + the sum over inputs of |d column / d input| x half the last printed digit
of the input, with the derivatives taken from the law itself (jax.jacfwd through both certified roots).
"""

import functools
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jaxstro.constants import K_B, M_U
from jaxstro.winds import cranmer_saar11_wind, cs11_mean_molecular_weight

DATA = Path(__file__).resolve().parent / "data" / "winds" / "cs11_tables_2_3.json"
M_H = 1.00782503223 * M_U
LN10 = math.log(10.0)

STAGE_A = ("Ro", "log f_*")
STAGE_B = ("log F_H,TR", "log Mdot_hot/Mdot_cold", "log M_A,TR", "-log Mdot")


def half_ulp(printed):
    """Half unit of the last printed digit of a decimal string."""
    decimals = len(printed.split(".")[1]) if "." in printed else 0
    return 0.5 * 10.0**-decimals


def rho_from_b(b_star, teff, mu=None):
    """rho_* from B_* = 1.13 sqrt(8 pi rho_* k T / (mu m_H)) (Eqs. 5-6); mu from Eq. 3 unless given."""
    mu = cs11_mean_molecular_weight(teff) if mu is None else mu
    return (b_star / 1.13) ** 2 * mu * M_H / (8.0 * jnp.pi * K_B * teff)


def _stage_a(x, feh, mu):
    """x = (R, M, T_eff, P_rot, B_*): columns (Ro, log10 f_*), and the same as aux."""
    r, m, t, p, b = x
    out = cranmer_saar11_wind(
        r, m, t, p, rho_from_b(b, t, mu), feh=feh, mean_molecular_weight=mu
    )
    cols = jnp.stack([out.rossby, jnp.log10(out.f_open)])
    return cols, cols


def _stage_b(x, feh, mu):
    """x = (R, M, T_eff, B_*, log10 f_*, [Fe/H]): the four wind columns of Table 3."""
    r, m, t, b, log_f, fe = x
    out = cranmer_saar11_wind(
        r,
        m,
        t,
        1.0,
        rho_from_b(b, t, mu),
        feh=fe,
        f_open=10.0**log_f,
        mean_molecular_weight=mu,
    )
    cols = jnp.stack(
        [
            jnp.log10(out.f_h_tr),
            jnp.log10(out.mdot_hot / out.mdot_cold),
            jnp.log10(out.mach_a_tr),
            -jnp.log10(out.mdot),
        ]
    )
    return cols, cols


@functools.cache
def _program(stage, with_mu):
    """One compiled program per (stage, mu given): value and Jacobian over the 47 stars."""
    fn = _stage_a if stage == "A" else _stage_b
    if with_mu:
        return jax.jit(jax.vmap(jax.jacfwd(fn, has_aux=True), in_axes=(0, 0, None)))
    return jax.jit(
        jax.vmap(
            jax.jacfwd(lambda x, feh: fn(x, feh, None), has_aux=True), in_axes=(0, 0)
        )
    )


def load():
    return json.loads(DATA.read_text())["stars"]


def _num(stars, table, key):
    return np.array([float(s["printed"][table][key]) for s in stars])


# Table 2 prints the Sun's R, M, L and [Fe/H] as 1, 1, 1 and 0: exact by definition, not rounded.
EXACT_FOR_SUN = ("r", "m", "l", "feh")


def _half(stars, table, key):
    exact = table == "table_2" and key in EXACT_FOR_SUN
    return np.array(
        [
            0.0 if exact and s["name"] == "Sun" else half_ulp(s["printed"][table][key])
            for s in stars
        ]
    )


def compare(stars=None, mu=None):
    """Residuals and printed-digit envelopes, shape (n_stars, n_columns), for both stages.

    Returns {"A": (residual, envelope, reference, ours), "B": ...}; rows follow the fixture order.
    ``mu`` is the mean molecular weight of every star (None: Eq. 3 as printed).
    """
    stars = stars or load()
    t2 = lambda k: _num(stars, "table_2", k)  # noqa: E731
    t3 = lambda k: _num(stars, "table_3", k)  # noqa: E731
    h2 = lambda k: _half(stars, "table_2", k)  # noqa: E731
    h3 = lambda k: _half(stars, "table_3", k)  # noqa: E731
    feh = t2("feh")

    # Stage A: Ro (linear) and log f_*.
    xa = np.stack([t2("r"), t2("m"), t2("teff"), t2("prot"), t3("b")], axis=-1)
    ha = np.stack([h2("r"), h2("m"), h2("teff"), h2("prot"), h3("b")], axis=-1)
    args = (feh,) if mu is None else (feh, jnp.asarray(mu, float))
    jac, val = (np.asarray(v) for v in _program("A", mu is not None)(xa, *args))
    ref_a = np.stack([t3("ro"), t3("logf")], axis=-1)
    half_out_a = np.stack([h3("ro"), h3("logf")], axis=-1)
    env_a = half_out_a + np.einsum("scx,sx->sc", np.abs(jac), ha)

    # Stage B: four wind columns from Table 3's f_*.
    xb = np.stack([t2("r"), t2("m"), t2("teff"), t3("b"), t3("logf"), feh], axis=-1)
    hb = np.stack(
        [h2("r"), h2("m"), h2("teff"), h3("b"), h3("logf"), h2("feh")], axis=-1
    )
    jac_b, val_b = (np.asarray(v) for v in _program("B", mu is not None)(xb, *args))
    ratio = t3("ratio")
    ref_b = np.stack([t3("logfh"), np.log10(ratio), t3("logma"), t3("mdot")], axis=-1)
    half_ratio = h3("ratio") / (ratio * LN10)
    half_out_b = np.stack([h3("logfh"), half_ratio, h3("logma"), h3("mdot")], axis=-1)
    env_b = half_out_b + np.einsum("scx,sx->sc", np.abs(jac_b), hb)
    return {
        "A": (val - ref_a, env_a, ref_a, val),
        "B": (val_b - ref_b, env_b, ref_b, val_b),
    }
