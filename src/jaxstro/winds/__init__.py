"""Stellar-wind mass-loss laws shared by the ecosystem (jaxstro.winds).

Each law is a pure map from surface quantities in solar units to a mass-loss
rate in Msun/yr. Scheme selection, phase gates and regime dispatch belong to
the consumer (startrax, stellax); jaxstro owns the formulas only.

Laws: Reimers (1975), Schroeder & Cuntz (2005) and Cranmer & Saar (2011), in
``jaxstro.winds.cool``;
Vink et al. (2001) and Nugis & Lamers (2000), in ``jaxstro.winds.hot``;
Bloecker (1995), in ``jaxstro.winds.agb``.
"""

from jaxstro.winds.agb import BLOECKER95_COEFFICIENT, bloecker95_mdot
from jaxstro.winds.cool import (
    CS11_ALPHA_0,
    CS11_F_BASAL,
    CS11_GIANT_TAU_EXPONENT,
    CS11_GIANT_TAU_EXPONENT_SECTION4,
    CS11_H,
    CS11_THETA,
    CS11_XI,
    REIMERS_COEFFICIENT_MSUN_PER_YR,
    SC05_ETA_FIT_MSUN_PER_YR,
    SC05_TEFF_MAX_K,
    SC05_TEFF_MIN_K,
    CranmerSaar11Wind,
    cranmer_saar11_wind,
    cs11_alfven_flux,
    cs11_filling_factor,
    cs11_lambda_max,
    cs11_mean_molecular_weight,
    cs11_turnover_time,
    reimers_mdot,
    schroeder_cuntz05_mdot,
)
from jaxstro.winds.hot import (
    VINK01_VINF_OVER_VESC_COOL,
    VINK01_VINF_OVER_VESC_HOT,
    VINK01_VINF_Z_EXPONENT,
    VINK01_ZSUN,
    nugis_lamers00_eq1_mdot,
    nugis_lamers00_eq22_mdot,
    vink01_gamma_e,
    vink01_jump_teff_k,
    vink01_log_rho_eq14,
    vink01_log_rho_eq23,
    vink01_mdot_cool,
    vink01_mdot_hot,
)

__all__ = [
    "BLOECKER95_COEFFICIENT",
    "CS11_ALPHA_0",
    "CS11_F_BASAL",
    "CS11_GIANT_TAU_EXPONENT",
    "CS11_GIANT_TAU_EXPONENT_SECTION4",
    "CS11_H",
    "CS11_THETA",
    "CS11_XI",
    "CranmerSaar11Wind",
    "REIMERS_COEFFICIENT_MSUN_PER_YR",
    "SC05_ETA_FIT_MSUN_PER_YR",
    "SC05_TEFF_MAX_K",
    "SC05_TEFF_MIN_K",
    "VINK01_VINF_OVER_VESC_COOL",
    "VINK01_VINF_OVER_VESC_HOT",
    "VINK01_VINF_Z_EXPONENT",
    "VINK01_ZSUN",
    "bloecker95_mdot",
    "cranmer_saar11_wind",
    "cs11_alfven_flux",
    "cs11_filling_factor",
    "cs11_lambda_max",
    "cs11_mean_molecular_weight",
    "cs11_turnover_time",
    "nugis_lamers00_eq1_mdot",
    "nugis_lamers00_eq22_mdot",
    "reimers_mdot",
    "schroeder_cuntz05_mdot",
    "vink01_gamma_e",
    "vink01_jump_teff_k",
    "vink01_log_rho_eq14",
    "vink01_log_rho_eq23",
    "vink01_mdot_cool",
    "vink01_mdot_hot",
]
