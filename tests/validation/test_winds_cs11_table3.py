"""V2 for jaxstro.winds.cranmer_saar11_wind against Table 3 of Cranmer & Saar 2011 (ApJ 741, 54, arXiv:1108.4369v1).

Reference: tests/validation/data/winds/cs11_tables_2_3.json (47 stars; scripts/build_winds_fixtures.py). Inputs
are the Table 2 values (R, M, T_eff, P_rot, [Fe/H]) and rho_* inverted from the B_* of Table 3; the columns
compared and the two stages are defined in tests/validation/_winds_tables.py. Tolerance (Anna, 2026-10-24): the
printed-digit envelope per star and column, derived from the law's own derivatives.

Measured 2026-10-24 (log10 columns in dex; Ro and log f_* as printed). Rows inside the envelope: max |residual|
and median, with the stars outside it named below.

| Column (stage)              | max, inside | median, inside | median, all 47 | outside |
|-----------------------------|-------------|----------------|----------------|---------|
| Ro (A)                      | 0.0096      | 0.0003         | 0.0003         | 6       |
| log f_* (A)                 | 0.0012      | 0.0004         | 0.0005         | 5       |
| log F_H,TR (B, mu 1.25)     | 0.0048      | 0.0024         | 0.0027         | 6       |
| log Mdot_hot/cold (B)       | 0.0192      | 0.0009         | 0.0013         | 7       |
| log M_A,TR (B)              | 0.0081      | 0.0022         | 0.0026         | 6       |
| -log Mdot (B)               | 0.0053      | 0.0021         | 0.0030         | 7       |

Attribution of the stars outside the envelope:

- alpha Cen A, alpha Cen B, 61 Cyg A, 61 Vir, delta Eri: Table 3 does not follow from Table 2 for these five. They
  fail Stage A (Ro off by 20 %, 19 %, 1.7 %, 1.8 %, 4 % for P_rot, T_eff, g as printed) and, taking Table 3's own
  f_*, B_* and Table 2's R, M, T_eff, [Fe/H], the wind columns too (up to 0.26 dex, alpha Cen B). A different input
  set in the paper's code is the only cause that fits; which input is not recoverable from the two tables (no
  single input change reproduces all four columns of any of them).
- eps Eri: Stage A passes; log F_H,TR is +0.025 dex (envelope 0.007) and the other three columns differ by
  0.016-0.067 dex. No single input change reproduces its four columns. Unexplained.
- V Hya (2160 K, a test case outside the paper's stated domain): log Mdot_hot/cold and -log Mdot differ by 0.005
  and 0.010 dex against envelopes of 0.002 and 0.008. Unexplained.
- lambda Vel: Ro differs by 0.0196 against an envelope of 0.0168 (0.3 %); its wind columns are inside.

The mean molecular weight: Eq. 3 as printed (mu 1.42-2.0 for T_eff below 4000 K) puts 22 (log F_H,TR), 24, 21 and
8 stars outside the envelope in the four wind columns, the coolest worst (EV Lac +0.234 dex in log F_H,TR); mu =
1.25 at every T_eff, the value Eq. 3 reaches within 0.5 % above 5000 K, leaves only the stars named above
outside. Table 3 was computed with mu = 1.25.
"""

import numpy as np
import pytest

from tests.validation import _winds_tables as tables

GREEK = {
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "δ": "delta",
    "ξ": "xi",
    "λ": "lambda",
    "µ": "mu",
    "ǫ": "eps",
}

# Stars outside the envelope, per column, at the 2026-10-24 measurement (module docstring).
MISMATCH_INPUTS = {"alpha Cen A", "alpha Cen B", "61 Cyg A", "61 Vir", "delta Eri"}
OUTSIDE_A = {"Ro": MISMATCH_INPUTS | {"lambda Vel"}, "log f_*": MISMATCH_INPUTS}
OUTSIDE_B = {
    "log F_H,TR": MISMATCH_INPUTS | {"eps Eri"},
    "log Mdot_hot/Mdot_cold": MISMATCH_INPUTS | {"eps Eri", "V Hya"},
    "log M_A,TR": MISMATCH_INPUTS | {"eps Eri"},
    "-log Mdot": MISMATCH_INPUTS | {"eps Eri", "V Hya"},
}
# Uncapped stars below 4200 K, where Eq. 3 differs from 1.25 by 0.15 or more.
COOL_UNCAPPED = {"alpha Tau", "gamma Dra", "beta And", "beta UMi", "mu UMa", "EV Lac"}


def _short(name):
    out = name.split(" (")[0]
    for greek, ascii_name in GREEK.items():
        out = out.replace(greek, ascii_name)
    return out


@pytest.fixture(scope="module")
def table3():
    stars = tables.load()
    return (
        [_short(s["name"]) for s in stars],
        tables.compare(stars, mu=1.25),
        tables.compare(stars),
    )


def _outside(names, result, columns):
    residual, envelope = result[0], result[1]
    bad = ~(np.abs(residual) <= envelope)  # NaN counts as outside
    return {
        c: {names[i] for i in np.flatnonzero(bad[:, k])} for k, c in enumerate(columns)
    }


def test_rotation_closure_reproduces_ro_and_f_open_except_five_input_mismatches(table3):
    """A wrong coefficient in Eq. 36 or Eq. 38, a wrong giant exponent, or the factor applied above g_sun.

    Stage A: Ro and log f_* from (R, M, T_eff, P_rot) of Table 2 against Table 3, printed-digit envelope. The
    outside sets are the named input mismatches (and lambda Vel's Ro, 0.3 % off): Ro is inside for 41 stars and
    log f_* for 42, with largest residual/envelope 0.28 and 0.72.
    """
    names, mu125, _ = table3
    assert _outside(names, mu125["A"], tables.STAGE_A) == OUTSIDE_A


def test_wind_columns_reproduce_table3_with_mu_125_except_named_stars(table3):
    """A wrong power, factor or closure in Eqs. 4-5, 11, 14, 17, 19-23, 26, 28-35.

    Stage B with mu = 1.25: log F_H,TR, log(Mdot_hot/Mdot_cold), log M_A,TR and -log Mdot of 40 to 41 stars
    inside the printed-digit envelope; the others are the pinned sets of the module docstring. The five stars
    that fail Stage A fail Stage B in every column although Stage B takes Table 3's own f_*: a cause outside
    this law's equations that they share (the inputs Table 3 used).
    """
    names, mu125, _ = table3
    assert _outside(names, mu125["B"], tables.STAGE_B) == OUTSIDE_B
    for column in tables.STAGE_B:
        assert MISMATCH_INPUTS <= OUTSIDE_B[column]


def test_eq3_as_printed_fails_table3_for_cool_stars_and_mu_125_does_not(table3):
    """Attributing the cool-star offsets to mu: Eq. 3 (mu up to 2.25) against Table 3's implied 1.25.

    Of the six uncapped stars below 4200 K, every one is outside the envelope in log F_H,TR with Eq. 3 and none
    with mu = 1.25; their median |residual| in log F_H,TR is above 0.04 dex with Eq. 3 and below 0.005 dex with
    1.25 (0.085 and 0.003 dex at the 2026-10-24 measurement).
    """
    names, mu125, eq3 = table3
    cool = np.array([n in COOL_UNCAPPED for n in names])
    out3 = _outside(names, eq3["B"], tables.STAGE_B)["log F_H,TR"]
    out125 = _outside(names, mu125["B"], tables.STAGE_B)["log F_H,TR"]
    assert COOL_UNCAPPED <= out3
    assert not (COOL_UNCAPPED & out125)
    res3, res125 = eq3["B"][0][:, 0], mu125["B"][0][:, 0]
    assert np.median(np.abs(res3[cool])) > 0.04
    assert np.median(np.abs(res125[cool])) < 0.005
