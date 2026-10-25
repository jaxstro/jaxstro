"""Figures for the wind-law V2 comparisons, written to docs/60-validation/figures/.

    .venv/bin/python scripts/plot_winds_validation.py sc05

sc05: jaxstro.winds.schroeder_cuntz05_mdot (eta = 8e-14 Msun/yr) against Schroeder & Cuntz 2007
(arXiv:astro-ph/0702172v1) Table 8, SC05 row, from the L, T_eff, R, M of its Table 7. Top: predicted against
printed log10 Mdot; bottom: residual with the printed-digit envelope of tests/validation/test_winds_sc07_table8.py.
Data: tests/validation/data/winds (scripts/build_winds_fixtures.py). Each figure carries the run time and the
commit of the code that produced it.
"""

from __future__ import annotations

import datetime
import json
import subprocess
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from jaxstro.winds import SC05_ETA_FIT_MSUN_PER_YR, schroeder_cuntz05_mdot  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "validation" / "data" / "winds"
FIGURES = ROOT / "docs" / "60-validation" / "figures"


def run_stamp() -> str:
    """UTC time and the short commit of HEAD, marked dirty when tracked files differ."""

    def git(*args: str) -> str:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        return out.stdout.strip()

    dirty = " + uncommitted changes" if git("status", "--porcelain", "-uno") else ""
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"run {now}, jaxstro commit {git('rev-parse', '--short', 'HEAD')}{dirty}"


def half_ulp(printed: str) -> float:
    decimals = len(printed.split(".")[1]) if "." in printed else 0
    return 0.5 * 10.0**-decimals


def figure_sc05() -> Path:
    d = json.loads((DATA / "sc07_tables_7_8.json").read_text())
    t7, t8 = d["table_7"], d["table_8"]
    keys = ("log_l", "radius_rsun", "mass_msun", "teff_k")
    x = np.stack([[float(s) for s in t7[k]] for k in keys], axis=-1)
    half = np.stack([[half_ulp(s) for s in t7[k]] for k in keys], axis=-1)

    def f(v):
        return jnp.log10(
            schroeder_cuntz05_mdot(
                10.0 ** v[0], v[1], v[2], v[3], eta=SC05_ETA_FIT_MSUN_PER_YR
            )
        )

    pred = np.asarray(jax.jit(jax.vmap(f))(x))
    grad = np.asarray(jax.jit(jax.vmap(jax.jacfwd(f)))(x))
    ref = np.array([float(s) for s in t8["SC05"]])
    env = 0.005 + np.sum(np.abs(grad) * half, axis=-1)
    res = pred - ref
    names = t8["stars"]

    fig, (ax, bx) = plt.subplots(
        2, 1, figsize=(7.2, 7.4), height_ratios=(3, 1.6), sharex=True
    )
    lo, hi = ref.min() - 0.4, ref.max() + 0.4
    ax.plot([lo, hi], [lo, hi], color="0.55", lw=1, label="prediction = Table 8")
    ax.errorbar(
        ref,
        pred,
        yerr=env,
        fmt="o",
        color="C0",
        ms=6,
        capsize=3,
        lw=1.2,
        label=r"jaxstro $\dot M_{\rm SC05}$, $\eta=8\times10^{-14}\,M_\odot\,{\rm yr}^{-1}$; bars: printed-digit envelope",
    )
    offsets = {
        "alpha Sco": (-62, -4),
        "alpha Ori [A]": (8, -14),
        "alpha Ori [B]": (8, 4),
    }
    for n, xr, yp in zip(names, ref, pred):
        ax.annotate(
            n,
            (xr, yp),
            textcoords="offset points",
            xytext=offsets.get(n, (6, -12)),
            fontsize=8,
        )
    ax.set_ylabel(r"jaxstro $\log_{10}\dot M\ [M_\odot\,{\rm yr}^{-1}]$")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.legend(
        loc="upper left",
        fontsize=7.5,
        title="Reference: Schroeder & Cuntz 2007, Table 8 (SC05 row),\n"
        "arXiv:astro-ph/0702172v1, L, T_eff, R, M from its Table 7",
        title_fontsize=7.5,
    )
    bx.axhline(0.0, color="0.55", lw=1)
    bx.errorbar(ref, res, yerr=env, fmt="o", color="C0", ms=6, capsize=3, lw=1.2)
    bx.set_xlabel(
        r"Table 8 $\log_{10}\dot M\ [M_\odot\,{\rm yr}^{-1}]$ (printed, 0.01 dex)"
    )
    bx.set_ylabel("jaxstro minus Table 8 [dex]")
    i = int(np.argmax(np.abs(res)))
    bx.set_title(
        f"max |residual| {np.max(np.abs(res)):.4f} dex ({names[i]}), median {np.median(np.abs(res)):.4f} dex; "
        f"max |residual|/envelope {np.max(np.abs(res) / env):.2f}",
        fontsize=8,
    )
    fig.text(0.01, 0.005, run_stamp(), fontsize=7, color="0.35")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    out = FIGURES / "winds-sc05-sc07-table8.png"
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    for n, r, e, p, q in zip(names, res, env, pred, ref):
        print(
            f"{n:14s} jaxstro {p:8.4f}  Table 8 {q:6.2f}  residual {r:+.4f}  envelope {e:.4f}"
        )
    return out


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("sc05", "all"):
        print(figure_sc05())
