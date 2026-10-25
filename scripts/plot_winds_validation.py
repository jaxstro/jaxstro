"""Figures for the wind-law V2 comparisons, written to docs/60-validation/figures/.

    .venv/bin/python scripts/plot_winds_validation.py sc05|cs11|all

sc05: jaxstro.winds.schroeder_cuntz05_mdot (eta = 8e-14 Msun/yr) against Schroeder & Cuntz 2007
(arXiv:astro-ph/0702172v1) Table 8, SC05 row, from the L, T_eff, R, M of its Table 7. Top: predicted against
printed log10 Mdot; bottom: residual with the printed-digit envelope of tests/validation/test_winds_sc07_table8.py.
cs11: jaxstro.winds.cranmer_saar11_wind against Cranmer & Saar 2011 (arXiv:1108.4369v1) Table 3 for 47 stars from
the inputs of its Table 2 (the comparison of tests/validation/_winds_tables.py): -log10 Mdot and log10 F_H,TR,
predicted against printed with residuals and the printed-digit envelope.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.validation import _winds_tables as tables  # noqa: E402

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
INPUT_MISMATCH = {"alpha Cen A", "alpha Cen B", "61 Cyg A", "61 Vir", "delta Eri"}


def _short(name: str) -> str:
    out = name.split(" (")[0]
    for greek, ascii_name in GREEK.items():
        out = out.replace(greek, ascii_name)
    return out


def figure_cs11() -> Path:
    stars = tables.load()
    names = [_short(s["name"]) for s in stars]
    mu125 = tables.compare(stars, mu=1.25)["B"]
    eq3 = tables.compare(stars)["B"]
    panels = (
        (3, r"$-\log_{10}\dot M\ [M_\odot\,{\rm yr}^{-1}]$", "-log Mdot"),
        (0, r"$\log_{10}F_{\rm H,TR}\ [{\rm erg\,cm^{-2}\,s^{-1}}]$", "log F_H,TR"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8), height_ratios=(3, 1.6))
    for col, (k, label, short) in enumerate(panels):
        ax, bx = axes[0, col], axes[1, col]
        res, env, ref, ours = (a[:, k] for a in mu125)
        res3, ours3 = eq3[0][:, k], eq3[3][:, k]
        outside = ~(np.abs(res) <= env)
        mism = np.array([n in INPUT_MISMATCH for n in names])
        classes = (
            (~outside, "C0", "o", "inside the printed-digit envelope"),
            (outside & mism, "C1", "s", "outside: input mismatch (also fails Stage A)"),
            (outside & ~mism, "C3", "X", "outside: unexplained"),
        )
        lo, hi = ref.min() - 0.5, ref.max() + 0.5
        ax.plot([lo, hi], [lo, hi], color="0.55", lw=1, label="prediction = Table 3")
        ax.plot(
            ref,
            ours3,
            "o",
            mfc="none",
            mec="0.45",
            ms=7,
            lw=0,
            label="Eq. 3 as printed, mean molecular weight 1.25 to 2.25",
        )
        bx.axhline(0.0, color="0.55", lw=1)
        bx.plot(ref, res3, "o", mfc="none", mec="0.45", ms=7, lw=0)
        for sel, color, marker, text in classes:
            ax.plot(
                ref[sel],
                ours[sel],
                marker,
                color=color,
                ms=6,
                lw=0,
                label=f"{text} (n={int(sel.sum())})",
            )
            bx.errorbar(
                ref[sel],
                res[sel],
                yerr=env[sel],
                fmt=marker,
                color=color,
                ms=5,
                capsize=2,
                lw=0.9,
            )
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_ylabel("jaxstro " + label)
        bx.set_xlim(lo, hi)
        bx.set_ylim(-0.3, 0.3)
        bx.set_xlabel("Table 3 " + label)
        bx.set_ylabel("jaxstro minus Table 3 [dex]")
        inside = ~outside
        i = int(np.argmax(np.abs(res)))
        bx.set_title(
            f"{short}: {int(inside.sum())}/47 inside the envelope, max |res| "
            f"{np.max(np.abs(res[inside])):.4f}, median {np.median(np.abs(res[inside])):.4f} dex\n"
            f"all 47: max |res| {np.max(np.abs(res)):.3f} ({names[i]}), "
            f"median {np.median(np.abs(res)):.4f} dex",
            fontsize=7.5,
        )
        flagged = np.flatnonzero(outside)
        for rank, j in enumerate(flagged[np.argsort(ref[flagged])]):
            bx.annotate(
                names[j],
                (ref[j], res[j]),
                textcoords="offset points",
                xytext=(6, 8 if rank % 2 else -12),
                fontsize=6.5,
            )
    axes[0, 0].legend(
        loc="upper left",
        fontsize=7,
        title="Reference: Cranmer & Saar 2011, Table 3 (arXiv:1108.4369v1);\n"
        "inputs: its Table 2; rho_* from Table 3 B_*; mu = 1.25 (filled), Eq. 3 (open)",
        title_fontsize=7,
    )
    fig.text(0.01, 0.005, run_stamp(), fontsize=7, color="0.35")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    out = FIGURES / "winds-cs11-table3.png"
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    return out


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("sc05", "all"):
        print(figure_sc05())
    if which in ("cs11", "all"):
        print(figure_cs11())
