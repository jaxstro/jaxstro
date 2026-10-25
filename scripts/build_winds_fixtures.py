"""Write the vendored wind-law reference tables to tests/validation/data/winds/.

- sc07_tables_7_8.json: Schroeder & Cuntz 2007 (arXiv:astro-ph/0702172v1) Table 7 (adopted L, T_eff, R,
  M of six stars, two models of alpha Ori) and Table 8 (predicted log10 Mdot, R75 and SC05 rows).
  Hand-transcribed; every number string is checked against `pdftotext -layout` of the PDF.
- cs11_tables_2_3.json: Cranmer & Saar 2011 (ApJ 741, 54; arXiv:1108.4369v1) Table 2 (inputs, observed
  -log Mdot) and Table 3 (predicted properties), parsed from `pdftotext -layout` of pages 14 and 15.

Run: python scripts/build_winds_fixtures.py SC07.pdf CS11.pdf   (needs poppler's pdftotext; offline build
script, so numpy and subprocess are allowed here). The PDFs are not committed: each JSON records the file's
SHA-256, and the fixtures are the vendored tables.
"""

import hashlib
import json
import pathlib
import re
import subprocess
import sys

OUT = pathlib.Path(__file__).resolve().parents[1] / "tests/validation/data/winds"
MINUS = "\N{MINUS SIGN}"
EN_DASH = "\N{EN DASH}"

SC07_STARS = [
    "alpha Boo",
    "32 Cyg",
    "delta Sge",
    "alpha Sco",
    "alpha1 Her",
    "alpha Ori [A]",
    "alpha Ori [B]",
]
# Table 7, one row per star: log10 L/Lsun, T_eff [K], R [Rsun], M [Msun] as printed (strings keep the
# printed digits; the half unit of the last digit is the rounding bound used by the test).
SC07_TABLE7 = {
    "log_l": ["2.23", "3.82", "3.40", "4.76", "3.92", "4.73", "4.81"],
    "teff_k": ["4290", "3840", "3600", "3400", "2800", "3340", "3650"],
    "radius_rsun": ["23", "184", "129", "703", "387", "695", "637"],
    "mass_msun": ["1.10", "7.45", "3.35", "12", "2.15", "10", "10"],
}
# Table 8, log10(Mdot / [Msun/yr]) as printed, columns in the order of SC07_STARS.
SC07_TABLE8 = {
    "R75": ["-9.14", "-7.49", "-7.71", "-6.18", "-6.52", "-6.13", "-6.09"],
    "SC05": ["-9.38", "-7.63", "-7.94", "-5.81", "-6.23", "-5.71", "-5.60"],
    "observed": ["-9.60", "-7.82", "-7.85", "-5.82", "-6.50", "-5.51", "-5.51"],
}


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def layout_text(pdf, first, last):
    """pdftotext -layout of pages first..last, with the Unicode minus and en dash mapped to ASCII."""
    cmd = ["pdftotext", "-layout", "-f", str(first), "-l", str(last), str(pdf), "-"]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    return out.replace(MINUS, "-").replace(EN_DASH, "-")


def find_page(pdf, needle, n_pages):
    for p in range(1, n_pages + 1):
        if needle in layout_text(pdf, p, p):
            return p
    raise SystemExit(f"{needle!r} not found in {pdf}")


def build_sc07(pdf):
    p7 = find_page(pdf, "Table 7. Adopted physical parameters", 12)
    p8 = find_page(pdf, "Table 8. Observed versus predicted", 12)
    text = layout_text(pdf, min(p7, p8), max(p7, p8))
    # Layout text puts each column's numbers on separate lines; each printed number must be present.
    for col in (*SC07_TABLE7.values(), *SC07_TABLE8.values()):
        for s in col:
            assert re.search(rf"(?<![\d.]){re.escape(s)}(?![\d])", text), (
                f"{s} not found in SC07 text"
            )
    return {
        "source": "Schroeder & Cuntz 2007, A&A 465, 593; arXiv:astro-ph/0702172v1",
        "pdf_sha256": sha256(pdf),
        "table_7": {
            "pdf_page": p7,
            "caption": "Adopted physical parameters for the various stars",
            "units": {
                "log_l": "log10(L/Lsun)",
                "teff_k": "K",
                "radius_rsun": "Rsun",
                "mass_msun": "Msun",
            },
            "stars": SC07_STARS,
            **SC07_TABLE7,
        },
        "table_8": {
            "pdf_page": p8,
            "caption": "Observed versus predicted mass-loss rates in log(Msun/yr)",
            "units": "log10(Mdot / [Msun/yr]), 2 decimals as printed",
            "note": "R75 uses eta_R = 2e-13 Msun/yr (Reimers coefficient 4e-13 times 0.5); SC05 uses "
            "eta = 8e-14 Msun/yr (SC07 eq. 1)",
            "stars": SC07_STARS,
            **SC07_TABLE8,
        },
    }


ROW2 = re.compile(
    r"^\s*(?P<name>\S.*?)\s{2,}(?P<teff>\d{4})\s+(?P<logg>-?\d+\.\d+)\s+(?P<m>\S+)\s+(?P<r>\S+)\s+(?P<l>\S+)"
    r"\s+(?P<prot>\S+)\s+(?P<feh>[+-]?\d+(?:\.\d+)?)\s+(?P<mdot>\d+\.\d+(?:-\d+\.\d+)?(?: \(A\+B\))?)\s+(?P<ref>\S.*)$"
)
ROW3 = re.compile(
    r"^\s*(?P<name>\S.*?)\s{2,}(?P<ro>\d+\.\d+)\s+(?P<logf>-?\d+\.\d+)\s+(?P<b>\d+\.\d+)\s+(?P<logfh>-?\d+\.\d+)"
    r"\s+(?P<ratio>\d+(?:\.\d+)?)\s+(?P<logma>-?\d+\.\d+)\s+(?P<mdot>-?\d+\.\d+)\s*$"
)


ROW2_VALUES = ("teff", "logg", "m", "r", "l", "prot", "feh", "mdot")
ROW3_VALUES = ("ro", "logf", "b", "logfh", "ratio", "logma", "mdot")


def parse_rows(text, pattern):
    return [m.groupdict() for m in map(pattern.match, text.splitlines()) if m]


def build_cs11(pdf):
    t2 = parse_rows(layout_text(pdf, 14, 14), ROW2)
    t3 = parse_rows(layout_text(pdf, 15, 15), ROW3)
    assert len(t2) == len(t3) == 47, (len(t2), len(t3))
    stars = []
    for a, b in zip(t2, t3):
        assert a["name"] == b["name"], (a["name"], b["name"])
        stars.append(
            {
                "name": a["name"],
                "table_2": {
                    "teff_k": float(a["teff"]),
                    "log_g": float(a["logg"]),
                    "mass_msun": float(a["m"]),
                    "radius_rsun": float(a["r"]),
                    "luminosity_lsun": float(a["l"]),
                    "prot_d": float(a["prot"]),
                    "feh": float(a["feh"]),
                    "neg_log_mdot_obs": a["mdot"],
                },
                "table_3": {
                    "rossby": float(b["ro"]),
                    "log_f_min": float(b["logf"]),
                    "b_star_g": float(b["b"]),
                    "log_f_h_tr": float(b["logfh"]),
                    "mdot_hot_over_cold": float(b["ratio"]),
                    "log_mach_a_tr": float(b["logma"]),
                    "neg_log_mdot": float(b["mdot"]),
                },
                # The digits as printed: the last digit sets the rounding bound of each value.
                "printed": {
                    "table_2": {k: a[k] for k in ROW2_VALUES},
                    "table_3": {k: b[k] for k in ROW3_VALUES},
                },
            }
        )
    return {
        "source": "Cranmer & Saar 2011, ApJ 741, 54; arXiv:1108.4369v1",
        "pdf_sha256": sha256(pdf),
        "units": {
            "teff_k": "K",
            "log_g": "log10(g / [cm s-2])",
            "mass_msun": "Msun",
            "radius_rsun": "Rsun",
            "luminosity_lsun": "Lsun",
            "prot_d": "d",
            "b_star_g": "G",
            "log_f_h_tr": "log10(erg cm-2 s-1)",
            "neg_log_mdot": "-log10(Mdot / [Msun/yr])",
        },
        "table_2": {"pdf_page": 14, "caption": "Cool star mass loss data"},
        "table_3": {
            "pdf_page": 15,
            "caption": "Theoretical wind properties of cool stars",
            "note": "log_f_min = -4.000 marks the basal floor f = 1e-4; the last three stars are the "
            "paper's test cases outside the intended domain",
        },
        "stars": stars,
    }


def main(sc07_pdf, cs11_pdf):
    OUT.mkdir(parents=True, exist_ok=True)
    for name, obj in (
        ("sc07_tables_7_8.json", build_sc07(sc07_pdf)),
        ("cs11_tables_2_3.json", build_cs11(cs11_pdf)),
    ):
        (OUT / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")
        print("wrote", OUT / name)


if __name__ == "__main__":
    main(*sys.argv[1:3])
