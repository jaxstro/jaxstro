import subprocess
import sys


def test_canonical_quad_surface_and_removed_legacy_numerics_paths() -> None:
    code = r"""
import importlib
import jaxstro

assert jaxstro.quad.gauss_legendre_nodes.__module__ == "jaxstro.quad._recurrence"
assert jaxstro.quad.gauss_laguerre_nodes.__module__ == "jaxstro.quad._recurrence"
assert jaxstro.quad.clenshaw_curtis_nodes.__module__ == "jaxstro.quad._chebyshev"
assert jaxstro.quad.gauss_hermite_nodes.__module__ == "jaxstro.quad._hermite"
assert jaxstro.quad.cumulative_trapezoid.__module__ == "jaxstro.quad.sampled"

for removed_module in ("jaxstro.numerics.integration", "jaxstro.numerics.quadrature"):
    try:
        importlib.import_module(removed_module)
    except ModuleNotFoundError:
        pass
    else:
        raise AssertionError(f"Expected {removed_module} to be removed")

for removed_attr in (
    "integration",
    "quadrature",
    "gauss_hermite_nodes",
    "gauss_legendre_nodes",
    "trapz",
    "cumulative_trapz",
):
    assert not hasattr(jaxstro.numerics, removed_attr), removed_attr
"""
    subprocess.run([sys.executable, "-c", code], check=True)
