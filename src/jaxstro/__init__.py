"""
jaxstro: core utilities for differentiable astrophysics in JAX.

This package provides shared physical constants, unit systems, and
differentiable numerical methods used across the jaxstro ecosystem
(gravax, stellax, startrax, progenax, fluxax, hydrax, and others).

Jaxstro owns:
- physical constants, unit systems, and dimensional Quantity containers,
- differentiable numerical solvers, quadrature, and spatial indexing,
- shared astrophysical data adapters and utilities (atmospheres, spectra,
  optics, and stellar winds),
- equation-registry, contract, evidence, and datastore infrastructure.
"""

from importlib import import_module
from types import ModuleType

from ._public import PUBLIC_MODULES
from .units import DEFAULT as DEFAULT_UNITS

__all__ = ["DEFAULT_UNITS", *PUBLIC_MODULES]
__version__ = "0.1.0"


def __getattr__(name: str) -> ModuleType:
    """Load public submodules on first attribute access."""
    if name in PUBLIC_MODULES:
        module = import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
