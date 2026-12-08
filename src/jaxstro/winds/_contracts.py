from jaxstro.contracts import ExecutionBoundary
from jaxstro.contracts._core import module_contract
from jaxstro.contracts.schema import MaturityLevel

MODULE_CONTRACT = module_contract(
    "winds",
    "Cool-giant, AGB, and hot-star mass-loss laws (Reimers, Schroeder & Cuntz 2005, Cranmer & Saar 2011).",
    "Stellar evolution tracks, atmospheric opacities, or wind efficiency fitting.",
    "Evaluating differentiable stellar mass-loss rates from surface quantities.",
    "Solar surface inputs (L_sun, R_sun, M_sun, K) returning rates in M_sun/yr; internal CGS documented.",
    boundary=ExecutionBoundary.RUNTIME,
    # Schroeder & Cuntz eq. 4 at V2; Cranmer & Saar 2011 at V1 with V2 open on eps Eri.
    maturity=MaturityLevel.VALIDATED,
)
