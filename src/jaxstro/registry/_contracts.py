from jaxstro.contracts import ExecutionBoundary
from jaxstro.contracts._core import module_contract
from jaxstro.contracts.schema import MaturityLevel

MODULE_CONTRACT = module_contract(
    "registry",
    "Equation, source, coefficient, symbol, implementation, evidence, and claim TOML loaders and SymPy checks.",
    "Package-specific scientific thresholds or primary-PDF transcription ownership.",
    "Validating and linking source-backed equations to implementing symbols, tests, and docs.",
    "Symbols carry explicit physical units in source and registry tables.",
    boundary=ExecutionBoundary.TOOLING,
    maturity=MaturityLevel.VALIDATED,
)
