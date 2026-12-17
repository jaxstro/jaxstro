from jaxstro.contracts import ExecutionBoundary
from jaxstro.contracts._core import module_contract
from jaxstro.contracts.schema import MaturityLevel

MODULE_CONTRACT = module_contract(
    "uncertainty",
    "Mean and covariance of a model's outputs under Gaussian inputs, with error estimates and a convergence status (linearized, tensor and sparse Gauss-Hermite, scrambled-Sobol RQMC).",
    "Non-Gaussian input distributions, posterior inference, or sampling-based uncertainty quantification workflows.",
    "Propagating measurement or parameter covariances through differentiable forward models.",
    "Inputs and outputs in the model's own units; float64 required for the stated tolerances.",
    boundary=ExecutionBoundary.RUNTIME,
    # Analytic-oracle tests only (linear, quadratic, lognormal, sin, 1/x); no
    # external-reference validation yet.
    maturity=MaturityLevel.IMPLEMENTED,
)
