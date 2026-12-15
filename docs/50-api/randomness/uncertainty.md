---
title: Gaussian uncertainty propagation API
description: Mean and covariance of a model's outputs under Gaussian inputs, with error estimates and an explicit convergence status.
---

# Gaussian uncertainty propagation API

## Owner import path

`jaxstro.uncertainty`.

## Purpose

Given inputs $x \sim \mathcal N(\mu, \Sigma)$ in $\mathbb R^d$ and a model
$f:\mathbb R^d \to \mathbb R^m$, return $\bar f = \mathbb E[f(x)]$ and
$C = \mathbb E[(f-\bar f)(f-\bar f)^{\mathsf T}]$, each entry with an error estimate,
and a status that says whether the requested tolerance was met. A moment that does
not exist, such as $\mathbb E[1/\varpi]$ for a Gaussian parallax whose density is
non-zero at $\varpi = 0$, is reported as `NOT_CONVERGED`, never as a number.

Every method whitens the input, $x = \mu + L z$ with $\Sigma = L L^{\mathsf T}$
(Cholesky) and $z \sim \mathcal N(0, I_d)$.

## Public records and callables

```python
from jaxstro.uncertainty import (
    GaussianInput,
    Linearized,
    PropagationResult,
    PropagationStatus,
    ScrambledSobolNormal,
    SparseGaussHermite,
    TensorGaussHermite,
    propagate,
)

propagate(f, GaussianInput(mean, cov), *, method, epsabs=0.0, epsrel=1e-8,
          max_evaluations=4096, key=None) -> PropagationResult
```

| Method | Rule | Error estimate | Use when |
|---|---|---|---|
| `Linearized()` | $\bar f \approx f(\mu)$, $C \approx J\Sigma J^{\mathsf T}$ | the neglected second-order terms $\tfrac12\operatorname{tr}(H_i\Sigma)$ and $\tfrac12\operatorname{tr}(H_i\Sigma H_j\Sigma)$ | $f$ nearly linear over $\Sigma$ |
| `TensorGaussHermite()` | tensor Gauss-Hermite, $n = 3, 5, 9, \dots$ per axis | difference from the next lower rule | smooth $f$, $d \lesssim 4$ |
| `SparseGaussHermite()` | Smolyak levels $q = d + k$, $k = 0..4$, on nested Genz-Keister rules (1, 3, 9, 19, 35 points; degrees 1, 5, 15, 29, 51) | difference from the next lower level | smooth $f$, $d \lesssim 20$ |
| `ScrambledSobolNormal(replicates=16, initial_level=6)` | scrambled Sobol, $z = \Phi^{-1}(u)$ | standard error over replicates (one sigma) | any $d$, non-smooth $f$; needs `key` |

## Shape and dtype expectations

`f` maps a `(d,)` array to a scalar or `(m,)` array. Results have `mean` and
`mean_error` of shape `(m,)` and `cov` and `cov_error` of shape `(m, m)`. The tolerance
is per entry, $|\text{error}| \le \max(\text{epsabs}, \text{epsrel}\,|\text{value}|)$.
Method fields and `max_evaluations` are static under JIT. Use float64.

## Derivatives

Derivatives of every field flow through `f`, $\mu$ and $\Sigma$ with the accepted rule
held fixed (the level search is not differentiated). They agree with the derivatives of
the exact moments to the rule's error.

## Status

`CONVERGED`, `NOT_CONVERGED` (the largest rule within `max_evaluations` did not meet the
tolerance, including moments that do not exist), `NONFINITE` (the model returned a
non-finite value at a node), `INVALID_INPUT` (covariance not symmetric positive definite).

## Evidence

Analytic oracles in `tests/unit/uncertainty/test_propagate.py`: linear and quadratic
models exact, lognormal to $10^{-10}$ with the reported error bounding the truth,
$\langle\sin x\rangle = \sin\mu\,e^{-\sigma^2/2}$, $1/x$ at $\mu/\sigma = 1$
not converged, analytic lognormal gradients, calibrated RQMC pulls in six
dimensions, and Smolyak exactness for polynomials of total degree 1, 3, 7, 11. The
Genz-Keister nodes come from Heiss & Winschel's KPN tables; the publisher copy of
Genz & Keister (1996) was not accessible, so `scripts/generate_genz_keister_rules.py`
verifies them by recomputing the weights in 60-digit arithmetic and reproducing the
published polynomial degrees.
