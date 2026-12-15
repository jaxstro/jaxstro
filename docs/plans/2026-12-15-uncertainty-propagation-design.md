---
title: "jaxstro.uncertainty: Gaussian-input moment propagation (design)"
description: "Design and frozen validation plan for propagating Gaussian input uncertainty through differentiable models."
---

# `jaxstro.uncertainty`: Gaussian-input moment propagation (design)

Status: design, approved in scope by Anna 2026-12-14 ("build it after the test cleanup lands and
before the anisotropic projections"). Supersedes the archived `codex/jaxstro-foundation-completion`
runtime (linearized / sigma-point / ensemble), which had no error control.

## Problem

Given inputs $x\sim\mathcal N(\mu,\Sigma)$ in $\mathbb R^d$ and a differentiable model
$f:\mathbb R^d\to\mathbb R^m$, return

$$\bar f = \mathbb E[f(x)],\qquad C = \mathbb E[(f-\bar f)(f-\bar f)^{\mathsf T}],$$

each with an error estimate, a status that says whether the requested tolerance was met, and
derivatives of $\bar f$ and $C$ with respect to $\mu$, $\Sigma$ and any parameters of $f$.

Whitening: with $\Sigma = LL^{\mathsf T}$ (Cholesky; a singular or non-symmetric $\Sigma$ is
reported as `INVALID_INPUT`), $x=\mu+Lz$ and $z\sim\mathcal N(0,I_d)$, so every method integrates
$g(z)=f(\mu+Lz)$ against the standard normal.

## Methods (one public entry point)

`propagate(f, GaussianInput(mean, cov), *, method, epsabs, epsrel, max_evaluations)`
returns `PropagationResult(mean, cov, mean_error, cov_error, status, work)`.

| Method | Rule | Error estimate | Natural range |
|---|---|---|---|
| `Linearized()` | $\bar f\approx f(\mu)$, $C\approx J\Sigma J^{\mathsf T}$ | second-order mean term $\tfrac12\operatorname{tr}(H_i\Sigma)=\tfrac12\sum_k \partial^2_{z_k} g_i$ ($d$ Hessian-vector products) | any $d$, nearly linear $f$ |
| `TensorGaussHermite()` | tensor probabilists' Gauss-Hermite, $n$ per axis | difference between $n$ and $2n+1$ points per axis | $d\lesssim4$ |
| `SparseGaussHermite()` | Smolyak combination of nested Genz-Keister rules (1, 3, 9, 19, 35 points) | difference between successive Smolyak levels | $d\lesssim20$, smooth $f$ |
| `ScrambledSobolNormal()` | scrambled Sobol in $[0,1]^d$, $z=\Phi^{-1}(u)$ (reuses `jaxstro.quad` Sobol and scrambles) | standard error over independent scrambles | any $d$, rough $f$ |

All four reuse `jaxstro.quad` where it already has the pieces (`gauss_hermite_nodes`,
`ScrambledSobol`, `LinearMatrixScramble`). Clenshaw-Curtis on $\Phi^{-1}(u)$ is excluded: its
endpoint nodes map to $z=\pm\infty$.

## Non-convergence is reported, not hidden

A moment that does not exist (e.g. $\mathbb E[1/\varpi]$ for a Gaussian parallax, whose density
is non-zero at $\varpi=0$) or that the rule cannot resolve within `max_evaluations` returns
`status = NOT_CONVERGED` with the last estimate and its error, never a silent number. For the
quadrature methods, the indicator is the level-to-level difference failing to fall below the
tolerance; for RQMC, the scramble standard error.

## Derivatives

Fixed-rule replay, as in `jaxstro.quad`: the accepted rule's nodes and weights are constants,
and derivatives flow through $g(z)=f(\mu+Lz)$ and through $L(\Sigma)$ (Cholesky is
differentiable for $\Sigma\succ0$). The derivative is that of the accepted rule, which agrees
with the derivative of the exact moment to the rule's error.

## Validation (frozen before implementation)

Analytic oracles, all in float64:

1. Linear $f=Ax+b$: every method exact to rounding; `Linearized` reports zero second-order term.
2. Quadratic $f=x^{\mathsf T}Ax$: $\bar f=\operatorname{tr}(A\Sigma)+\mu^{\mathsf T}A\mu$,
   $\operatorname{Var}f = 2\operatorname{tr}(A\Sigma A\Sigma)+4\mu^{\mathsf T}A\Sigma A\mu$.
   Gauss-Hermite rules with $n\ge3$ exact to rounding; `Linearized` flags the
   $\operatorname{tr}(A\Sigma)$ bias.
3. Lognormal $f=e^{a^{\mathsf T}x}$: $\bar f=e^{a^{\mathsf T}\mu+\frac12 a^{\mathsf T}\Sigma a}$,
   $\operatorname{Var}f=\bar f^2(e^{a^{\mathsf T}\Sigma a}-1)$; each quadrature method meets
   `epsrel` $=10^{-10}$ and its reported error bounds the true error.
4. $f=\sin x$ (1D): $\bar f=\sin\mu\, e^{-\sigma^2/2}$.
5. $f=1/x$ with $\mu/\sigma=10$ (moment effectively finite to the tolerance) and $\mu/\sigma=1$
   (moment does not exist): the second returns `NOT_CONVERGED` from every method.
6. Gradients of each result in $(\mu,\Sigma)$ against central finite differences, and against the
   analytic derivatives of oracles 2 and 3.
7. `jit`, `vmap` over inputs, and eager agree to $10^{-12}$ relative.

## Open items for Anna

- Genz-Keister node and weight tables: to be taken from Genz & Keister (1996), J. Comput. Appl.
  Math. 71, 299, verified against the paper PDF before use (no recalled values).

## Status (2026-12-15)

Implemented: `Linearized`, `TensorGaussHermite`, `SparseGaussHermite`, `ScrambledSobolNormal`; validation items
1-7 pass (`tests/unit/uncertainty/test_propagate.py`). Default budget
`max_evaluations = 4096`. Genz-Keister nodes verified by their defining property (see the generator script).
