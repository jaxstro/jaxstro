---
title: Block tridiagonal solvers
---

# Block tridiagonal solvers

## Owner import path

`jaxstro.numerics.block_tridiagonal`

## Purpose

Block Thomas elimination and implicit-adjoint reverse differentiation for 1D
coupled systems with `b x b` block structure.

## Public records and callables

`block_tridiagonal_solve(lower, diag, upper, rhs)` and
`block_tridiagonal_solve_transposed(lower, diag, upper, rhs)`.

## Shape and dtype expectations

`lower`, `diag`, and `upper` are floating arrays of shape `(n, b, b)` (`lower[0]`
and `upper[n-1]` lie outside the matrix and are ignored). `rhs` has shape
`(n, b)` or `(n, b, k)` and the solution matches `rhs.shape`.

## JAX transforms and AD classification

Both solvers use fixed-length `lax.scan` sweeps and compose with `jit`, `vmap`,
and `grad`. Reverse-mode differentiation uses a `custom_vjp` implicit adjoint
solving `M^T lam = x_bar` rather than unrolling the elimination loop.

## Failure behavior

Elimination solves each `b x b` block with `jnp.linalg.solve` without pivoting
across blocks, assuming block diagonal dominance or well-conditioned blocks;
singular pivots propagate `NaN`.

## Contract and evidence links

See [](../../20-methods/linear-structure/linear-algebra.md) and the
generated [](../research-infrastructure/contracts.md).

## Canonical import example

```python
from jaxstro.numerics.block_tridiagonal import block_tridiagonal_solve
```
