---
title: Tensor-product Hermite grid interpolation
---

# Tensor-product Hermite grid interpolation

## Owner import path

`jaxstro.numerics.hermite_grid`

## Purpose

C1 tensor-product cubic Hermite interpolation on rectilinear grids, storing
node values and mixed partial derivatives once for repeated queries.

## Public records and callables

`hermite_grid_nodes(points, values, *, slopes="pchip")`,
`hermite_grid_eval(points, nodes, xi, *, boundary="nan")`, and
`hermite_grid_interp(points, values, xi, *, slopes="pchip", boundary="nan")`.

## Shape and dtype expectations

`points` is a tuple of `d` strictly increasing 1D coordinate arrays matching the
leading dimensions of `values` (`ndim == d`). `hermite_grid_nodes` returns shape
`values.shape + (2**d,)`; `xi` has trailing shape `(..., d)` and outputs carry
the leading query shape `xi.shape[:-1]`.

## JAX transforms and AD classification

`hermite_grid_eval` is JIT-compiled with static `boundary` and supports
`vmap` and `jax.grad` with respect to query coordinates `xi` inside the grid
box. Node derivatives are C1 across interior cell faces; `slopes` and
`boundary` are static.

## Failure behavior

Invalid `slopes`, `boundary`, rank, or axis lengths raise `ValueError` eagerly.
With `boundary="nan"`, queries outside the grid box return `NaN`; with
`boundary="clamp"`, queries evaluate at the nearest box face.

## Contract and evidence links

See [](../../20-methods/approximation-integration/interpolation.md) and the
generated [](../research-infrastructure/contracts.md).

## Canonical import example

```python
from jaxstro.numerics.hermite_grid import hermite_grid_eval, hermite_grid_nodes
```
