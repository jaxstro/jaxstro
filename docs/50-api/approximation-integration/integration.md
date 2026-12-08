---
title: Legacy sampled-integration import path
---

# Legacy sampled-integration import path

```{important}
`jaxstro.quad` is the canonical owner. `jaxstro.numerics.integration` has been
removed; update imports using the mapping below.
```

| Legacy name | Canonical name |
| --- | --- |
| `jaxstro.numerics.integration.trapz` | `jaxstro.quad.trapezoid` |
| `jaxstro.numerics.integration.cumulative_trapz` | `jaxstro.quad.cumulative_trapezoid` |
| `jaxstro.numerics.integration.simpson` | `jaxstro.quad.simpson` |
| `jaxstro.numerics.integration.cumulative_simpson` | `jaxstro.quad.cumulative_simpson` |

Use the [Jaxstro quadrature foundation](./quad.md) for the current API.
