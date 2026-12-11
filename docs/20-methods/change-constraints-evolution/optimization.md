---
title: Optimization helpers
description: >-
  Gradient descent, Armijo line search, robust residual losses, and explicit
  convergence diagnostics for scientific objectives.
---

## The question this method answers

Given a scalar objective $F(x)$, how can we move parameters toward a smaller
value while retaining enough diagnostics to decide whether the result is
credible? Jaxstro owns small loss, line-search, and stopping mechanics. It does
not own an optimizer stack, parameter schedule, or scientific acceptance policy.

:::{tip}
Use an optimizer library for full training or inference loops. Use these helpers
when a small auditable search, robust residual loss, or common convergence report
is the reusable numerical object.
:::

## Before computation: what should be true?

The objective must return one finite floating scalar for parameter arrays of a
fixed shape. Scales and units must make the residual definition meaningful.
For line search, the proposed direction $p_k$ should be a descent direction:
$\nabla F(x_k)^\mathsf{T}p_k<0$. Tolerances should be tied to a requested
scientific accuracy, not copied from an unrelated problem.

:::{important}
Optimization can only answer the question encoded by the objective. Establish
the parameter representation, bounds or transforms, residual scaling, and
identifiability assumptions before interpreting a minimum.
:::

See [](../../30-representations/parameters-state/parameters-and-transforms.md)
for Jaxstro's parameter bridge and its cached-derived-leaf boundary.

## Define the mathematical objects

Let $x\in\mathbb{R}^n$ be a parameter vector, $F:\mathbb{R}^n\to\mathbb{R}$ a
scalar objective, and $g_k=\nabla F(x_k)$ its gradient. A search direction
$p_k\in\mathbb{R}^n$ specifies the proposed motion, and a positive step length
$\alpha_k$ controls its size.

For residuals $r_i(x)$, the half-squared loss is $\rho(r)=r^2/2$. The Huber loss
is quadratic near zero and linear in the tails. Its value and first derivative
are continuous at $|r|=\delta$, while its second derivative changes there. The
pseudo-Huber loss is the smoother approximation

```{math}
\rho_\delta(r)=\delta^2\left(\sqrt{1+(r/\delta)^2}-1\right).
```

## Derive the method

Steepest descent chooses $p_k=-g_k$, giving

```{math}
:label: eq-gradient-descent
x_{k+1}=x_k-\alpha_k\nabla F(x_k).
```

A step that is too large can increase $F$. Armijo backtracking tests the more
general direction $p_k$ against the sufficient-decrease inequality

```{math}
:label: eq-armijo-decrease
F(x_k + \alpha_k p_k)
\le F(x_k)+c_1\alpha_k\nabla F(x_k)^\mathsf{T}p_k,
\qquad 0<c_1<1.
```

Starting from $\alpha_0$, the tested sequence is
$\alpha_i=\alpha_0\beta^i$ with $0<\beta<1$. The right-hand side decreases
below $F(x_k)$ only for a descent direction.

No single stopping statistic proves convergence. Jaxstro reports three, each a
mixed absolute-relative bound (Hairer, Norsett & Wanner 1993, Sec. II.4) whose
tolerances the caller must supply; there is no default and no hidden floor:

```{math}
:label: eq-optimization-convergence
\lVert x_{k+1}-x_k\rVert_2\le a_x+r_x\lVert x_k\rVert_2,
\qquad
\lVert g_{k+1}\rVert_\infty\le a_g,
\qquad
|F_{k+1}-F_k|\le a_F+r_F|F_k|.
```

$a_x$ is in the units of $x$, $a_g$ in units of $F$ per unit $x$, and $a_F$ in
the units of $F$; they set the resolution where a quantity passes through zero.

The helper declares convergence only when all three inequalities pass.

## What the algorithm actually does

`squared_loss`, `huber_loss`, and `pseudo_huber_loss` act elementwise.
`objective_summary` returns loss, mean loss, RMSE, maximum absolute residual,
and element count; supplied weights multiply squared residuals and their sum is
the normalizer. A mean over zero total weight is undefined, so `mean_loss` and
`rmse` are NaN when the normalizer is not positive.

`armijo_backtracking` evaluates a fixed `max_steps` sequence with `lax.scan` and
records the first accepted candidate in `LineSearchResult(step, value, accepted,
iterations)`. If none passes, it returns the last backtracked candidate with
`accepted=False`. The scan count, not the first acceptance, fixes the executed
trace.

## What JAX differentiates

The smooth losses and diagnostics compose with JAX array transforms. Squared
and pseudo-Huber losses are smooth on their floating domains. Huber is $C^1$
but not $C^2$ at $|r|=\delta$: its gradient is continuous, while its curvature
and Hessian change across the threshold. Armijo's acceptance predicate selects
a discrete branch, so a derivative of the returned step is a derivative of the
selected finite program, not an implicit derivative of an optimum.

:::{warning}
`accepted=True`, a small step, or a small objective change does not establish a
minimum. Inspect gradient size, parameter motion, objective change, non-finite
values, and problem-specific residuals together. Do not differentiate through
the branch-selected line-search result as though it were a smooth optimizer map.
:::

## Using it in Jaxstro

```python
import jax
import jax.numpy as jnp

from jaxstro.numerics.optimization import (
    armijo_backtracking,
    convergence_summary,
)


def objective(x):
    return 0.5 * jnp.sum((x - jnp.array([1.0, -2.0])) ** 2)


x = jnp.array([4.0, 1.0])
grad = jax.grad(objective)(x)
search = armijo_backtracking(objective, x, -grad, grad, max_steps=12)
x_new = x + search.step * (-grad)
diagnostics = convergence_summary(
    x_new=x_new,
    x_old=x,
    grad=jax.grad(objective)(x_new),
    loss_new=objective(x_new),
    loss_old=objective(x),
    step_rtol=1e-8,
    step_atol=1e-12,
    grad_atol=1e-8,
    loss_rtol=1e-12,
    loss_atol=0.0,
)
```

The parameter arrays and direction must share a shape. `f` returns a scalar;
`max_steps` and `f` are static when the line search is itself JIT-compiled.
Diagnostics reduce array inputs to scalar JAX arrays.

## How to audit the result

First verify the gradient against a central finite difference along at least one
declared direction. Confirm $g_k^\mathsf{T}p_k<0$, reproduce every tested Armijo
inequality, and retain `accepted` and `iterations`. Run from multiple initial
conditions when local minima are possible. Refine all three convergence
tolerances and check that the scientifically relevant outputs remain stable.
For robust losses, finite-difference the Huber gradient from both sides of the
threshold to verify first-derivative continuity, and keep curvature or Hessian
probes away from $|r|=\delta$. Include outliers large enough to exercise the
tails; use pseudo-Huber when a smoother curvature contract is required.

Executable method audits are indexed in [](../../60-validation/methods/validation-methods.md).

## Where the claim stops

These helpers do not prove convexity, uniqueness, identifiability, global
optimality, or posterior correctness. They do not manage PyTrees, constraints,
optimizer state, batching policy, or second-order solves. A converged numerical
summary supports only the tested objective and representation.

## Connected ideas

:::{seealso}
Build the mathematical context with
[](../../10-foundations/models-and-computation/models-inference-information.md),
connect parameters to
[](../../30-representations/parameters-state/parameters-and-transforms.md),
check the exact owner surface in [](../../50-api/change-constraints/optimization.md),
and calibrate evidence with [](../../60-validation/validation.md). Derivative
products used by curvature methods are in [](./autodiff.md).
:::
