"""Unbiased gradients of expectations over discrete labels (measure-valued derivatives).

A forward model often draws a discrete label per object, ``c_i ~ Categorical(p_i(theta))``
(binary or single, population component, ...), and returns an observable ``g`` of the
whole labelled sample. The labels have no pathwise derivative, but the derivative of the
expectation over them is exact and simple. For independent labels,

    d/dtheta E[g] = E[ dg/dtheta |_labels ]
                    + sum_i sum_k (dp_ik/dtheta) E[ g(c_i <- k) - g(c) ],

where ``g(c_i <- k)`` replaces only label ``i``. This is the measure-valued (weak)
derivative of a categorical law (Pflug 1996; Mohamed et al. 2020, JMLR 21, 132, Sec. 6),
also called coupled single-object replacement. It is unbiased for ANY observable,
including non-additive ones (pair statistics, ranks, minimum spanning trees), and its
variance does not grow as a sigmoid temperature is lowered because there is none.

The functions here return a scalar *surrogate* ``s`` whose value is ``g(c)`` and whose
first derivative is the estimator above, so ``jax.grad`` of ``s`` gives the unbiased
gradient for this realization of the labels. Higher derivatives of ``s`` are not
estimators of anything and are unsupported.

Cost: the replacement term evaluates ``g`` ``N K`` times. ``probes`` estimates the
sum over objects from ``P`` indices drawn uniformly with replacement, scaled by
``N / P``; it stays unbiased and costs ``P K`` evaluations.
"""

from __future__ import annotations

from typing import Callable, Optional

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

__all__ = ["bernoulli_label_surrogate", "categorical_label_surrogate"]


def categorical_label_surrogate(
    observable: Callable[[Int[Array, "N"]], Float[Array, ""]],
    probs: Float[Array, "N K"],
    labels: Int[Array, "N"],
    *,
    probes: Optional[Int[Array, "P"]] = None,
) -> Float[Array, ""]:
    """Surrogate for ``E[observable(labels)]`` over independent categorical labels.

    Args:
        observable: Scalar function of the integer labels ``(N,)``. It may close over
            other differentiable quantities; their pathwise derivatives pass through.
        probs: Label probabilities ``(N, K)``, rows summing to one, differentiable in
            the parameters.
        labels: The drawn labels ``(N,)`` in ``[0, K)``; carry no derivative.
        probes: Optional object indices ``(P,)`` drawn uniformly with replacement from
            ``[0, N)`` independently of the labels. ``None`` uses every object.

    Returns:
        Scalar equal in value to ``observable(labels)`` whose gradient is the unbiased
        measure-valued estimator of ``d/dtheta E[observable]`` (module docstring).
    """
    labels = jax.lax.stop_gradient(jnp.asarray(labels))
    n, k = probs.shape
    value = observable(labels)
    base = jax.lax.stop_gradient(value)
    idx = jnp.arange(n) if probes is None else jnp.asarray(probes)
    scale = 1.0 if probes is None else n / idx.shape[0]

    def replaced(i):
        return jax.vmap(lambda c: observable(labels.at[i].set(c)))(jnp.arange(k))

    deltas = jax.lax.stop_gradient(jax.vmap(replaced)(idx) - base)  # (P, K)
    p = probs[idx]
    term = scale * jnp.sum(deltas * (p - jax.lax.stop_gradient(p)))
    return value + term


def bernoulli_label_surrogate(
    observable: Callable[[Int[Array, "N"]], Float[Array, ""]],
    probs: Float[Array, "N"],
    labels: Int[Array, "N"],
    *,
    probes: Optional[Int[Array, "P"]] = None,
) -> Float[Array, ""]:
    """:func:`categorical_label_surrogate` for binary labels with ``P(label=1) = probs``.

    The gradient is ``dg/dtheta|_labels + sum_i (dp_i/dtheta) [g(c_i<-1) - g(c_i<-0)]``.
    """
    probs = jnp.asarray(probs)
    return categorical_label_surrogate(
        observable, jnp.stack([1.0 - probs, probs], axis=-1), labels, probes=probes
    )
