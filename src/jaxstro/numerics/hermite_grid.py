# src/jaxstro/numerics/hermite_grid.py
"""C1 tensor-product cubic Hermite interpolation on a regular (rectilinear) grid.

The interpolant in each cell is the tensor product of the 1D cubic Hermite
bases. It is built from the node values and the node derivatives of every
order-one mixed combination (f, f_x, f_y, f_xy, ... in d dimensions), so it
reproduces the nodes exactly and its first derivatives are continuous across
cell faces. The node derivatives are fixed data computed once from the node
values, one axis at a time:

- ``"pchip"``: the PCHIP limiter of ``jaxstro.numerics.interpolation.pchip_slopes``
  (Fritsch & Carlson 1980). Monotone along each axis, no overshoot; the slope is
  zero at a local extremum, so the interpolation error there is O(h^2) instead
  of O(h^4)-per-cell-smooth.
- ``"central"``: three-point finite-difference slopes on the non-uniform axis
  (second-order accurate, one-sided at the two ends). Exact for quadratics along
  each axis; it can overshoot near a step in the data.

The mixed derivatives are the slope operator applied successively along the
remaining axes. All of this is data, so ``jax.grad`` of the interpolant with
respect to the query point is the exact derivative of the piecewise cubic.

Boundary: ``"nan"`` returns NaN for a query outside the grid box (the gradient
stays finite inside the box); ``"clamp"`` evaluates at the nearest box face.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from .interpolation import pchip_slopes

_SLOPES = ("pchip", "central")
_BOUNDARY = ("nan", "clamp")


def _central_slopes(x: Float[Array, " n"], y: Float[Array, "..."], axis: int):
    """Three-point non-uniform slopes along ``axis``; one-sided at both ends."""
    ym = jnp.moveaxis(y, axis, -1)
    h = jnp.diff(x)
    d = jnp.diff(ym, axis=-1) / h
    if x.shape[0] == 2:
        out = jnp.concatenate([d, d], axis=-1)
        return jnp.moveaxis(out, -1, axis)
    hp, hn = h[:-1], h[1:]
    interior = (hn * d[..., :-1] + hp * d[..., 1:]) / (hp + hn)
    left = ((2.0 * h[0] + h[1]) * d[..., 0] - h[0] * d[..., 1]) / (h[0] + h[1])
    right = ((2.0 * h[-1] + h[-2]) * d[..., -1] - h[-1] * d[..., -2]) / (h[-1] + h[-2])
    out = jnp.concatenate([left[..., None], interior, right[..., None]], axis=-1)
    return jnp.moveaxis(out, -1, axis)


def hermite_grid_nodes(
    points: tuple[Float[Array, " n"], ...],
    values: Float[Array, "..."],
    *,
    slopes: str = "pchip",
) -> Float[Array, "..."]:
    """Node data of the C1 tensor Hermite interpolant.

    Returns an array of shape ``values.shape + (2**d,)`` where ``d`` is the grid
    rank. Entry ``[i0, ..., i_{d-1}, s]`` with ``s = sum_k b_k 2**k`` is the
    mixed derivative that differentiates once along each axis ``k`` with
    ``b_k = 1`` (so ``s = 0`` is the value).
    """
    if slopes not in _SLOPES:
        raise ValueError(f"slopes must be one of {_SLOPES}, got {slopes!r}")
    axes = tuple(jnp.asarray(a) for a in points)
    vals = jnp.asarray(values)
    if vals.ndim != len(axes):
        raise ValueError("hermite_grid_nodes values rank must equal the number of axes")
    for k, a in enumerate(axes):
        if a.ndim != 1 or a.shape[0] < 2 or vals.shape[k] != a.shape[0]:
            raise ValueError("hermite_grid_nodes axes must be 1D, length >= 2, matching values")
    data = vals[..., None]
    for k, a in enumerate(axes):
        if slopes == "pchip":
            s = pchip_slopes(a, data, axis=k)
        else:
            s = _central_slopes(a, data, k)
        data = jnp.concatenate([data, s], axis=-1)
    return data


def _basis(t: Float[Array, ""], h: Float[Array, ""]) -> Float[Array, "2 2"]:
    """Hermite weights W[node, type]: type 0 multiplies the value, 1 the slope."""
    t2, t3 = t * t, t * t * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = (t3 - 2.0 * t2 + t) * h
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = (t3 - t2) * h
    return jnp.array([[h00, h10], [h01, h11]])


def hermite_grid_eval(
    points: tuple[Float[Array, " n"], ...],
    nodes: Float[Array, "..."],
    xi: Float[Array, "... ndim"],
    *,
    boundary: str = "nan",
) -> Float[Array, "..."]:
    """Evaluate the interpolant of :func:`hermite_grid_nodes` at ``xi`` (``... x ndim``)."""
    if boundary not in _BOUNDARY:
        raise ValueError(f"boundary must be one of {_BOUNDARY}, got {boundary!r}")
    axes = tuple(jnp.asarray(a) for a in points)
    return _eval_core(axes, jnp.asarray(nodes), jnp.asarray(xi), boundary=boundary)


@partial(jax.jit, static_argnames=("boundary",))
def _eval_core(axes, nodes, xi, *, boundary):
    nd = len(axes)
    shape = xi.shape[:-1]
    flat = xi.reshape((-1, nd))

    def one(x):
        outside = jnp.zeros((), dtype=bool)
        idxs, mats = [], []
        for k in range(nd):
            ax = axes[k]
            outside = outside | (x[k] < ax[0]) | (x[k] > ax[-1])
            # where, not clip: jnp.clip splits the gradient at a tie, halving it at an edge node
            xc = jnp.where(x[k] < ax[0], ax[0], jnp.where(x[k] > ax[-1], ax[-1], x[k]))
            i = jnp.clip(jnp.searchsorted(ax, xc, side="right") - 1, 0, ax.shape[0] - 2)
            h = ax[i + 1] - ax[i]
            idxs.append(i.astype(jnp.int32))
            mats.append(_basis((xc - ax[i]) / h, h))
        block = jax.lax.dynamic_slice(
            nodes, tuple(idxs) + (jnp.int32(0),), (2,) * nd + (2**nd,)
        )
        block = block.reshape((2,) * nd + (2,) * nd)
        perm = tuple(range(nd)) + tuple(2 * nd - 1 - k for k in range(nd))
        block = jnp.transpose(block, perm)
        letters = "abcdefgh"[: 2 * nd]
        node_l, type_l = letters[:nd], letters[nd:]
        spec = (
            letters
            + ","
            + ",".join(node_l[k] + type_l[k] for k in range(nd))
            + "->"
        )
        val = jnp.einsum(spec, block, *mats)
        return jnp.where(outside, jnp.nan, val) if boundary == "nan" else val

    out = jax.vmap(one)(flat)
    return out.reshape(shape)


def hermite_grid_interp(
    points: tuple[Float[Array, " n"], ...],
    values: Float[Array, "..."],
    xi: Float[Array, "... ndim"],
    *,
    slopes: str = "pchip",
    boundary: str = "nan",
) -> Float[Array, "..."]:
    """C1 tensor Hermite interpolation of ``values`` on the grid ``points`` at ``xi``.

    Convenience form that builds the node data on every call; for repeated
    queries build :func:`hermite_grid_nodes` once and call :func:`hermite_grid_eval`.
    """
    nodes = hermite_grid_nodes(points, values, slopes=slopes)
    return hermite_grid_eval(points, nodes, xi, boundary=boundary)


__all__ = ["hermite_grid_eval", "hermite_grid_interp", "hermite_grid_nodes"]
