"""Sum over the accepted regions of an adaptive rule, at a cost set by their number.

An adaptive controller stores its accepted regions in the first ``count`` slots of
fixed-capacity arrays. The replay derivative is a sum over those regions. A loop of
``count`` iterations (a ``while_loop``) evaluates only them, but JAX cannot
reverse-differentiate a loop whose trip count is traced; a loop over every slot
with the empty ones masked can be reversed, but costs the capacity, not the work.

``accepted_region_sum`` is a JAX primitive whose derivative rules are again
accepted-region sums, so every derivative, of any order and in either mode, is a
loop over the same ``count`` regions:

- value: ``S(p, l) = sum_{i < count} term(i, p, l)``, with ``term`` linear in
  ``l`` (``l`` is empty for an ordinary sum);
- forward mode: ``dS = sum_{i < count} jvp(term_i)(p, l; dp, dl)``, a sum linear
  in ``(dp, dl)``;
- reverse mode: JAX transposes that tangent sum, and its transpose is
  ``sum_{i < count} vjp(term_i)(p, l)(ct)``, again an accepted-region sum;
- ``vmap``: one sum to the largest ``count`` in the batch, each member's terms
  beyond its own ``count`` replaced by zero (what ``vmap`` of a ``while_loop``
  does).

Each derivative is the same sum of the same per-region terms as the derivative of
the masked sum over every slot; only the empty slots' zero terms are gone, so the
results agree to rounding (the order of the additions differs).

``jax.custom_jvp`` cannot express this (JAX would transpose its tangent, through
the loop), nor ``jax.custom_vjp`` (no forward mode), nor
``jax.custom_derivatives.linear_call`` (no batching rule, and no derivative in
its residual inputs, which second derivatives need). The primitive uses JAX's
extension interface (``jax.extend.core.Primitive`` and the rule tables of
``jax.interpreters``).
"""

from functools import partial

import jax
import jax.numpy as jnp
from jax.extend.core import Primitive
from jax.interpreters import ad, batching, mlir
from jax.tree_util import tree_flatten, tree_map, tree_unflatten

accepted_region_sum_p = Primitive("accepted_region_sum")
accepted_region_sum_p.multiple_results = True


def accepted_region_sum(term, count, primal, linear=()):
    """``sum_{i < count} term(i, primal, linear)`` for a traced integer ``count``.

    ``term(i, primal, linear)`` returns a pytree of arrays and must be linear in
    ``linear`` (empty for an ordinary sum). It must close over no traced value:
    every array it reads comes through ``primal`` or ``linear``. Its value and
    every derivative are loops over ``count`` terms (see the module docstring).
    Under ``vmap`` a member whose ``count`` is below the batch's largest also
    evaluates ``term`` at its indices ``i >= count`` and discards the result:
    ``term`` and its derivatives must be finite there.
    """
    count = jnp.asarray(count, dtype=jnp.int32)
    primal_flat, primal_tree = tree_flatten(primal)
    linear_flat, linear_tree = tree_flatten(linear)
    shapes = jax.eval_shape(
        term,
        jax.ShapeDtypeStruct((), jnp.int32),
        tree_map(
            lambda x: jax.ShapeDtypeStruct(jnp.shape(x), jnp.result_type(x)), primal
        ),
        tree_map(
            lambda x: jax.ShapeDtypeStruct(jnp.shape(x), jnp.result_type(x)), linear
        ),
    )
    out_shapes, out_tree = tree_flatten(shapes)
    out_flat = accepted_region_sum_p.bind(
        count,
        *primal_flat,
        *linear_flat,
        term=term,
        primal_tree=primal_tree,
        linear_tree=linear_tree,
        out_tree=out_tree,
        out_avals=tuple(jax.core.ShapedArray(s.shape, s.dtype) for s in out_shapes),
    )
    return tree_unflatten(out_tree, out_flat)


def _split(args, primal_tree, linear_tree):
    count, *flat = args
    primal = tree_unflatten(primal_tree, flat[: primal_tree.num_leaves])
    linear = tree_unflatten(linear_tree, flat[primal_tree.num_leaves :])
    return count, primal, linear


def _impl(*args, term, primal_tree, linear_tree, out_tree, out_avals):
    count, primal, linear = _split(args, primal_tree, linear_tree)
    zero = tree_unflatten(out_tree, [jnp.zeros(a.shape, a.dtype) for a in out_avals])

    def add_region(i, total):
        return tree_map(jnp.add, total, term(i, primal, linear))

    return tree_flatten(jax.lax.fori_loop(0, count, add_region, zero))[0]


def _abstract_eval(*_args, out_avals, **_params):
    return list(out_avals)


def _restricted(term, primal_tree, linear_tree, positions):
    """``term`` as a function of the flat ``(primal, linear)`` leaves at
    ``positions``, the others held at their values in ``base``."""

    def at(i, base, values):
        replaced = dict(zip(positions, values))
        merged = [replaced.get(k, leaf) for k, leaf in enumerate(base)]
        primal = tree_unflatten(primal_tree, merged[: primal_tree.num_leaves])
        linear = tree_unflatten(linear_tree, merged[primal_tree.num_leaves :])
        return term(i, primal, linear)

    return at


def _is_zero(tangent) -> bool:
    return type(tangent) is ad.Zero or (
        getattr(tangent, "dtype", None) == jax.dtypes.float0
    )


def _jvp(primals, tangents, *, term, primal_tree, linear_tree, out_tree, out_avals):
    params = dict(
        term=term,
        primal_tree=primal_tree,
        linear_tree=linear_tree,
        out_tree=out_tree,
        out_avals=out_avals,
    )
    out = accepted_region_sum_p.bind(*primals, **params)
    count, *base = primals
    # Only the perturbed leaves are differentiated: a leaf with a symbolic zero
    # tangent enters the tangent sum as a constant.
    live = tuple(k for k, t in enumerate(tangents[1:]) if not _is_zero(t))
    if not live:
        return out, [ad.Zero(a.to_tangent_aval()) for a in out_avals]
    at = _restricted(term, primal_tree, linear_tree, live)

    def term_jvp(i, base, tangent):
        return jax.jvp(
            lambda *values: at(i, base, values),
            tuple(base[k] for k in live),
            tuple(tangent),
        )[1]

    tangent_out = accepted_region_sum(
        term_jvp, count, tuple(base), tuple(tangents[1 + k] for k in live)
    )
    return out, tree_flatten(tangent_out)[0]


def _transpose(cts, *args, term, primal_tree, linear_tree, out_tree, out_avals):
    count, *base = args
    n_primal = primal_tree.num_leaves
    if ad.is_undefined_primal(count) or any(
        ad.is_undefined_primal(leaf) for leaf in base[:n_primal]
    ):
        raise ValueError("an accepted-region sum is linear only in its linear inputs")
    positions = tuple(
        k
        for k, leaf in enumerate(base)
        if k >= n_primal and ad.is_undefined_primal(leaf)
    )
    no_cotangent = [None] * len(args)
    if not positions or all(type(ct) is ad.Zero for ct in cts):
        return no_cotangent
    # The term is linear in its linear inputs, so its transpose does not depend
    # on the point: the undefined ones are linearized at zero.
    point = [
        jnp.zeros(leaf.aval.shape, leaf.aval.dtype)
        if ad.is_undefined_primal(leaf)
        else leaf
        for leaf in base
    ]
    at = _restricted(term, primal_tree, linear_tree, positions)

    def term_vjp(i, point, cotangent):
        _, pullback = jax.vjp(
            lambda *values: at(i, point, values), *(point[k] for k in positions)
        )
        return pullback(tree_unflatten(out_tree, list(cotangent)))

    cts = tuple(ad.instantiate_zeros(ct) for ct in cts)
    transposed = accepted_region_sum(term_vjp, count, tuple(point), cts)
    cotangents = dict(zip(positions, transposed))
    return [None] + [cotangents.get(k) for k in range(len(base))]


def _batch(args, dims, *, term, primal_tree, linear_tree, out_tree, out_avals):
    count, primal, linear = _split(args, primal_tree, linear_tree)
    count_dim, primal_dims, linear_dims = _split(dims, primal_tree, linear_tree)
    if count_dim is None:

        def batched_term(i, primal, linear):
            return jax.vmap(partial(term, i), in_axes=(primal_dims, linear_dims))(
                primal, linear
            )

        out = accepted_region_sum(batched_term, count, primal, linear)
    else:

        def batched_term(i, counts_and_primal, linear):
            counts, primal = counts_and_primal

            def member(member_count, primal, linear):
                return tree_map(
                    lambda x: jnp.where(i < member_count, x, jnp.zeros_like(x)),
                    term(i, primal, linear),
                )

            return jax.vmap(member, in_axes=(count_dim, primal_dims, linear_dims))(
                counts, primal, linear
            )

        out = accepted_region_sum(batched_term, jnp.max(count), (count, primal), linear)
    out_flat = tree_flatten(out)[0]
    return out_flat, [0] * len(out_flat)


accepted_region_sum_p.def_impl(_impl)
accepted_region_sum_p.def_abstract_eval(_abstract_eval)
mlir.register_lowering(
    accepted_region_sum_p, mlir.lower_fun(_impl, multiple_results=True)
)
ad.primitive_jvps[accepted_region_sum_p] = _jvp
ad.primitive_transposes[accepted_region_sum_p] = _transpose
batching.primitive_batchers[accepted_region_sum_p] = _batch


__all__: list[str] = []
