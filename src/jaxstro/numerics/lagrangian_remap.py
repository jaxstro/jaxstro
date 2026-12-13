r"""Split and merge of cells on a one-dimensional Lagrangian (mass-coordinate) mesh.

A Lagrangian mesh is labelled by enclosed mass. Changing its resolution means splitting a
cell into two children or merging neighbours into one, and moving the conserved contents
with them. This module owns that operation and nothing physical: no refinement criterion,
no equation of state, no field names. Consumers (hydrax for shock refinement, stellax for
MESA's mesh plan) supply the criterion and decide which fields are extensive.

**Half cells.** Every old cell ``i`` is cut at its half-mass point into two half cells,
numbered ``2i`` and ``2i + 1``. A new cell is a contiguous run of half cells, so its
boundaries lie on old faces or on old half-mass points, which is MESA's rule
(``max_num_subcells = 2``). The run is the plan; the transfer sums the contents of the half
cells it covers. A plan may instead use ``subcells = 4`` equal-mass parts per old cell,
which lets a half cell be halved again (MESA's surface pass does this). Cells are ordered
centre-out (index 0 is the innermost cell) and the mesh
carries all ``n + 1`` faces, the inner one included.

1. **Plan.** A :class:`RemapPlan` gives, for each new slot, the first half cell and the
   number of half cells (``start``, ``length``). Runs tile the old mesh in order. Static
   capacity, so it traces under ``jit``. :func:`plan_from_actions` builds one from per-cell
   actions (keep, split in two, merge with the right neighbour); :func:`fixed_count_plan`
   chooses equal numbers of splits and merges, so array shapes never change. A caller with
   its own planner (stellax's MESA walk) builds a :class:`RemapPlan` directly.
2. **Transfer.** :func:`apply_plan` moves the faces, the masses and every extensive field.
   A run of whole old cells is a sum of old totals, so a kept cell (one whole cell) is a
   gather and is bitwise unchanged, and a merge is a plain sum. A run that starts or ends
   on a half-mass point sums half-cell contents.

The half-cell contents of an extensive field :math:`Q = \bar q\,\Delta m` use a linear
reconstruction of the specific value in mass, :math:`q(m) = \bar q + s\,(m - m_c)`. The
inner half holds

.. math:: Q_L = \tfrac12 Q - \tfrac18 s\,\Delta m^2, \qquad Q_R = Q - Q_L,

which is an equal share when :math:`s = 0` (piecewise-constant: children carry their
parent's specific values, MESA's rule). The outer half is the difference, so the two halves
sum to the parent to rounding. The half-mass face uses the same rule on the volume
coordinate: with :math:`\Delta\xi` the cell's extent in a coordinate in which volume is
linear (:math:`\xi = r^3` in spherical symmetry, :math:`\xi = x` in slab symmetry), the
inner half spans :math:`\tfrac12\Delta\xi - \tfrac18 s_v\,\Delta m^2`, with :math:`s_v` the
slope of the specific extent :math:`\Delta\xi/\Delta m`.

**Derivatives.** The plan is integer data and carries no derivative. A gradient through a
run that regrids records the plans in the forward pass and replays them unchanged (the
plan is the frozen hierarchy). :func:`apply_plan` is then a fixed composition of gathers,
sums and products, smooth in the faces, masses and fields. :func:`limited_slopes` is
piecewise smooth; its derivative is that of the selected limiter branch.
:func:`smooth_slopes` has no branch, so the transfer is smooth in the state everywhere.
:func:`gated_slopes` has none either (C^2) and never makes a new extremum;
:func:`albada_gated_slopes` neither, and keeps second order beside a jump.
:func:`zero_sum_slopes` keeps that property for fractions that sum to one.

**Provenance.** The split/merge structure (cuts at old faces and half-mass points, merges of
whole cells, exact copy of cells that need no change) follows the description of MESA's
mesh adjustment in Paxton et al. (2011, ApJS 192, 3) and the stellax design note
``stellax/docs/plans/2026-10-02-mesh-split-merge-design.md`` section 5. No MESA source code
was used. The half-cell share is derived above; the limiter is the monotonised central
limiter of van Leer (1977, J. Comput. Phys. 23, 276); the smooth limiter is eq (37) of
van Albada, van Leer & Roberts (1982, A&A 108, 76). The gated limiter is constructed here
(2026-10-23, for stellax's mass fractions; its bounds are derived in its docstring): the
central slope times the quintic smoothstep of 2ab / (a^2 + b^2), and the projection of
:func:`zero_sum_slopes` (also constructed here, 2026-10-23) moves each slope in proportion to
its own size. :func:`albada_gated_slopes` (constructed here, 2026-10-23) is eq (37) at
eps -> 0 times the same smoothstep of the smaller difference over the round-off floor.
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int

__all__ = [
    "KEEP",
    "MERGE_RIGHT",
    "SPLIT",
    "RemapPlan",
    "plan_from_actions",
    "fixed_count_plan",
    "limited_slopes",
    "smooth_slopes",
    "gated_slopes",
    "albada_gated_slopes",
    "zero_sum_slopes",
    "face_values",
    "apply_plan",
    "cut_face_values",
    "apply_cuts",
]

# Actions on old cells, for plan_from_actions.
KEEP = 0
SPLIT = 1
MERGE_RIGHT = 2


class RemapPlan(eqx.Module):
    """The integer record of one regrid: which half cells each new cell is made of.

    Old cell ``i`` consists of sub-cells ``k i .. k i + k - 1`` of equal mass, with
    ``k = subcells`` (2 by default: half cells ``2i`` inner and ``2i + 1`` outer).

    Attributes:
        start: first sub-cell of each new slot.
        length: number of sub-cells in each new slot; ``0`` marks an empty slot.
        n_active: number of new cells, including any that did not fit the capacity, so a
            caller detects an overflow by ``n_active > capacity``.
        max_length: static bound on ``length`` (``2 * subcells`` allows a merge of two
            whole cells).
        subcells: static number of equal-mass sub-cells per old cell. 2 is MESA's
            ``max_num_subcells``; 4 lets a half cell be halved again, which MESA's surface
            pass does (stellax, 2026-10-03: one face in 230,000 over a 1 Msun PMS-TAMS run,
            at the quarter point of the surface cell).

    Active slots come first and tile the old mesh in order:
    ``start[k + 1] = start[k] + length[k]``, ``start[0] = 0``. :meth:`is_valid` checks it.
    The plan has no floating-point content, so applying a recorded plan again in a replay
    reproduces the same topology change exactly.
    """

    start: Int[Array, " capacity"]
    length: Int[Array, " capacity"]
    n_active: Int[Array, ""]
    max_length: int = eqx.field(static=True, default=4)
    subcells: int = eqx.field(static=True, default=2)

    @property
    def capacity(self) -> int:
        return self.start.shape[0]

    @property
    def is_copy(self) -> Bool[Array, " capacity"]:
        """Slots that are one whole old cell, transferred bitwise."""
        k = self.subcells
        return (self.length == k) & (self.start % k == 0)

    @property
    def is_split(self) -> Bool[Array, " capacity"]:
        """Slots that are part of one old cell: a child of a split."""
        first = self.start // self.subcells
        last = (self.start + self.length - 1) // self.subcells
        return (self.length > 0) & (self.length < self.subcells) & (last == first)

    @property
    def is_merge(self) -> Bool[Array, " capacity"]:
        """Slots that contain parts of more than one old cell."""
        first = self.start // self.subcells
        last = (self.start + self.length - 1) // self.subcells
        return (self.length > 0) & (last > first)

    def is_valid(self, n_old: int) -> Bool[Array, ""]:
        """Whether the active runs tile ``n_old`` cells exactly and respect ``max_length``."""
        active = self.length > 0
        count = jnp.sum(active)
        ordered = jnp.all(active[:-1] | ~active[1:])
        end = self.start + self.length
        chained = jnp.all(jnp.where(active[1:], self.start[1:] == end[:-1], True))
        total = jnp.sum(self.length) == self.subcells * n_old
        bounded = jnp.all(self.length <= self.max_length)
        fits = self.n_active == count
        return ordered & chained & total & bounded & fits & (self.start[0] == 0)


def plan_from_actions(action: Int[Array, " n"], capacity: int) -> RemapPlan:
    """Build the plan for per-cell actions.

    Args:
        action: one of :data:`KEEP`, :data:`SPLIT`, :data:`MERGE_RIGHT` per old cell. A
            :data:`MERGE_RIGHT` cell absorbs its right neighbour, which must be
            :data:`KEEP` and must exist (the last cell cannot merge right). These
            preconditions are the caller's; :func:`fixed_count_plan` guarantees them.
        capacity: static number of new slots. Cells beyond it are dropped and
            ``n_active`` reports the produced count.

    New positions come from an exclusive cumulative sum of the per-cell emit counts (1
    kept, 2 split, 1 for a merge's left cell, 0 for the cell it absorbs).
    """
    action = jnp.asarray(action, dtype=jnp.int32)
    n = action.shape[0]
    absorbed = jnp.concatenate([jnp.zeros(1, bool), action[:-1] == MERGE_RIGHT])
    emit = jnp.where(absorbed, 0, jnp.where(action == SPLIT, 2, 1))
    first = jnp.cumsum(emit) - emit
    half = 2 * jnp.arange(n, dtype=jnp.int32)
    first_len = jnp.where(action == SPLIT, 1, jnp.where(action == MERGE_RIGHT, 4, 2))
    slot1 = jnp.where(emit > 0, first, capacity)
    slot2 = jnp.where(emit == 2, first + 1, capacity)
    start = jnp.zeros(capacity, jnp.int32)
    length = jnp.zeros(capacity, jnp.int32)
    start = start.at[slot1].set(half, mode="drop").at[slot2].set(half + 1, mode="drop")
    length = length.at[slot1].set(first_len, mode="drop").at[slot2].set(1, mode="drop")
    return RemapPlan(start=start, length=length, n_active=jnp.sum(emit))


def fixed_count_plan(
    split_score: Float[Array, " n"],
    merge_score: Float[Array, " n_minus_1"],
    split_threshold: float | Float[Array, ""],
    merge_threshold: float | Float[Array, ""],
    max_changes: int,
    split_eligible: Bool[Array, " n"] | None = None,
    merge_eligible: Bool[Array, " n_minus_1"] | None = None,
    size: Float[Array, " n"] | None = None,
    max_ratio: float | None = None,
) -> RemapPlan:
    """Choose splits and merges in equal number, so the cell count is unchanged.

    A cell is a split candidate when its ``split_score`` exceeds ``split_threshold``. A
    neighbour pair ``(i, i + 1)`` is a merge candidate when its ``merge_score`` is below
    ``merge_threshold``, neither cell is a split candidate, and the pair's score is a strict
    local minimum among the overlapping pairs ``(i - 1, i)`` and ``(i + 1, i + 2)``, ordered
    by score and then by index (an equal score goes to the left pair). The local-minimum rule
    makes the chosen merges disjoint without a sequential walk. Separate thresholds give the
    hysteresis that stops a cell being split and merged on alternate regrids.

    With ``size`` and ``max_ratio`` (MESA uses 2.5 on ``dq``): a cell larger than
    ``max_ratio`` times either neighbour is a split candidate ahead of every scored one, and
    a pair is not merged if the merged cell would exceed ``max_ratio`` times either outer
    neighbour.

    ``k = min(#split candidates, #merge candidates, max_changes)``; the ``k`` most demanding
    splits and the ``k`` smallest merge scores are applied. Every other cell is kept, and
    :func:`apply_plan` copies it bitwise.

    Args:
        split_score: per-cell refinement demand (a usage, a gradient, a shock sensor).
        merge_score: per-pair coarsening allowance (smaller merges first).
        split_threshold, merge_threshold: candidate thresholds.
        max_changes: static upper bound on splits (and on merges) per regrid.
        split_eligible, merge_eligible: optional masks; ``False`` excludes a cell or pair
            (a pinned face, a sink cell, a boundary).
        size, max_ratio: optional cell-ratio limit (both or neither).

    Returns:
        A :class:`RemapPlan` with capacity equal to the old cell count.
    """
    split_score = jnp.asarray(split_score, dtype=float)
    merge_score = jnp.asarray(merge_score, dtype=float)
    n = split_score.shape[0]
    if merge_score.shape != (n - 1,):
        raise ValueError(
            f"merge_score must have shape ({n - 1},), got {merge_score.shape}"
        )
    if not 0 < max_changes <= n // 2:
        raise ValueError(f"max_changes must lie in [1, {n // 2}], got {max_changes}")
    if (size is None) != (max_ratio is None):
        raise ValueError("size and max_ratio must be given together")
    if split_eligible is None:
        split_eligible = jnp.ones(n, bool)
    if merge_eligible is None:
        merge_eligible = jnp.ones(n - 1, bool)
    inf = jnp.inf

    split_cand = split_score > split_threshold
    priority = split_score
    if size is not None and max_ratio is not None:
        size = jnp.asarray(size, dtype=float)
        big = jnp.full(1, inf)
        inner = jnp.concatenate([big, size[:-1]])
        outer = jnp.concatenate([size[1:], big])
        too_big = (size > max_ratio * inner) | (size > max_ratio * outer)
        split_cand = split_cand | too_big
        priority = jnp.where(too_big, inf, split_score)
        merged = size[:-1] + size[1:]
        merge_eligible = (
            merge_eligible
            & (merged <= max_ratio * jnp.concatenate([big, size[:-2]]))
            & (merged <= max_ratio * jnp.concatenate([size[2:], big]))
        )
    split_cand = split_cand & split_eligible

    pair_blocked = split_cand[:-1] | split_cand[1:]
    pair_cand = merge_eligible & (merge_score < merge_threshold) & ~pair_blocked
    masked = jnp.where(pair_cand, merge_score, inf)
    left = jnp.concatenate([jnp.full(1, inf), masked[:-1]])
    right = jnp.concatenate([masked[1:], jnp.full(1, inf)])
    # Strict local minimum in the order (score, index): two overlapping pairs never both pass.
    pair_cand = pair_cand & (masked < left) & (masked <= right)

    k = jnp.minimum(jnp.minimum(jnp.sum(split_cand), jnp.sum(pair_cand)), max_changes)
    take = jnp.arange(max_changes) < k
    _, split_idx = jax.lax.top_k(jnp.where(split_cand, priority, -inf), max_changes)
    _, pair_idx = jax.lax.top_k(jnp.where(pair_cand, -merge_score, -inf), max_changes)
    action = jnp.zeros(n, jnp.int32)
    action = action.at[jnp.where(take, split_idx, n)].set(SPLIT, mode="drop")
    action = action.at[jnp.where(take, pair_idx, n)].set(MERGE_RIGHT, mode="drop")
    return plan_from_actions(action, capacity=n)


def _min(a, b):
    """``min`` by selection, so a tie sends the whole derivative to one argument."""
    return jnp.where(a <= b, a, b)


def limited_slopes(
    specific: Float[Array, " n ..."], dm: Float[Array, " n"], joint: bool = False
) -> Float[Array, " n ..."]:
    """Monotonised-central (MC) slopes of a specific value in the mass coordinate.

    ``s_i = minmod(2 s_L, 2 s_R, s_C)``: one-sided slopes over the centre-to-centre mass
    distances, the central slope over the sum of the two; zero in the first and last cells
    and wherever the one-sided slopes differ in sign. The half-cell means it produces,
    ``q_i -/+ s_i dm_i / 4``, are bounded by the neighbouring means
    (``|s_i| dm_i / 4 <= |q_{i+1} - q_i| dm_i / (dm_i + dm_{i+1})``), so a positive specific
    value stays positive in both children.

    Trailing axes of ``specific`` are limited independently, unless ``joint``: then every
    component of a cell takes the central slope times ONE factor, the smallest any component
    needs. For mass fractions that sum to one the central slopes sum to zero, so the
    limited slopes do too, and split children keep the sum (to rounding).

    Selections use ``jnp.where``, so the derivative is that of the selected branch.
    """
    q = jnp.asarray(specific)
    dm = jnp.asarray(dm)
    expand = (slice(None),) + (None,) * (q.ndim - 1)
    h = 0.5 * (dm[1:] + dm[:-1])[expand]
    d = (q[1:] - q[:-1]) / h
    s_l, s_r = d[:-1], d[1:]
    s_c = (q[2:] - q[:-2]) / (h[:-1] + h[1:])
    mag = _min(_min(2.0 * jnp.abs(s_l), 2.0 * jnp.abs(s_r)), jnp.abs(s_c))
    same = (s_l * s_r) > 0.0
    if joint and q.ndim > 1:
        nonzero = jnp.abs(s_c) > 0.0
        safe = jnp.where(nonzero, jnp.abs(s_c), 1.0)
        phi = jnp.where(
            same, jnp.where(nonzero, mag / safe, 1.0), jnp.where(nonzero, 0.0, 1.0)
        )
        axes = tuple(range(1, q.ndim))
        phi_cell = jnp.min(phi, axis=axes, keepdims=True)
        interior = phi_cell * s_c
    else:
        interior = jnp.where(same, jnp.sign(s_c) * mag, 0.0)
    zero = jnp.zeros_like(q[:1])
    return jnp.concatenate([zero, interior, zero], axis=0)


def smooth_slopes(
    specific: Float[Array, " n ..."],
    dm: Float[Array, " n"],
    eps2: float | Float[Array, ""],
    relative: bool = False,
    sum_to_zero: bool = False,
) -> Float[Array, " n ..."]:
    r"""Slopes of a specific value in mass from van Albada's smooth limiter.

    Van Albada, van Leer & Roberts (1982, A&A 108, 76) eq (37) averages the two one-sided
    differences of a cell as

    .. math:: \mathrm{ave}(a, b) = \frac{(b^2 + \epsilon^2)\,a + (a^2 + \epsilon^2)\,b}
              {a^2 + b^2 + 2\epsilon^2},

    a convex combination of ``a`` and ``b`` (weights ``b^2 + eps^2`` and ``a^2 + eps^2``), so
    ``|ave| <= max(|a|, |b|)``. It is smooth for ``eps > 0``: no selection, hence no branch to
    flip at near-equal differences. Where both differences are small against ``eps`` it tends
    to their mean, where one is much smaller it tends to that one, and at an extremum
    (``a b < 0``) it returns a small slope of the smaller one's sign rather than zero, so a
    child can exceed its neighbours by a fraction of the smaller difference (not TVD).

    ``a`` and ``b`` are the changes across the cell's own mass from the one-sided
    centre-to-centre slopes, made dimensionless before eq (37):

    - ``relative``: divided by the mean of the two cells each difference spans, eq (31.3) of
      the same paper, for positive values. Each relative difference is below 2 and the factor
      ``dm_i / h`` below 2, so ``|ave| < 4`` and the half-cell children
      ``q_i (1 -/+ ave / 4)`` stay positive for any neighbour mass ratio.
    - otherwise: divided by the root mean square of the three cells, for signed values.

    ``eps2`` is the caller's closure. The paper takes it of order Delta^3, with Delta the
    resolution (cell size over the local scale length of the solution): between the Delta^4 of
    the differences at a smooth extremum, where the limiter must let the central slope through,
    and the Delta^2 of the differences on a smooth gradient. On an adaptive mesh Delta is near
    the mesh's per-cell resolution in every cell, whatever the cell's mass, so ``eps2`` is
    usually one number rather than a function of ``dm``.

    ``sum_to_zero`` (trailing axis of fractions summing to one): the slopes are projected to sum
    to zero by :func:`zero_sum_slopes`, so the children of a split still sum to one while each
    component is conserved exactly. The projection keeps zero slopes zero and grows a slope by
    at most 1.207, so with ``relative`` the bound ``|ave| < 4`` becomes 4.83 and a half-cell
    child stays positive only where ``|ave| < 3.31`` before the projection; the caller owns the
    bound at zero. These slopes cross zero linearly, so the projected slope's derivative jumps
    there (:func:`zero_sum_slopes`).

    The first and last cells take zero slope. Returns slopes in mass, the ``slopes`` input
    of :func:`apply_plan`.
    """
    q = jnp.asarray(specific)
    a, b, scale, w = _cell_changes(q, jnp.asarray(dm), relative)
    ave = ((b * b + eps2) * a + (a * a + eps2) * b) / (a * a + b * b + 2.0 * eps2)
    return _slopes_in_mass(q, scale * ave / w, sum_to_zero)


#: :func:`gated_slopes`' floor e on the dimensionless differences: a difference below e of the
#: field's local scale counts as flat (r = 2ab / (a^2 + b^2 + e^2)). A field a solver computes
#: carries round-off and solver noise in its cell-to-cell differences up to about 1e-13 of
#: itself (measured 2026-10-23: 1e-16 to 1e-13 in stellax He-1 checkpoint step_00000591 and
#: 1.4e-15 in MESA r26.4.1 model 192's uniform 2H). At e = 1e-15 the gate switched on noise, and
#: the slope's derivative was the ratio of two round-off differences (AD -0.237 against FD 0 at a
#: split child of MESA model 192). At 1e-12 the noise reads as flat, and the slope dropped there
#: moves a child by at most e / 4 of the field.
GATE_FLOOR = 1e-12


def gated_slopes(
    specific: Float[Array, " n ..."],
    dm: Float[Array, " n"],
    relative: bool = False,
    sum_to_zero: bool = False,
) -> Float[Array, " n ..."]:
    r"""Slopes of a specific value in mass that never make a new extremum, smooth to second order.

    The central slope times a gate of the ratio of the two one-sided differences,

    .. math:: \mathrm{ave}(a, b) = \tfrac12 (a + b)\,\phi(r), \qquad r = \frac{2ab}{a^2 + b^2},
              \qquad \phi(r) = 10 r^3 - 15 r^4 + 6 r^5 \ (r > 0), \quad 0 \ (r \le 0),

    with ``a``, ``b`` the dimensionless changes across the cell of :func:`smooth_slopes`. r lies
    in [-1, 1]: 1 where the two differences are equal, 0 where either vanishes (a flat
    neighbour), negative at an extremum. Properties (derived here, checked in
    ``tests/unit/test_lagrangian_remap_gated.py``):

    - zero slope at an extremum and beside a flat neighbour;
    - ``|ave| <= 1.446 min(|a|, |b|)`` (the maximum, at b / a = 0.426). A child's mean differs
      from its parent's by at most 3/8 of the parent's change across its mass (the outer
      quarter child), so by at most 0.542 min(|a|, |b|), while each neighbour's mean lies
      (1 + rho) / 2 times that difference away, rho the neighbour's mass over the cell's. Halved
      and quartered children therefore stay strictly inside their neighbours' means, and no
      split makes a new extremum, wherever adjacent cells differ in mass by less than a factor
      11.8 (rho > 0.085); MESA's mesh plan holds the factor at 2.5 (``mesh_max_allowed_ratio``);
    - smooth: phi, phi' and phi'' vanish at r = 0, so the slope is C^2 where a difference
      changes sign (eq (37) of :func:`smooth_slopes` with eps -> 0 has a kink there:
      d ave / d b jumps from 0 to 1 at b = 0);
    - phi'(1) = phi''(1) = 0 and 1 - r = (a - b)^2 / (a^2 + b^2), so on a smooth profile the
      slope is the central one to 1.25 delta^6, delta the relative difference of a and b
      (eq (37): delta^2 / 2);
    - at a smooth extremum the slope is zero and the children there are first order, the price
      of never overshooting;
    - beside a jump, with a side change ``a`` much smaller than the jump ``b``, the slope is
      40 a^3 / b^2, not the side's own a (which eq (37) with eps -> 0 and minmod give), so the
      children there are first order, off by up to a / 4 of the cell's change. No limiter can be
      both C^1 where a difference changes sign and equal to a beside a jump: d ave / d a would
      be 1 at a = 0+ and 0 at a = 0- (zero at an extremum). A caller that knows where its jumps
      are takes one-sided slopes there.

    The bound is on a and b in the field's own units, ``relative`` False (the rms of the three
    cells divides both differences and cancels in the slope). With ``relative`` True each
    difference is divided by its own pair's mean, so a child can pass a neighbour where a value
    changes by a large factor per cell (3e-3 of the neighbours' spread at steps up to a factor 10,
    measured 2026-10-23), and two components that exchange mass (dx_1 = -dx_2) get different
    ratios r. With ``relative`` False an exchange between two components keeps their slopes
    opposite; three or more components whose gates differ (CN processing beside hydrogen
    burning) leave a residual sum, which ``sum_to_zero`` removes.

    For a field whose new extrema change the physics (mass fractions: a child above both
    neighbours is a composition inversion); :func:`smooth_slopes` keeps second order at smooth
    extrema and suits smooth fields. ``GATE_FLOOR`` e in r's denominator reads a difference
    below e of the field as none, so the slope's derivative does not depend on round-off; it
    shrinks |r| and keeps r's sign, so the properties above hold, and on a smooth profile with
    differences d it adds 1.25 (e / d)^6 to the central slope's error. ``relative``, the end
    cells and the result as in :func:`smooth_slopes`. ``sum_to_zero`` projects by
    :func:`zero_sum_slopes`: zero slopes stay zero, so a component at an extremum or beside a
    flat neighbour still makes no new extremum, and the slope grows by at most 1.207, so the
    bound above becomes ``|ave| <= 1.745 min(|a|, |b|)``, a child within 0.654 min(|a|, |b|) of
    its parent, and children stay inside their neighbours for adjacent mass ratios below 3.24
    (MESA's plan: 2.5). The projection keeps the slopes C^2 (:func:`zero_sum_slopes`).
    """
    q = jnp.asarray(specific)
    a, b, scale, w = _cell_changes(q, jnp.asarray(dm), relative)
    r = 2.0 * a * b / (a * a + b * b + GATE_FLOOR * GATE_FLOOR)
    phi = jnp.where(r > 0.0, r * r * r * (10.0 - 15.0 * r + 6.0 * r * r), 0.0)
    return _slopes_in_mass(q, scale * 0.5 * (a + b) * phi / w, sum_to_zero)


def albada_gated_slopes(
    specific: Float[Array, " n ..."],
    dm: Float[Array, " n"],
    relative: bool = False,
    sum_to_zero: bool = False,
) -> Float[Array, " n ..."]:
    r"""Slopes of a specific value in mass that never make a new extremum and keep second order beside a jump.

    Eq (37) of van Albada, van Leer & Roberts (1982) at ``eps -> 0``, switched off at an
    extremum and below the round-off floor by a gate of the smaller difference,

    .. math:: \mathrm{ave}(a, b) = \tfrac12 (a + b)\, r\, \psi(z), \qquad
              r = \frac{2ab}{a^2 + b^2 + e^2}, \qquad z = \frac{r\,(|a| + |b|)}{2e},

    with ``a``, ``b`` the dimensionless changes of :func:`smooth_slopes`, ``e = GATE_FLOOR``,
    psi the quintic smoothstep ``10 z^3 - 15 z^4 + 6 z^5`` on [0, 1] (1 above, 0 for r <= 0).
    ``(a + b) r / 2 = a b (a + b) / (a^2 + b^2)`` and ``r (|a| + |b|) / 2`` is about the smaller
    difference where the two differ much, so the gate is 1 wherever that difference exceeds e.
    Properties (derived here, checked in ``tests/unit/test_lagrangian_remap_albada.py``):

    - zero slope at an extremum and beside an exactly flat neighbour, as :func:`gated_slopes`;
    - ``|ave| <= (1 + sqrt 2) / 2 min(|a|, |b|) = 1.207 min``, at b / a = 1 + sqrt 2
      (:func:`gated_slopes`: 1.446). With the argument of :func:`gated_slopes` a halved or
      quartered child lies within 3/8 1.207 = 0.453 min(|a|, |b|) of its parent and each
      neighbour (1 + rho) / 2 of that difference away, so no split makes a new extremum at any
      adjacent mass ratio; with ``sum_to_zero`` (growth up to 1.207) for mass ratios below 10.8
      (MESA's plan: 2.5);
    - beside a jump, a side change ``a`` much smaller than the jump ``b``: the slope is
      ``a (1 + a / b) / (1 + a^2 / b^2)``, the side's own change to first order in a / b, so the
      children there are second order (:func:`gated_slopes`: 40 a^3 / b^2, first order).
      Measured 2026-10-23 on a jump with a sloped side, cells of +-30 % varying mass, N = 64 to
      2048: max child error 2.3e-5 to 2.3e-8, order 2.00, against 1.5e-3 to 4.6e-5, order
      1.00, for :func:`gated_slopes`;
    - on a smooth profile ``1 - r = (a - b)^2 / (a^2 + b^2)``, so the slope is the central one
      to ``delta^2 / 2``, delta the relative difference of a and b (second order; the gate of
      :func:`gated_slopes` is closer, 1.25 delta^6);
    - smoothness: C^2 (psi, psi', psi'' vanish at z = 0). The price of second order beside a
      jump is the kink of eq (37) at a sign change of a difference (d ave / d a is 1 at a = 0+
      and 0 at a = 0-; no limiter is both C^1 there and equal to a beside a jump, see
      :func:`gated_slopes`): the gate spreads it over a band where the smaller difference is
      below e of the field, so the slope's second derivative there is of order 1 / e. The first
      derivative stays of order one (by the smaller difference, b >> a: at most 1.27 above the
      band, d(z psi) / dz <= 1.77 inside it) and does not depend on round-off: a difference
      below e reads as flat (``GATE_FLOOR``).

    ``relative``, the end cells, the result and ``sum_to_zero`` as in :func:`gated_slopes`.
    """
    q = jnp.asarray(specific)
    a, b, scale, w = _cell_changes(q, jnp.asarray(dm), relative)
    r = 2.0 * a * b / (a * a + b * b + GATE_FLOOR * GATE_FLOOR)
    z = r * 0.5 * (jnp.abs(a) + jnp.abs(b)) / GATE_FLOOR
    psi = jnp.where(
        r > 0.0,
        jnp.where(z < 1.0, z * z * z * (10.0 - 15.0 * z + 6.0 * z * z), 1.0),
        0.0,
    )
    return _slopes_in_mass(q, scale * 0.5 * (a + b) * r * psi / w, sum_to_zero)


def _cell_changes(q, dm, relative: bool):
    """(a, b, scale, w) of :func:`smooth_slopes` and :func:`gated_slopes`: the changes across
    each interior cell's own mass from its two one-sided centre-to-centre slopes, made
    dimensionless (``relative``: eq (31.3); otherwise over the rms of the three cells), the
    scale that restores the units, and the interior cells' masses, shaped to broadcast."""
    expand = (slice(None),) + (None,) * (q.ndim - 1)
    h = (0.5 * (dm[1:] + dm[:-1]))[expand]
    w = dm[1:-1][expand]
    diff = q[1:] - q[:-1]
    if relative:
        d = diff / (0.5 * (q[1:] + q[:-1]))
        return d[:-1] * w / h[:-1], d[1:] * w / h[1:], q[1:-1], w
    msq = (q[:-2] ** 2 + q[1:-1] ** 2 + q[2:] ** 2) / 3.0
    # Three zero cells (a field that is 0 over a region, e.g. j where w = 0) have scale 0 and
    # slope 0. Both the division and sqrt'(0) are guarded so value and gradient stay finite
    # there; where msq > 0 the result is bit-identical to the unguarded form.
    live = msq > 0.0
    scale = jnp.where(live, jnp.sqrt(jnp.where(live, msq, 1.0)), 0.0)
    safe = jnp.where(live, scale, 1.0)
    return diff[:-1] * w / h[:-1] / safe, diff[1:] * w / h[1:] / safe, scale, w


def zero_sum_slopes(s: Float[Array, " ... S"]) -> Float[Array, " ... S"]:
    r"""Slopes ``s`` of components that sum to one, projected to sum to zero over the trailing axis.

    .. math:: s'_j = \frac{s_j - |s_j|\,\sigma}{1 + \sigma^2}, \qquad
              \sigma = \frac{\sum_l s_l}{\sum_l |s_l|} \in [-1, 1],

    so each slope moves in proportion to its own size. Properties:

    - ``sum s' = 0`` exactly, so the children of a split still sum to one;
    - ``s_j = 0`` gives ``s'_j = 0``: a component with no slope (a uniform metal beside a
      hydrogen-helium exchange) stays uniform in the children;
    - signs are kept, ``s'_j = s_j (1 -/+ sigma) / (1 + sigma^2)`` for ``s_j`` positive or negative;
    - ``|s'_j| <= (1 + sqrt 2) / 2 |s_j| = 1.207 |s_j|`` (the maximum of (1 + |sigma|) / (1 + sigma^2),
      at |sigma| = sqrt 2 - 1), so a limiter's bound on ``|s_j|`` holds to that factor;
    - where the slopes already sum to zero, ``sigma = 0`` and nothing moves.

    The previous projection ``s_j - q_j sum_l s_l`` (q the fractions) moved every component by its
    fraction of the residual, including those with zero slope: where the components' limiters
    differ (the gates of :func:`gated_slopes`, the relative differences of ``relative``), a
    uniform metal took a slope and its children left the uniform value (a new extremum).

    Smoothness: ``|s_j|`` has a kink where ``s_j`` changes sign. For :func:`gated_slopes` none is
    seen, because a gated slope reaches zero with its first two derivatives (phi'(0) =
    phi''(0) = 0) and stays zero across the sign change, so ``|s_j|`` is C^2 in the data. For
    slopes that cross zero linearly (one-sided differences, :func:`smooth_slopes`) the derivative
    of ``s'_j`` jumps there by ``2 sigma`` of the slope's own derivative, small wherever the slopes
    nearly sum to zero. All-zero slopes return zero, with a finite derivative.
    """
    total = jnp.sum(s, axis=-1, keepdims=True)
    mag = jnp.abs(s)
    norm = jnp.sum(mag, axis=-1, keepdims=True)
    live = norm > 0.0
    sigma = jnp.where(live, total / jnp.where(live, norm, 1.0), 0.0)
    return (s - mag * sigma) / (1.0 + sigma * sigma)


def _slopes_in_mass(q, interior, sum_to_zero: bool):
    """The interior slopes with zero in the first and last cells, projected to sum to zero over
    the trailing axis when ``sum_to_zero`` (:func:`zero_sum_slopes`)."""
    zero = jnp.zeros_like(q[:1])
    s = jnp.concatenate([zero, interior, zero], axis=0)
    return zero_sum_slopes(s) if sum_to_zero else s


def face_values(
    plan: RemapPlan, face: Float[Array, " n_plus_1"]
) -> Float[Array, " capacity_plus_1"]:
    """A face-centred field on the new faces, linear in mass between the parent's faces.

    ``face`` holds all ``n + 1`` old faces, centre-out. A new face on an old face takes that
    face's value exactly; one at sub-cell point ``j`` of old cell ``i`` takes
    ``f_i + (j / k)(f_{i+1} - f_i)`` (sub-cells are equal in mass). Empty slots repeat the
    outer face, as in :func:`apply_plan`.
    """
    face = jnp.asarray(face)
    n = face.shape[0] - 1
    k = plan.subcells
    end = jnp.minimum(plan.start + plan.length, k * n)
    i, j = end // k, end % k
    lo = face[i]
    hi = face[jnp.minimum(i + 1, n)]
    right = jnp.where(plan.length > 0, lo + (j / k) * (hi - lo), face[-1])
    return jnp.concatenate([face[:1], right])


def _parts(total, slope, dm, k):
    """The ``k`` equal-mass sub-cell contents of one extensive field, interleaved to ``kn``.

    Under a linear profile in mass, sub-cell ``j`` of ``k`` holds
    ``Q/k + s dm^2 (2j + 1 - k) / (2 k^2)`` (``k = 2``, ``j = 0``: ``Q/2 - s dm^2/8``). The
    last sub-cell is the parent minus the others, so they sum to the parent to rounding.
    """
    tail = (None,) * (total.ndim - 1)
    j = jnp.arange(k - 1, dtype=total.dtype)
    shares = jnp.broadcast_to(
        (total / k)[:, None], (total.shape[0], k - 1) + total.shape[1:]
    )
    if slope is not None:
        coeff = ((2.0 * j + 1.0 - k) / (2.0 * k * k))[(None, slice(None)) + tail]
        shares = shares + (slope * (dm * dm)[(slice(None),) + tail])[:, None] * coeff
    rest = total - jnp.sum(shares, axis=1)
    stacked = jnp.concatenate([shares, rest[:, None]], axis=1)
    return stacked.reshape((k * total.shape[0],) + total.shape[1:])


def _run_sum(plan, total, parts):
    """Each slot's content: a sum of whole old cells when its run is cell-aligned (so one
    cell is a bitwise gather), otherwise a sum of sub-cells."""
    n = total.shape[0]
    k = plan.subcells
    expand = (slice(None),) + (None,) * (total.ndim - 1)
    aligned = (plan.start % k == 0) & (plan.length % k == 0)
    tail = (None,) * (total.ndim - 1)
    # Sub-cell terms: slots x max_length, masked beyond each run's length.
    j = jnp.arange(plan.max_length)
    sub = jnp.minimum(plan.start[:, None] + j[None, :], k * n - 1)
    use = (j[None, :] < plan.length[:, None])[(slice(None), slice(None)) + tail]
    part = jnp.sum(jnp.where(use, parts[sub], 0.0), axis=1)
    # Whole-cell terms for aligned runs; adding zeros is exact, so a one-cell run is a copy.
    c = jnp.arange(-(-plan.max_length // k))
    cell = jnp.minimum((plan.start // k)[:, None] + c[None, :], n - 1)
    use_c = ((k * c)[None, :] < plan.length[:, None])[(slice(None), slice(None)) + tail]
    whole = jnp.sum(jnp.where(use_c, total[cell], 0.0), axis=1)
    return jnp.where(aligned[expand], whole, part)


def apply_plan(
    plan: RemapPlan,
    xi_face: Float[Array, " n_plus_1"],
    dm: Float[Array, " n"],
    extensive: Any,
    slopes: Any = None,
    volume_slope: Float[Array, " n"] | None = None,
) -> tuple[Float[Array, " capacity_plus_1"], Float[Array, " capacity"], Any]:
    """Apply a plan to the faces, the masses and every extensive field.

    Args:
        plan: from :func:`plan_from_actions`, :func:`fixed_count_plan` or the caller.
        xi_face: all ``n + 1`` faces, centre-out, in a coordinate in which cell volume is
            linear (``r**3`` in spherical symmetry, ``x`` in slab symmetry).
        dm: cell masses.
        extensive: a PyTree of arrays with leading axis ``n`` (cell totals: momentum,
            energy, species masses, ...). Every leaf is moved with the mass.
        slopes: ``None`` for piecewise-constant specific values (children carry the
            parent's), or a PyTree whose leaves are slopes of the SPECIFIC value
            (leaf / dm) in mass, or ``None`` per leaf. :func:`limited_slopes` gives bounded
            ones.
        volume_slope: slope in mass of ``diff(xi_face) / dm``; ``None`` cuts the extent in
            equal parts.

    Returns:
        ``(xi_face_new, dm_new, extensive_new)`` with ``plan.capacity`` cells. Empty slots
        have zero mass and contents, and their faces repeat the outer face.
    """
    xi_face = jnp.asarray(xi_face)
    dm = jnp.asarray(dm)
    k = plan.subcells
    dm_new = _run_sum(plan, dm, _parts(dm, None, dm, k))

    def move(slope, total):
        return _run_sum(plan, total, _parts(total, slope, dm, k))

    if slopes is None:
        new_fields = jax.tree.map(lambda q: move(None, q), extensive)
    else:
        new_fields = jax.tree.map(move, slopes, extensive, is_leaf=lambda x: x is None)

    # Faces at sub-cell resolution: old faces at multiples of k, sub-cell boundaries between.
    n = dm.shape[0]
    extent = _parts(jnp.diff(xi_face), volume_slope, dm, k).reshape(n, k)
    inner = jnp.cumsum(extent[:, :-1], axis=1)
    sub_faces = jnp.concatenate(
        [xi_face[:-1, None], xi_face[:-1, None] + inner], axis=1
    )
    sub_faces = jnp.concatenate([sub_faces.reshape(-1), xi_face[-1:]])
    end = jnp.minimum(plan.start + plan.length, k * n)
    right = jnp.where(plan.length > 0, sub_faces[end], xi_face[-1])
    return jnp.concatenate([xi_face[:1], right]), dm_new, new_fields


# --- Cuts at arbitrary positions ---------------------------------------------------------------
#
# A plan whose new faces sit at arbitrary mass fractions of the old cells (MESA's surface pass halves
# the outermost cell down to its dq cap, 15 halvings and more on a fresh model, which no sub-cell
# lattice resolves). Face j of the new mesh, centre-out, is the pair (cell[j], frac[j]): the point
# at mass fraction frac in [0, 1) of old cell cell[j], measured from its inner face. Face 0 is the
# centre (0, 0); slots past the active count are empty.


def _overlap(cell, frac, n_old: int, max_span: int):
    """Per new cell and per old cell it may overlap: (old index, a, b, used), with [a, b] the
    overlapped mass fraction of that old cell, and whether every overlap fits in ``max_span``."""
    c0, f0, c1, f1 = cell[:-1], frac[:-1], cell[1:], frac[1:]
    t = jnp.arange(max_span)
    i = c0[:, None] + t[None, :]
    a = jnp.where(t[None, :] == 0, f0[:, None], 0.0)
    b = jnp.where(i < c1[:, None], 1.0, jnp.where(i == c1[:, None], f1[:, None], 0.0))
    used = (i <= c1[:, None]) & (b > a)
    fits = jnp.all((c1 - c0 < max_span) | ((c1 - c0 == max_span) & (f1 == 0.0)))
    return jnp.minimum(i, n_old - 1), a, b, used, fits


def _content(total, slope, dm, a, b):
    """Content of old cells' mass fractions [a, b] under a linear specific value in mass:
    Q (b - a) + s dm^2 ((b^2 - a^2) - (b - a)) / 2. A whole cell (a = 0, b = 1) gives Q exactly."""
    tail = (None,) * (total.ndim - a.ndim)  # trailing axes of the field (components)
    w = (b - a)[(...,) + tail]
    out = total * w
    if slope is not None:
        quad = (0.5 * ((b * b - a * a) - (b - a)))[(...,) + tail]
        out = out + slope * (dm * dm)[(...,) + tail] * quad
    return out


def cut_face_values(cell, frac, face):
    """A face-centred field at the new faces, linear in mass within each old cell; exact on old
    faces (frac 0). ``face`` holds the ``n + 1`` old faces, centre-out."""
    face = jnp.asarray(face)
    n = face.shape[0] - 1
    lo = face[jnp.minimum(cell, n)]
    hi = face[jnp.minimum(cell + 1, n)]
    return jnp.where(frac == 0.0, lo, lo + frac * (hi - lo))


def apply_cuts(
    cell,
    frac,
    n_new,
    xi_face,
    dm,
    extensive,
    slopes=None,
    volume_slope=None,
    max_span: int = 4,
):
    """Move a Lagrangian mesh onto new faces at arbitrary positions (module section above).

    Args:
        cell, frac: (capacity + 1,) new faces, centre-out: old cell index and mass fraction in
            [0, 1) from its inner face; face 0 is (0, 0). Past ``n_new`` the slots are empty.
        n_new: number of new cells (traced).
        xi_face, dm, extensive, slopes, volume_slope: as for :func:`apply_plan`.
        max_span: static bound on the old cells one new cell overlaps.

    Returns ``(xi_face_new, dm_new, extensive_new, fits)``; ``fits`` is False when a new cell
    overlaps more than ``max_span`` old cells (its contents are then incomplete). A new cell that
    is one whole old cell is a bitwise copy; contents are conserved to rounding otherwise.
    """
    xi_face = jnp.asarray(xi_face)
    dm = jnp.asarray(dm)
    n_old = dm.shape[0]
    cap = cell.shape[0] - 1
    idx, a, b, used, fits = _overlap(cell, frac, n_old, max_span)
    live = jnp.arange(cap) < n_new

    def move(slope, total):
        expand = (slice(None), slice(None)) + (None,) * (total.ndim - 1)
        parts = _content(
            total[idx], None if slope is None else slope[idx], dm[idx], a, b
        )
        summed = jnp.sum(jnp.where(used[expand], parts, 0.0), axis=1)
        return jnp.where(live[(slice(None),) + (None,) * (total.ndim - 1)], summed, 0.0)

    dm_new = move(None, dm)
    if slopes is None:
        new_fields = jax.tree.map(lambda q: move(None, q), extensive)
    else:
        new_fields = jax.tree.map(move, slopes, extensive, is_leaf=lambda x: x is None)

    # Faces: exact on old faces; inside a cell, the old face plus the cut part's volume.
    c = jnp.minimum(cell, n_old - 1)
    v_total = xi_face[c + 1] - xi_face[c]
    inside = _content(
        v_total,
        None if volume_slope is None else volume_slope[c],
        dm[c],
        jnp.zeros_like(frac),
        frac,
    )
    xi_new = jnp.where(
        frac == 0.0, xi_face[jnp.minimum(cell, n_old)], xi_face[c] + inside
    )
    k = jnp.arange(cap + 1)
    xi_new = jnp.where(k <= n_new, xi_new, xi_new[n_new])
    return xi_new, dm_new, new_fields, fits
