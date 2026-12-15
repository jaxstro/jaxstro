# CLAUDE.md

Active engineering guidance for Jaxstro. Historical execution notes belong in
`STATUS.md`, development logs, plans, and git history—not in this file.

## Writing

Remove all mannered prose. State the rule, the measurement and the mechanism in plain
sentences. No rhetorical emphasis, no asides, no metaphors, no dramatised failure stories;
the number, the date and the mechanism carry the point. This applies to chat, docstrings,
commit messages, `STATUS.md` and everything under `docs/`.

## Purpose and ownership

Jaxstro is the dependency-light foundation for a JAX-native differentiable
astrophysics ecosystem. It owns reusable constants, units, coordinates, numerical
primitives, spatial mechanics, spectral representation, parameter bridges,
provenance, and validation tooling.

It does not own domain simulations, scientific acceptance policy, filters or
photometry semantics, population models, stellar evolution, or many-body dynamics.
Downstream packages retain those responsibilities.

Correctness and honest derivative semantics take priority over speed. A finite
value, successful JAX transformation, or passing self-consistency check is not by
itself a scientific validation result.

## Read first

Before substantial changes, inspect:

- `AGENTS.md`
- `README.md`
- `STATUS.md`
- `pyproject.toml`
- the relevant source, tests, theory page, API reference, and validation anchors
- applicable ADRs under `docs/70-project/decisions/`

## Current package map

- `jaxstro.constants` — sourced CGS physical and photometric constants.
- `jaxstro.units` — current canonical ecosystem `UnitSystem` contract.
- `jaxstro.quantity` — implemented dimensional quantity evaluation; ecosystem
  adoption remains deferred pending downstream evidence.
- `jaxstro.astrometry`, `jaxstro.coords`, `jaxstro.geometry` — coordinate and
  geometric transformations with explicit singular boundaries.
- `jaxstro.numerics` — generic interpolation, rootfinding, distributions,
  linear algebra, ODE, optimization, operator, sampling, and special-function
  mechanics.
- `jaxstro.quad` — canonical sampled-data integration, fixed and adaptive
  one-dimensional quadrature, finite-hyperrectangle tensor, cubature, sparse-grid,
  and randomized QMC methods, with typed domains, measures, and result evidence.
- `jaxstro.composition` — the chemical-composition record: X, Y, Z mass fractions
  and D/H by number; consumers own their validity ranges.
- `jaxstro.spatial` — discrete spatial indexing, approximate candidates, and
  exact fixed-radius pair mechanics.
- `jaxstro.spectra` — generic spectral coordinates, semantics, transformations,
  resampling, and prepared interpolation stencils; no photometric interpretation.
- `jaxstro.atmospheres` — catalog and artifact preparation plus evidence-gated
  atmosphere-spectrum evaluation.
- `jaxstro.optics` — Mie scattering by homogeneous spheres (Q_ext, Q_sca, Q_abs and
  the asymmetry parameter g), differentiable; no dust-model selection or transport.
- `jaxstro.winds` — Reimers (1975), Schroeder & Cuntz (2005) and Cranmer & Saar (2011)
  mass-loss laws in solar units (Msun/yr), plus Vink, Nugis & Lamers and Bloecker;
  scheme selection and gating stay in the consumers.
- `jaxstro.uncertainty` — mean and covariance of a model under Gaussian inputs
  (linearized, tensor and sparse Gauss-Hermite, scrambled-Sobol RQMC), with error estimates
  and an honest non-convergence status.
- `jaxstro.params` — selective Equinox PyTree/vector parameter bridge; not an
  inference framework.
- `jaxstro.provenance` — deterministic runtime artifact manifests.
- `jaxstro.contracts` — scientific-contract vocabulary and the registry of module
  and callable contracts; not runtime acceptance or certification.
- `jaxstro.evidence` — portable computational-evidence schemas, validation,
  rendering, and the evidence index.
- `jaxstro.testing` — gradient audits, numerical ratchets, reports, and
  source-backed provenance cards; not scientific acceptance policy.
- `jaxstro.datastore` — canonical main-checkout data store path resolution (`store_path`, `checkout_or_store`) for shared untracked data across worktrees.
- `jaxstro.registry` — typed source-equation records, independent symbolic checks, and documentation cutover auditing.
- `jaxstro.jaxconfig` — explicit float64/highest-matmul configuration.

## Commands

Use the repository `.venv` through uv. Remove an outer environment and never sync
implicitly during tests or tools:

```bash
env -u VIRTUAL_ENV uv run --no-sync pytest -q
env -u VIRTUAL_ENV uv run --no-sync pytest -m unit -q
env -u VIRTUAL_ENV uv run --no-sync pytest -m integration -q
env -u VIRTUAL_ENV uv run --no-sync pytest -m validation -q
env -u VIRTUAL_ENV uv run --no-sync ruff check src tests scripts laboratory
env -u VIRTUAL_ENV uv run --no-sync ruff format --check src tests scripts laboratory
env -u VIRTUAL_ENV uv run --no-sync mypy src/jaxstro
bash scripts/check_docs.sh
bash scripts/check.sh
```

Run focused tests first and expand proportionally. Never weaken a tolerance or
delete a contract test to obtain a pass.

## Units policy

- `DEFAULT_UNITS` is CGS because Jaxstro is the domain-agnostic foundation.
- Core APIs require explicit units or an explicit physical constant such as `G`.
- Convenience wrappers may accept `units=None` and resolve to `DEFAULT_UNITS`.
- Downstream domain packages define their own defaults.
- Do not add global unit context managers or hidden `G` lookup to core kernels.
- Physical constants cite their primary authority or derivation in the same
  change that introduces them.

## JAX and AD contracts

- Prefer `jax.numpy`, fixed-shape PyTrees, `jax.jit`, `jax.vmap`, and
  fixed-length `jax.lax.scan`.
- Do not use `jax.lax.while_loop` for differentiated iteration.
- Guard expensive scalar work with `jax.lax.cond`. Under `vmap`, a conditional
  can lower to select-style execution; use `lax.map` when physical per-lane
  skipping is part of the cost contract.
- Sanitize dangerous operations before selection. `jnp.where` evaluates both
  branch expressions, so an invalid dead branch can poison gradients.
- Treat clipping, floors, discrete indices, and sign decisions as explicit
  derivative boundaries rather than harmless safety operations.

Derivative targets must remain distinct:

- `newton` exposes sensitivity of its smooth finite executed iteration. This is
  not automatically the derivative of an ideal mathematical root.
- `safeguarded_bracketed_root` is value-first and branch-selected. It makes no
  implicit-root derivative claim.
- `implicit_bracketed_root` exposes a certified implicit derivative only when
  its uniqueness, smooth-branch, convergence, residual, bracket-width,
  finiteness, and conditioning gates pass. Independent finite differences
  validate this API; they are not performed inside each runtime solve.
- A JIT- or VMAP-compatible function is not necessarily differentiable in the
  scientifically intended sense.

New differentiable primitives require an independent analytic or central-FD
audit on their claimed smooth domain. Document nonsmooth and invalid domains.

## Load-bearing numerical invariants

Re-read the cited source before changing or repeating these claims.

### Cumulative trapezoid ordering

The uniform path in `src/jaxstro/quad/sampled.py` sums trapezoids before
multiplying by scalar `dx`. This dx-outside order is the canonical parity
contract. Nonuniform spacing keeps `diff(x)` inside the cumulative sum.

### Gaussian rule weights

`gauss_hermite_nodes` in `src/jaxstro/quad/_hermite.py` is the
standard-normal rule of the shared Golub-Welsch engine in
`src/jaxstro/quad/_recurrence.py`. The engine refines each eigenvalue node
with one Newton step and computes each weight as the Christoffel function
`1 / sum_k p_k(x_i)**2`, because eigenvector weights are accurate only to
about eps in absolute terms and fail in the tails. Nodes and weights are setup
constants, not differentiated inputs.

### Singular condition number

`condition_number` returns positive infinity for an exactly rank-deficient
matrix, never NaN. Its safe-denominator construction prevents dead-branch
poisoning. It is a diagnostic and is not smooth at repeated singular values.

### Root derivatives

Bisection and safeguarded sign-bracket decisions do not define a trustworthy
parameter derivative. Newton provides a finite executed-map derivative. Only the
separate certified implicit API claims the mathematical-root sensitivity, and it
fails closed when its assumptions or numerical gates fail.

### Finite power-law limit

The finite power-law normalization, log density, CDF, and PPF share smooth
removable-singularity kernels through `alpha = -1`. Do not restore an exact-value
branch whose forward value is correct but whose parameter derivative is wrong.

### Quantity adoption boundary

`jaxstro.units` remains canonical. `jaxstro.quantity` is an implemented evaluation
surface, not an approved ecosystem cutover. Migration requires downstream parity,
serialization, performance, ergonomics, and migration-cost evidence.

### Parameter reconstruction

`Parameterization.from_vector` does not rerun model initialization when it
replaces selected PyTree leaves. Cached leaves derived in `__init__` can remain
stale when only their source leaf is free; fit the leaf the observable reads, or
recompute derived state explicitly at use time.

## Evidence and documentation

- Theory explains mathematics, assumptions, boundary behavior, and derivative
  meaning.
- API reference records signatures and ownership.
- Validation pages link claims to executable evidence.
- Source-backed provenance cards and runtime manifests are distinct evidence
  classes; neither substitutes for the other.
- Generated artifacts require deterministic emit/check or freshness gates.
- Documentation is designed around **predict → compute → audit → state the
  warranted claim**.
- Every measured result is reported in a table with metric identity, symbol,
  value, and units.

## Change discipline

- Work in the normal checkout unless the user explicitly requests a worktree.
- Preserve unrelated tracked and untracked changes.
- Use `apply_patch` for edits.
- Keep Jaxstro domain-agnostic and avoid duplicating established solver stacks.
- Add focused tests before implementation and commit coherent slices.
- Update `STATUS.md` when notable progress, a blocker, or the single next action
  changes.
- Before completion, run focused tests, Ruff, MyPy, evidence freshness, and the
  strict docs gate in proportion to the change.

## Brain hub

This repository is a spoke of `~/brain`, which remains pull-only from here.

- Never edit Brain directly from this session.
- Capture factual progress with `brain "what happened - short, factual"`.
- Capture cross-project insight with
  `brain "xref: <insight> - touches <other project / paper>"`.
- Pull focused context with `/brain-pack jaxstro`.
- See `~/brain/AGENTS.md` and `~/brain/guide/` for the full protocol.

<!-- brain-handshake: keep in sync with ~/brain/guide/how-to/set-up-a-project.md#spoke-stanza -->

<!-- brain-status-convention -->
## Brain status updates
When you make notable progress, hit a blocker, or set the next action, update this repo's `STATUS.md` (`next:` / `blocker:` / `due:` lines) — the brain pulls it into the portfolio dashboard + standup via `federate.py` (see `~/brain/work/meta/status-convention.md`). Brain stays pull-only: never hand-edit `~/brain`; capture events with `brain "…"`.

## Test design: quality over quantity (Anna, 2026-10-05)

This rule is identical in the jaxstro-dev root and in every package's `CLAUDE.md` and `AGENTS.md`; keep the
wording the same everywhere.

A test exists to catch a named failure. A few strong tests are better than many weak ones. Inefficient test
design is not allowed in any jaxstro package, and each package's suite is to be brought under this rule file by
file.

**Every test**

- names in its docstring the failure it catches, and fails when that failure is introduced; check this once by
  mutation when it is not obvious;
- asserts against an independent value: an analytic or limiting solution, a vendored reference fixture, a
  conservation law, or a bound whose derivation is stated. A rerun of the same code path is not a reference;
- sets its tolerance from the quantity its error scales with, a few times the measured error. A near-zero
  difference is compared against the scale its roundoff comes from, not against itself (gravax: the contact gap
  against the contact radius, 2026-10-05);
- runs in seconds. A test that needs longer is marked `slow` and says why.

**Compile cost (JAX)**

- Do not call a function that contains `lax.scan`, `fori_loop`, `while_loop` or `cond` eagerly in a test. Call it
  through one module-level `jax.jit` with its static arguments named. An eager call rebuilds the loop body and
  compiles a new program on every call: gravax `test_reach.py` made 575 XLA compiles, 235 after the change, and
  its cold-cache wall went from 17.0 s to 9.2 s (2026-10-05).
- Values that vary between cases (thresholds, spans, seeds, eta, distances) are traced inputs of one compiled
  program: sweep them with `vmap` or `lax.map` inside one `jit`, or parametrize over traced values. A static
  field that differs between tests costs one compile per test.
- Tests in a file share static configurations. Build each distinct configuration once (a module-scoped fixture
  or a shared configuration module) and reuse it. A new static configuration needs a stated reason. Count the
  distinct compiled programs of a file when adding tests to it.
- An expensive result (an integration, a routed state, a replay) is computed once in a module-scoped fixture and
  checked by several tests, not recomputed in each.
- The persistent compilation cache stores every program: `jax_persistent_cache_min_compile_time_secs = 0` and
  `jax_persistent_cache_min_entry_size_bytes = 0` in `tests/conftest.py`. With a 0.5 s floor the small programs
  were recompiled on every run (gravax `test_interaction_policy.py`: 24.0 s to 7.1 s of wall for 4.6 MB of
  cache, 2026-10-05).

**Removal and hardening**

- Delete a test that can no longer fail: its scenario is unreachable, it duplicates another test, or it pins an
  implementation detail with no failure mode. Removing a weak test is progress, not lost coverage.
- Harden a loose test: replace "runs", "is finite" or "changed" with the quantitative claim and its tolerance.
- Never weaken a test to make it pass. Fix the code, or fix the test's premise and say why.

**Measure before changing a slow file.** Record per test the trace, lowering and XLA compile seconds, the cache
hits and the programs compiled (`jax.monitoring` duration listeners and `jax_log_compiles`). Gravax, 2026-10-05,
563 hierarchy unit tests with the cache off: XLA compile was 73% of the wall and execution 12%; 232 distinct
programs took over 0.3 s each to compile.
