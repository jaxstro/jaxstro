# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## 0.1.0 (unreleased)

First public-grade release of jaxstro, the shared JAX-native foundation library for
the differentiable astrophysics ecosystem (gravax, progenax, fluxax, …). Covers the
Phase B consolidation/hardening arc and the `jaxstro.params` selective-gradient layer.

### Changed (breaking, pre-release)

- **Removed `stats.safe_log`, `stats.safe_exp` and `stats.safe_div`.** They replaced
  results silently: `safe_exp` capped the exponent at 100, `safe_log` clipped its
  argument at 1e-30, `safe_div` replaced denominators below 1e-100. No package in the
  ecosystem imported them. An argument outside a function's domain is now an error to
  fix at its source.
- **Convergence checks take explicit tolerances.** `stats.check_convergence(x_new,
  x_old, *, rtol, atol)` tests `|dx| <= atol + rtol |x_old|`;
  `optimization.convergence_summary` takes required `step_rtol`, `step_atol`,
  `grad_atol`, `loss_rtol`, `loss_atol` (was `step_tol`, `grad_tol`, `loss_tol` with
  hidden floors of 1e-12 and `max(|F|, 1)`). `stats.relative_error` and
  `optimization.relative_step_norm` no longer floor the denominator (a change
  relative to zero is `inf`). `objective_summary` reports NaN mean loss and RMSE for
  zero total weight instead of dividing by one.

- `inverse_cdf_draw`: table validity is now separate from draw validity, so under `vmap` over draws the weight and CDF arrays stay a single table. Before, the compiled temporaries grew as draws × grid (16.6 GB for 10^6 draws on a 1000-point grid); now 25 MB.
- **`newton_ppf` removed; replaced by `certified_ppf(cdf, params, u, lo, hi)`.** The old
  solver ran a fixed 20-30 Newton steps with a clip to the support and a density floor,
  had no convergence test, and differentiated the unrolled iteration. `certified_ppf`
  runs bracketed Newton-bisection to convergence in the quantile (`|dx| <= atol + rtol|x|`,
  default `rtol` = 4 eps), returns NaN for no bracket, non-convergence or a non-positive
  density, and supplies the exact implicit-function derivative
  `dx = (du - dF/dtheta . dtheta) / f(x)` as a `custom_jvp`. Parameters are passed
  explicitly as a pytree.

- **`inverse_cdf_draw` inverts the tabulated density exactly on any grid.** It used the
  first cell's spacing for the whole grid (wrong draws on a non-uniform grid) and inverted
  a trapezoid CDF by linear interpolation (first-order and inconsistent with the integral).
  It now inverts the piecewise-linear density's quadratic CDF in each cell with the true
  cell widths (second order), and returns NaN instead of `grid[-1]` when the table admits no
  draw. `inverse_cdf_draw_checked` returns `(value, valid)` for callers that compute and
  mask lanes. The unused `reg` argument is removed.

### Added

- `jaxstro.quad.sobol_integer_points(level, dimension, *, bits)` and
  `jaxstro.quad.scramble_integers(points, *, method, key, bits)` are now public: the
  exact Joe-Kuo integer prefix and one reproducible randomization (digital shift, LMS,
  Owen), for callers that need the points themselves rather than an integral
  (progenax's probe nets now use them instead of a private copy).

- `jaxstro.quad.tanh_sinh_nodes(level)` returns the fixed tanh-sinh rule of a level on
  (-1, 1). The nodes of `level - 1` are a subset of those of `level`, so one set of
  function values gives both sums and their difference is the rule's error estimate
  (progenax's Eddington DFs certify their quadrature error this way). Level 5
  integrates sqrt(1 - x^2) to pi/2 within 1e-14.

- **`jaxstro.numerics.gradient_estimators`.** `categorical_label_surrogate` and
  `bernoulli_label_surrogate` give unbiased first derivatives of an expectation over
  independent discrete labels (binary/single, population component) for any
  observable, by single-label replacement (the measure-valued derivative of the
  categorical law). Optional uniform `probes` subsample the replacement sum without
  bias. Checked exactly by enumeration of all labelings (`1e-12`).
  `rqmc_expectation` estimates `E[fun(U)]` with one realization per scrambled Sobol
  point, standard errors from independent scramblings, and unbiased padding beyond
  21201 dimensions; `control_variate_estimate` applies cross-fitted control variates.

- **Registry provenance enforcement.** `resolve()` now hashes a held PDF against the
  record's `pdf_sha256` (`pdf_status` `"hash-mismatch"` on disagreement; `strict=True`
  raises on a missing or mismatched PDF; no library given stays `"not-searched"`, so
  public PDF-free use is unaffected). `VERIFICATION_LADDER` orders the statuses,
  `effective_verification` takes the weakest of an equation's source and coefficients,
  and `require_status(root, [(bibkey, equation_id), ...], minimum, library_root=...)`
  refuses, listing every offender, unless all are verified at `minimum` or above: the
  gate a manuscript runs over the equations it displays.

- **Canonical `jaxstro.quad` Phase A capability** — sampled-data integration,
  fixed Gaussian, cosine, and tanh-sinh rules, five adaptive one-dimensional
  families, typed domains and measures, explicit error and work evidence, and
  compatibility-preserving legacy imports now share one public owner. A
  truth-gated Jaxstro-versus-Quadax comparison records compile, scalar, VMAP,
  and AD timing separately. Two isolated post-optimization suites reproduce
  the accepted classical Romberg VMAP-128 gains on the recorded Apple M2 Max
  CPU envelope without a reproducible warranted scalar or JVP regression.
- **Replay-differentiable adaptive quadrature** — all five one-dimensional
  adaptive families (`GaussKronrod`, `AdaptiveClenshawCurtis`,
  `AdaptiveTanhSinh`, `Romberg`, and `RombergTanhSinh`) now differentiate the
  accepted fixed formula while stopping controller decisions and every
  diagnostic leaf. New derivation and generated evidence routes cover analytic,
  frozen-formula, adaptive-rerun, moving and reversed finite bounds,
  semi-infinite bounds, complex/vector payloads, failure statuses, and
  tolerance/capacity stability.
- **Alpha quantity-aware adaptive integration** — `quad.integrate` accepts
  quantity domains, absolute tolerances, integrand values, and weighted density
  units through one normalization boundary over the unchanged raw numerical
  engine. Lower-level fixed and mapping APIs remain raw-only and fail closed.
- **`jaxstro.params`** — Equinox-only selective-gradient layer for gradient-based
  inference over a *subset* of a model's leaves: `Parameterization`
  (`from_where` / `from_filter` front doors, `to_vector` / `from_vector` PyTree↔flat-vector
  bridge, `log_det_jacobian` change-of-variables term) and a bijector registry —
  `Identity`, `Exp`, `Softplus`, `Sigmoid(lo, hi)` — for unconstrained-space inference,
  each with an analytic, float64-stable, grad-checked log-Jacobian. No new core
  dependency (optax/numpyro are validation-only, behind the `[ml]` extra).
- **`PhotometricUnits` + Jy/AB constants** — `JY_CGS` and the AB magnitude zero-points
  (Oke & Gunn 1983), unblocking fluxax Phase 2 photometry. The AB *linear* flux scale is
  poisoned with `NaN` so any accidental linear-space use fails loud.
- **Gaussian quadrature factory** in `numerics` — Gauss–Legendre / Gauss–Hermite nodes
  and weights plus a Hermite probabilists' basis (built from physicists' `hermgauss` via a
  √2 rescale, for byte-parity with the sibling construction).
- **`inverse_cdf_draw`** (differentiable inverse-CDF sampling) and a generic **`newton_ppf`**
  base solver (fixed-iteration `lax.scan`, no `while_loop`) hoisted into `numerics`.
- **`jaxstro.testing`** — FD-vs-AD grad-check audit engine, deduplicating the core
  grad-audit harness previously copied in fluxax and progenax; bound on the top-level
  namespace.
- **Constants round-out (CODATA 2018)** — `ALPHA_FS` (fine-structure constant), `E_ESU`
  (elementary charge in esu), `R_E` (classical electron radius), `SIGMA_T` (Thomson cross
  section), and `R_GAS` (molar gas constant), with internal cross-checks
  (`SIGMA_T ≈ (8π/3)·R_E²`, `R_GAS ≈ k_B·N_A`, `E_ESU = e·c/10`).
- **Release baseline** — hatchling build backend, Apache-2.0 license, `py.typed`
  marker, trove classifiers, equinox promoted to a core dependency (ADR-0002), PEP 735
  dependency groups, and a checked-in `uv.lock`.
- **Rendered documentation gate** — a reusable strict MyST build and standard-library
  DOM/xref checker now ratchets all 61 authored routes, rejects duplicate page URLs and
  HTML IDs, validates internal links and image alt text, and runs in the local release
  gate plus a parallel scheduled/manual CI job.
- **Release-readiness surface** — a least-privilege GitHub Pages workflow reuses the
  rendered documentation gate with the `/jaxstro` production base path; the public
  release checklist, `CITATION.cff`, and `CONTRIBUTING.md` separate repeatable local
  evidence from push, Pages, tag, archive, and package-index authorization.

### Changed

- **Adaptive quadrature derivative default** — `quad.integrate` now defaults to
  `gradient="replay"`; the previous complete-result zero derivative remains
  available explicitly with `gradient="stop"` for compatibility during sibling
  migrations.
- **Explicit improper-domain scale** — `RightInfinite`, `LeftInfinite`, and
  `Infinite` accept a keyword-only characteristic `scale`. Raw omitted-scale
  calls preserve the legacy scale-one maps; dimensional quantity-mode calls
  require a compatible positive physical scale so coordinate display units do
  not silently determine conditioning.
- **Replay derivative cost follows the accepted regions** — the regional replay
  derivative of `quad.integrate` (Gauss–Kronrod, adaptive Clenshaw–Curtis, adaptive
  tanh-sinh) evaluated every one of the `max_regions` slots and masked the empty
  ones, so a derivative cost `max_regions` rule evaluations whatever the integral
  needed. It is now a sum over the accepted regions alone, in forward and reverse
  mode and at every order (a JAX primitive whose JVP, transpose and batching rules
  are again sums over the accepted regions): for an integral that accepts 6 regions
  with `max_regions = 64`, its derivative evaluates 126 nodes instead of 1344. Under
  `vmap` a batch runs to its largest accepted count. Values are unchanged bit for bit;
  derivatives agree to rounding (the additions are in a different order).
- **`cumulative_trapz` uniform path → dx-outside** — the uniform-grid branch now factors
  the constant `dx` out of the running sum, for byte-parity with the progenax
  implementation it consolidates.
- **`condition_number` singular sentinel → `+inf`** — a singular matrix now returns `+inf`
  (matching `numpy.linalg.cond`) instead of a misleading `0.0`.

### Fixed

- **Derivatives through values an integrand closes over** — the replay rules of
  `quad.integrate` (one-dimensional adaptive and multidimensional) take the integrand as
  a static argument, so a traced parameter captured in its closure, rather than passed
  in `args`, got no tangent: under `jit(grad(jit(f)))` the derivative was an exact 0.0,
  and `grad(jit(f))` raised. On the replay path the integrand is now closure-converted
  (`jax.closure_convert`) and the captured values travel as explicit arguments, so
  d/dp of int_0^1 exp(p x) dx matches the closed form to 1e-12 under grad, jit, nested
  jit and jacfwd, and equals the `args` form to 1e-14 (likewise in 2-D by adaptive
  cubature, 1e-9). Static input checks now run before the integrand is traced.
- **B-spline derivatives on the domain edges** — `bspline_basis`, `bspline_eval` and
  `bspline_eval_deboor` clipped `x` to the knot domain and replaced the basis at the upper
  edge by a constant. Exactly on the lower edge the first derivative with respect to `x` was
  one half and the second one quarter of the true value; on the upper edge both were zero.
  The knot interval is now found by index with the last interval closed. Values, and
  derivatives inside the domain, are unchanged; outside the domain the gradient stays zero.

- **Quantity improper-map representation dependence** — equivalent physical
  semi-infinite and infinite integrals now share the same normalized map when
  their explicit characteristic scale is expressed in compatible units.
- **Quadrature evidence wording** — the adaptive contract now distinguishes
  all-method replay evidence from the representative Gauss–Kronrod quantity
  rescaling case.

- **Duplicate bibliography anchor** — removed the authored `References` heading that
  collided with MyST's generated bibliography heading in rendered HTML.

- **`A_RAD` `7.565767e-15 → 7.565733250e-15`** — the radiation constant is now `4σ/c`
  exactly (derived from the CODATA-2018 Stefan–Boltzmann constant and the exact speed of
  light); the old value was internally inconsistent by ~4.5 ppm and its test was vacuous
  (passing only on the `pytest.approx` absolute floor).
- **Julian-vs-tropical year provenance** — corrected the comment on `YR_S`
  (`3.15576e7 s = 365.25 × 86400`, the Julian year, not the tropical year ≈ 365.2422 d);
  values unchanged, with per-constant citations added.
- **`project_onto(eps=0)` NaN** — projecting onto a vector with `eps=0` no longer produces
  a `NaN`.
