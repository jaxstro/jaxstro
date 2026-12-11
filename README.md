# jaxstro

<h3 align="center">simulate → observe → optimize</h3>

<p align="center">
  <em>JAX-native • Differentiability-aware • Evidence-bounded</em>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.13+-blue.svg" alt="Requires Python >=3.13; CPython 3.13 release-qualified"></a>
  <a href="https://github.com/google/jax"><img src="https://img.shields.io/badge/JAX-0.10.1+-green.svg" alt="JAX"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <a href="#"><img src="https://img.shields.io/badge/status-v0.1.0--dev-yellow.svg" alt="Development Status"></a>
</p>

---

**jaxstro** is the foundation layer for a family of JAX-native astrophysics packages. It provides units, constants, numerics, and coordinate transforms — the shared building blocks for end-to-end differentiable simulations.

*Why run 10,000 simulations when you can compute one gradient?*

---

## ✨ Features

- 🌟 **Physical constants** — CODATA 2018 values in CGS units
- 📐 **Unit systems** — Seamless conversion between stellar, dynamical, and planetary scales
- 🌍 **Coordinate transforms** — Sky projections, galactic/equatorial, parallax, proper motions
- 🔢 **Numerical helpers** — Root-finding, interpolation, compensated summation
- 📦 **Spatial algorithms** — Morton encoding, grid binning, neighbor queries

Runtime numerical kernels are designed for `jax.jit` and `jax.vmap`.
Differentiability is a per-method contract: smooth paths are checked against
finite differences, while discrete spatial preprocessing, hard boundaries, and
singular geometries are documented rather than assigned invented gradients. See
the [validation anchors](docs/60-validation/validation.md).

---

## 🏗️ Ecosystem

`jaxstro` is the foundation layer for a family of JAX-native astrophysics packages:

| Package | Description | Status |
|---------|-------------|--------|
| **gravax** | $N$-body dynamics and star cluster evolution | In development |
| **stellax** | Differentiable stellar structure and evolution | In development |
| **startrax** | Stellar tracks from Hurley et al. (2000) SSE (single stars; no BSE) | In development |
| **progenax** | Initial conditions, IMFs and binary populations | In development |
| **fluxax** | Photometry, synthetic observables, and rendering | In development |
| **hydrax** | Compressible hydrodynamics for stellar feedback | In development |
| **informax** | Inference, information geometry, and experimental design | In development |
| **radax** | Monte Carlo radiative transfer | In development |
| **swindlax** | Density-PDF predictions with Bayesian model comparison | In development |
| **jaxstroviz** | Analysis and visualization | In development |

### Design Principles

1. **Infrastructure only** — No domain-specific physics; just shared building blocks
2. **JAX-first** — Transform behavior is tested per public contract; discrete
   preprocessing and non-smooth boundaries remain explicit
3. **Minimal dependencies** — Runtime dependencies are `jax`, `jaxlib`,
   `equinox`, `jaxtyping`, `diffrax`, `optimistix`, and `sympy`
4. **One-way arrows** — Higher-level packages depend on jaxstro, not the reverse

---

## 📦 Installation

**Requirements:** Python >=3.13 is required; only CPython 3.13 on Ubuntu x86_64
CPU with JAX_ENABLE_X64=1 is release-qualified. See the [qualified support
policy](docs/70-project/release/support.md).

### From source

```bash
git clone https://github.com/jaxstro/jaxstro.git
cd jaxstro

# With uv (recommended, 10-100× faster)
uv pip install -e ".[dev]"

# Or with pip
pip install -e ".[dev]"
```

### PyPI (coming soon)

```bash
pip install jaxstro
```

---

## 🚀 Quick Start

### Enable float64 precision

Call this **before** importing other JAX modules. This is the standard approach across the jaxstro ecosystem - high precision is configured before any JAX arrays are created:

```python
from jaxstro.jaxconfig import enable_high_precision
enable_high_precision()  # Sets jax_enable_x64=True, matmul_precision="highest"
```

**Note:** Higher-level packages (gravax, progenax, etc.) call this automatically at import time, so you typically don't need to call it yourself.

### Constants and units

```python
import jax.numpy as jnp
from jaxstro import constants as C, units as U

# Solar mass conversion and nominal solar radius in CGS
# MSUN_G is derived from the IAU nominal solar mass parameter and CODATA-2018 G.
M = 1.0 * C.MSUN_G     # rounded conversion: 1.9884×10³³ g
R = 1.0 * C.RSUN_CM    # 6.957×10¹⁰ cm

# Escape velocity: v_esc = √(2GM/R)
v_esc = jnp.sqrt(2.0 * C.G_CGS * M / R)

# Get G in any unit system
G = U.ASTRO_DYNAMICAL.G  # ≈ 0.00450 pc³ M⊙⁻¹ Myr⁻²
```

### Coordinate transforms

```python
import jax.numpy as jnp
from jaxstro.coords import sky_tangent, galactic_to_equatorial, compute_parallax

# Project 3D positions to (RA, Dec)
positions_pc = jnp.array([[1.0, 0.5, -0.2], [0.0, 1.0, 0.3]])
ra_dec = sky_tangent(positions_pc, distance_pc=1000.0, ra_center_deg=180.0)

# Galactic → Equatorial
l, b = 45.0, 30.0  # degrees
ra, dec = galactic_to_equatorial(l, b)

# A star at the system center, observed from 100 pc, has 10 mas parallax
center_star_pc = jnp.zeros((1, 3))
parallax_mas = compute_parallax(center_star_pc, distance_pc=100.0)
```

---

## 📐 Unit Systems

Different astrophysical regimes have natural scales. Choose the right unit system to keep $G$ and other quantities $\mathcal{O}(1)$:

| System | Alias | Mass | Length | Time | $G$ | Best for |
|--------|-------|------|--------|------|-----|----------|
| `CGS` | — | g | cm | s | $6.674 \times 10^{-8}$ | Microphysics, EOS |
| `ASTRO_STELLAR` | `STAR` | $M_\odot$ | $R_\odot$ | Myr | $\sim 2942$ | Individual stars (startrax, stellax) |
| `ASTRO_DYNAMICAL` | `STELLAR` | $M_\odot$ | pc | Myr | $\sim 0.0045$ | Star clusters, $N$-body |
| `ASTRO_PLANETARY` | `BINARY` | $M_\odot$ | AU | yr | $\approx 4\pi^2$ | Exoplanets, close binaries |

### Usage

```python
from jaxstro import units as U

# Use short aliases
us = U.STELLAR  # Star clusters (Msun, pc, Myr)
us = U.STAR     # Individual stars (Msun, Rsun, Myr)
us = U.BINARY   # Binary systems (Msun, AU, yr)

# Convert to/from CGS
m_cgs, r_cgs, t_cgs = us.to_cgs(mass=1.0, length=1.0, time=1.0)
m, r, t = us.from_cgs(m_cgs, r_cgs, t_cgs)

# Access G in this system
G = us.G  # 0.00449... pc³ M⊙⁻¹ Myr⁻²

# Velocity scale
v_kms = us.velocity_scale_km_s  # ~0.978 km/s per (pc/Myr)
```

**Why this matters:** In `ASTRO_PLANETARY` units, Kepler's third law simplifies to $P^2 = a^3$ (for $M = 1\,M_\odot$) because $G \approx 4\pi^2$.

---

## 🔢 Numerical Utilities

### Convergence checks with explicit tolerances

```python
from jaxstro.numerics import stats

# |x_new - x_old| <= atol + rtol |x_old| on every element; atol in the units of x
stats.check_convergence(x_new, x_old, rtol=1e-10, atol=1e-12)
```

Jaxstro has no clipped `log`, capped `exp` or epsilon division: an argument
outside a function's domain is an error to fix at its source, not a value to
replace.

### Root-finding with explicit gradient contracts

The solvers use fixed iteration counts so their shapes compose with `jit` and
`vmap`. Bisection is the robust forward-value solver; its branch decisions do
not define a trustworthy derivative of the root with respect to captured
parameters. Use Newton's method when you need gradients through a smooth
iterative path. The [root-finding theory](docs/20-methods/change-constraints-evolution/rootfinding.md) records
the full contracts.

```python
from jaxstro.numerics import rootfinding

# Find √2 via bisection
root = rootfinding.bisect(lambda x: x**2 - 2.0, a=1.0, b=2.0)

# Auditable value-first solve with typed failure state and a fixed trace
result = rootfinding.safeguarded_bracketed_root(
    lambda x: x**2 - 2.0,
    1.0,
    2.0,
    max_steps=64,
    atol=1e-12,
    rtol=1e-12,
    safeguard_fraction=0.1,
)

# Newton's method (auto-differentiated)
root = rootfinding.newton(lambda x: x**2 - 2.0, x0=1.5)
```

### Compensated summation

Reduce floating-point error when summing many terms:

```python
import jax.numpy as jnp
from jaxstro.numerics.compensated import compensated_sum_array

# Ordinary reduction order is backend-dependent for adversarial cancellation
terms = jnp.array([1e16, 1.0, -1e16, 1.0])
standard = jnp.sum(terms)

# Neumaier compensation recovers the mathematical sum
compensated = compensated_sum_array(terms)  # → 2.0
```

---

## 🎯 Parameter Inference (`jaxstro.params`)

Gradient-based inference usually wants a flat vector in $\mathbb{R}^n$, while your physics code wants a structured Equinox model. `jaxstro.params` is the static, differentiable adapter between the two: mark a *subset* of a model's leaves **free**, bridge `PyTree ↔ flat vector`, and move bounded parameters to/from **unconstrained** space with analytic-log-Jacobian bijectors.

```python
import jax, jax.numpy as jnp, equinox as eqx
from jaxstro.params import Parameterization
from jaxstro.params.transforms import Exp, Sigmoid

class Profile(eqx.Module):
    r_h: jax.Array   # half-mass radius, must stay > 0
    Q:   jax.Array   # virial ratio, bounded in (0, 1)
    name: str = eqx.field(static=True, default="plummer")

model = Profile(r_h=jnp.array(1.3), Q=jnp.array(0.4))

# Mark r_h and Q free; fit them in unconstrained R (Exp keeps r_h > 0,
# Sigmoid keeps Q in (0, 1)). The static `name` is carried through untouched.
param = Parameterization.from_where(
    model,
    where=lambda m: (m.r_h, m.Q),
    transforms=(Exp(), Sigmoid(0.0, 1.0)),
)

vec   = param.to_vector(model)          # physical → unconstrained ℝⁿ
model2 = param.from_vector(model, vec)  # unconstrained ℝⁿ → physical (round-trips)

# Drop straight into an optax loss — fully jit/grad/vmap-safe:
def loss(vec):
    m = param.from_vector(model, vec)
    return jnp.sum(m.r_h ** 2) + m.Q ** 2

grad = jax.grad(loss)(vec)              # ∂loss/∂(unconstrained vector)

# For a numpyro model sampling `vec`, add the change-of-variables term:
log_det = param.log_det_jacobian(vec)  # Σ log|d forward / d u| over free leaves
```

Bijectors: `Identity`, `Exp` (positive), `Softplus` (gentle positive), `Sigmoid(lo, hi)` (bounded). `from_filter` accepts an explicit boolean spec as a low-level escape hatch. Built on `eqx.partition`/`tree_at` + `jax.flatten_util.ravel_pytree` — **no new core dependency**; optax/numpyro live behind the `[ml]` extra and are only needed for inference, not for the bridge itself.

---

## 📦 Spatial Algorithms

Efficient spatial data structures for particle simulations:

```python
import jax
import jax.numpy as jnp
from jaxstro.spatial import assign_particles_to_bins, fill_bins, approx_knn_candidates

# Random particle positions in [-2, 2]³
key = jax.random.PRNGKey(42)
pos = jax.random.uniform(key, (1000, 3)) * 4.0 - 2.0

# Assign to Morton-ordered spatial bins
bin_of = assign_particles_to_bins(pos, L_box=4.0, Nbins_per_dim=16)

# Fill bin arrays (with overflow handling)
particle_ids = jnp.arange(1000, dtype=jnp.int32)
bin_members, bin_mask = fill_bins(particle_ids, bin_of, Nbins=16**3, Bcap=32)

# Get approximate neighbor candidates
pos_sentinel = jnp.concatenate([pos, jnp.zeros((1, 3))], axis=0)
cand_idx, cand_mask = approx_knn_candidates(
    pos_sentinel, bin_members, bin_mask, bin_of,
    Nbins_per_dim=16, K_target=32
)
```

---

## 📚 API Reference

<details>
<summary><b>jaxstro.constants</b> — Physical constants (CGS)</summary>

| Constant | Value | Description |
|----------|-------|-------------|
| `G_CGS` | $6.674 \times 10^{-8}$ | Gravitational constant [cm³ g⁻¹ s⁻²] |
| `C_CGS` | $2.998 \times 10^{10}$ | Speed of light [cm/s] |
| `K_B` | $1.381 \times 10^{-16}$ | Boltzmann constant [erg/K] |
| `SIGMA_SB` | $5.670 \times 10^{-5}$ | Stefan-Boltzmann [erg cm⁻² s⁻¹ K⁻⁴] |
| `MSUN_G` | $1.988 \times 10^{33}$ | Rounded solar-mass conversion [g], derived from nominal $(GM)_\odot$ and CODATA-2018 $G$ |
| `RSUN_CM` | $6.957 \times 10^{10}$ | Solar radius [cm] |
| `LSUN_ERG_S` | $3.828 \times 10^{33}$ | Solar luminosity [erg/s] |
| `PC_CM` | $3.086 \times 10^{18}$ | Parsec [cm] |
| `AU_CM` | $1.496 \times 10^{13}$ | Astronomical unit [cm] |

</details>

<details>
<summary><b>jaxstro.coords</b> — Coordinate transforms</summary>

```python
from jaxstro.coords import (
    sky_tangent,             # 3D positions → (RA, Dec)
    galactic_to_equatorial,  # (l, b) → (RA, Dec)
    equatorial_to_galactic,  # (RA, Dec) → (l, b)
    cartesian_to_spherical,  # (x, y, z) → (r, θ, φ)
    spherical_to_cartesian,  # (r, θ, φ) → (x, y, z)
    compute_parallax,        # positions + system distance [pc] → parallax [mas]
    compute_proper_motions,  # 3D velocity → (μ_α*, μ_δ) [mas/yr]
)
```

</details>

<details>
<summary><b>jaxstro.spatial</b> — Spatial algorithms</summary>

```python
from jaxstro.spatial import (
    # Morton (Z-order) encoding
    morton_encode_3d,       # 3D coords → 1D Morton code
    morton_decode_3d,       # Morton code → (x, y, z)

    # Grid binning
    assign_particles_to_bins,  # positions → bin IDs
    fill_bins,                 # bin arrays with overflow handling

    # Neighbor queries
    approx_knn_candidates,     # high-level API
)
```

</details>

<details>
<summary><b>jaxstro.params</b> — Selective parameter inference</summary>

```python
from jaxstro.params import (
    Parameterization,        # free/fixed marking + PyTree ↔ flat-vector bridge
    Identity, Exp,           # bijectors: identity, positive (exp)
    Softplus, Sigmoid,       # gentle-positive, bounded (lo, hi)
)

# Construct:  Parameterization.from_where(model, where=..., transforms=...)
#             Parameterization.from_filter(model, free_spec, transforms=...)
# Bridge:     .to_vector(model) → ℝⁿ   .from_vector(model, vec) → model
# CoV term:   .log_det_jacobian(vec)   # for unconstrained-space sampling
```

</details>

<details>
<summary><b>jaxstro.numerics</b> — Numerical utilities</summary>

- `stats` — `logsumexp`, Gaussian log-densities, `relative_error`, `check_convergence`
- `rootfinding` — `certified_ppf`, `implicit_bracketed_root`, `bisect`, safeguarded bracket primitives,
  `safeguarded_bracketed_root`, `newton`, `newton_with_grad`
- `interpolation` — `interp1d`, `TabulatedFunction1D`
- `integration` — `trapz`, `cumulative_trapz`, `simpson`
- `checks` — `all_finite`, `is_monotonic`, `in_range`
- `compensated` — Neumaier summation for reduced FP error
- `linear_algebra` — `norm2`, `project_onto`, `condition_number`

</details>

---

## 👩‍🔬 Author

**Anna Rosen** — Lead developer

- 📧 [alrosen@sdsu.edu](mailto:alrosen@sdsu.edu)
- 🏛️ San Diego State University

---

## 📊 Project Status

**Version 0.1.0** — Development release. Core API is stabilizing but may evolve.

---

## 🤝 Contributing

Contributions welcome! Areas of interest:

- Constants and units coverage
- Coordinate transform utilities
- Spatial algorithm optimizations
- Tests and documentation

Please open an issue to discuss larger changes before submitting a PR.

---

## 📄 License

Apache-2.0. See [LICENSE](LICENSE) for details.
