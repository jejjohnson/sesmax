# Param: parameterizations

The terms of a right-hand side that read the state, in the package `sesmax-param` (import `sesmax_param`). Each is a `Parameterization`, a `Term` of the core, so it adds to the resolved dynamics with `+` and is integrated by a `TermModel`, and its coefficient is a leaf that `jax.grad` reaches (store it with `Reparametrised("softplus").parameter` from `gauss_flows_maps.reparam` to keep its sign).

| Term | Tendency | Replaces (sesmax-core, until sesmax#262) |
|---|---|---|
| `LinearDrag` | $-r \mathbf{u}$ | `LinearDrag2D`, `LinearDrag3D`, `linear_drag`, `linear_drag_tendency` |
| `QuadraticDrag` | $-C_d \Vert \mathbf{u} \Vert \mathbf{u} / h$ | `QuadraticDrag2D`, `QuadraticDrag3D`, `quadratic_drag_tendency` |
| `RayleighRelaxation` | $-r (q - q_\text{ref})$ | `RayleighDamping2D`, `RayleighDamping3D`, `rayleigh_relaxation`, `rayleigh_tendency` |
| `HarmonicDiffusion` | $\nabla \cdot (\kappa \nabla q)$ | new, over `gridax.diffuse` |
| `BiharmonicDiffusion` | $-\kappa_4 \nabla^4 q$ | new, over `gridax.biharmonic` |
| `Hyperviscosity` | $(-1)^{n+1} \nu_n \nabla^{2n} q$ | new, $n$ passes of `gridax.diffuse` (sesmax#106) |
| `NeuralTendency` | $g(\mathbf{x}; \boldsymbol{\theta})$ | new (sesmax#144) |
| `Smagorinsky` | $\nabla \cdot (2 \nu_\text{S} \mathbf{E})$, $\nu_\text{S} = (C_\text{S} \Delta)^2 \Vert \mathbf{S} \Vert$ | new, over `gridax.stress_divergence` (sesmax#265) |
| `LearnedViscosity` | $\nabla \cdot (2 \nu \mathbf{E})$, $\nu = \mathrm{softplus}(g(u, v; \boldsymbol{\theta}))$ | new, over `gridax.stress_divergence` (sesmax#265) |
| `ThicknessDiffusion` | $\partial_t h_k = \nabla \cdot (\kappa \nabla \eta_k - \kappa \nabla \eta_{k+1})$ | new, over `gridax.gradient` and `gridax.divergence` (sesmax#446) |
| `EddyEnergy` | $\partial_t e$, and the thickness diffusion with $\kappa = K(e)$ | new (sesmax#447) |

Without a grid the drag and the relaxation are pointwise. On a 2-D or 3-D C-grid they give the same numbers as the operators they replace: coefficients given at T are averaged onto the faces, the tendency has a zero ghost ring, a mask zeroes dry points, and on a 3-D grid the drag acts on the bottom interior level. A pointwise `LinearDrag` whose rate is a profile, `r * jnp.zeros(nz).at[layer].set(1.0)[:, None, None]`, drags one layer as `linear_drag(..., layer=)` did, and its tendency is an exact zero wherever the rate is zero, even where the field is NaN (land). `Hyperviscosity` is the scale-selective stabilisation: a wave of wavenumber $k$ decays at $\nu_n k^{2n}$, so a higher order damps the grid scale as hard while leaving the large scales closer to untouched, and `Hyperviscosity.from_timescale` sets $\nu_n$ from the e-folding time of the grid-scale wave, a setting that says what length scale a run resolves and reads the same on every grid. `AbstractForcing`, `ForcingSum`, `ForcingProduct` and `TimeVaryingForcing` are gone; the term algebra has the sums and products.

A drag whose rate is learned point by point is a `LinearDrag` whose coefficient is a field at T (`jnp.full((grid.Ny, grid.Nx), 1e-4)`): every value is a leaf that `jax.grad` reaches, and `with_prior` puts a prior on it. `NeuralTendency` is for a law whose form is learned: it stacks the named fields into channels, calls any network on them (or on each point, `pointwise=True`), and writes one output channel per named field; an Equinox network's weights are leaves of the term.

`Smagorinsky` and `LearnedViscosity` are eddy viscosities of momentum on a 2-D C-grid: each gives a viscosity $\nu \ge 0$ at T, from the strain of the resolved flow or from a network that sees $(u, v)$, and the tendency is the divergence of the stress $2 \nu \mathbf{E}$ (`gridax.stress_divergence`). The stress is a difference of fluxes on the faces of each velocity cell, so in a periodic box the closure makes no net momentum, and since $\nu \ge 0$ it never adds kinetic energy: $\sum_U u \dot{u} + \sum_V v \dot{v} = -\sum_T \nu D_T^2 - \sum_X \bar{\nu} D_S^2$. A network therefore cannot break either constraint, whatever its weights. With `wall="periodic"` the term fills the ghost rings of $u$, $v$ and $\nu$ itself; the default `wall="closed"` is a box with free-slip walls and takes a mask. `floor` is the $\epsilon$ in $\sqrt{\Vert \mathbf{S} \Vert^2 + \epsilon^2}$, which keeps the gradient finite where the flow is at rest.

`ThicknessDiffusion` flattens the interfaces $\eta_k = b + \sum_{j \geq k} h_j$ of a layered model, as unresolved eddies do (Gent and McWilliams, 1990). It moves water between the layers of neighbouring columns and adds none to a column, and the potential energy falls by exactly its `energy_release`. With `resolution=` its diffusivity is multiplied by a `ResolutionFunction` of $\Delta k_d$, the grid spacing times the wavenumber of the deformation radius (`deformation_wavenumber`), so the closure fades where the grid carries the eddies itself: `SmoothResolution` is $\Delta k_d / (\Delta k_d + \pi)$ and `StepResolution` a switch.

`EddyEnergy` replaces the constant $\kappa$ by a budget. The energy that the closures take from the flow becomes the energy $e$ of the eddies, bottom friction drains it, the flow carries it, and $\sqrt{2e}$ sets the diffusivity (Jansen et al., 2019). Its `budget` gives each part by name. The layered ocean model builds it from its own layers and grid with `MultilayerShallowWater2D.with_eddies`. With `dt` both terms keep what they transport non-negative at any step of a strong-stability-preserving Runge–Kutta scheme (`integrix.march.RK3SSP`), through `gridax.limit_outflow`.

::: sesmax_param.parameterizations
