# Param: parameterizations

The terms of a right-hand side that read the state, in the package `sesmax-param` (import `sesmax_param`). Each is a `Parameterization`, a `Term` of the core, so it adds to the resolved dynamics with `+` and is integrated by a `TermModel`, and its coefficient is a leaf that `jax.grad` reaches (store it with `Reparametrised("softplus").parameter` from `gauss_flows_maps.reparam` to keep its sign).

| Term | Tendency | Replaces (sesmax-core, until sesmax#262) |
|---|---|---|
| `LinearDrag` | $-r \mathbf{u}$ | `LinearDrag2D`, `LinearDrag3D`, `linear_drag`, `linear_drag_tendency` |
| `QuadraticDrag` | $-C_d \Vert \mathbf{u} \Vert \mathbf{u} / h$ | `QuadraticDrag2D`, `QuadraticDrag3D`, `quadratic_drag_tendency` |
| `RayleighRelaxation` | $-r (q - q_\text{ref})$ | `RayleighDamping2D`, `RayleighDamping3D`, `rayleigh_relaxation`, `rayleigh_tendency` |
| `HarmonicDiffusion` | $\nabla \cdot (\kappa \nabla q)$ | new, over `gridax.diffuse` |
| `BiharmonicDiffusion` | $-\kappa_4 \nabla^4 q$ | new, over `gridax.biharmonic` |

Without a grid the drag and the relaxation are pointwise. On a 2-D or 3-D C-grid they give the same numbers as the operators they replace: coefficients given at T are averaged onto the faces, the tendency has a zero ghost ring, a mask zeroes dry points, and on a 3-D grid the drag acts on the bottom interior level. A pointwise `LinearDrag` whose rate is a profile, `r * jnp.zeros(nz).at[layer].set(1.0)[:, None, None]`, drags one layer as `linear_drag(..., layer=)` did, and its tendency is an exact zero wherever the rate is zero, even where the field is NaN (land). `AbstractForcing`, `ForcingSum`, `ForcingProduct` and `TimeVaryingForcing` are gone; the term algebra has the sums and products.

::: sesmax_param.parameterizations
