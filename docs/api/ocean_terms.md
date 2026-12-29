# Ocean: models as sums of terms

Each of the seven ocean models writes its right-hand side as a sum, `model.terms`: its resolved dynamics (advection, pressure, Coriolis), the wind, the viscosity and the drag.

```python
model = BarotropicQG.create(nx=64, ny=64, lateral_viscosity=500.0, bottom_drag=1e-7)
# dq/dt = -J(psi, q + beta y) + tau0 F - kappa lap(psi) + nu lap(q)
model.terms  # TermFn(model.dynamics) + model.wind + model.drag + model.viscosity
```

`dynamics` is a method of the model, `wind` is a [`ForcingTerm`](terms.md) of a `ConstantForcing`, and `viscosity` and `drag` are the `Parameterization`s on this page. Each piece is a property that reads the model's own leaves (`model.params.lateral_viscosity` and the rest), so the names, the factories, the parameter paths and the priors are those of before, and a subclass replaces one law by overriding one property:

```python
class DragsTheAnomaly(BarotropicQG):
    @property
    def drag(self):
        return BottomDrag(self.params.bottom_drag, fields=("q",))
```

`vector_field` is the sum, with the model's constraint applied to it: the shallow-water models hold the velocity tendency on their walls, and the models on the sphere hold it on their polar rows. The sum gives the tendencies the models gave before they were split, to round-off in float64 (`packages/sesmax-ocean/tests/core/test_sums_of_terms.py`).

Priors and gradients go through the model, not through `terms`. `dynamics`, and the Laplacian or vorticity that `viscosity` and `drag` hold, are bound methods, so each term carries the whole model and `terms` repeats its leaves: `priors(model.terms)` of a barotropic QG model lists eight leaves where `priors(model)` lists two. Take `priors(model)` and `jax.grad` with respect to the model. The QG models invert their potential vorticity once in `vector_field` and hand the streamfunction to both the dynamics and the drag; each term called on its own inverts it again.

The sum is integrated as one explicit vector field, `vector_field` in one diffrax `ODETerm`, so a summand cannot be sent to the implicit stage of an IMEX solver: `build_terms` raises `NotImplementedError` when a summand is wrapped in `implicit`. A model that needs IMEX is written as a `TermModel`.

The viscosity applies the model's own Laplacian (on the sphere the friction is a method, `SphericalSWM.friction`, and there is no `viscosity` property), and the drag of the QG models acts on the relative vorticity of their inversion. The drags and diffusions of `sesmax_param.parameterizations` use other stencils, so they are not the models' terms; a model that wants one overrides its property.

::: sesmax_ocean.terms
