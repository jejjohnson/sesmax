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

The viscosity applies the model's own Laplacian, and the drag of the QG models acts on the relative vorticity of their inversion. The drags and diffusions of `sesmax_param.parameterizations` use other stencils, so they are not the models' terms; a model that wants one overrides its property.

::: sesmax_ocean.terms
