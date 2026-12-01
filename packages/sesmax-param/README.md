# sesmax-param

The parametric part of a sesmax model: the terms of a right-hand side whose form is ours to choose. This first release holds the forcing that moved out of `sesmax-core` (sesmax#261): `BasisForcing` and its vector version, the spatial and temporal bases with their per-mode priors, the `spatial_from_*` constructors over functax's bases, the wind-stress and wind-curl operators, and `SeasonalWindForcing`.

```python
from sesmax_core import ForcingTerm, add_to
from sesmax_param import BasisForcing, ConstantInTime, SpatialBasis
```

The slot a forcing enters a model through stays in the core (`ForcingProtocol`, `ForcingTerm`, `add_to`, `add_vector_to`). Drag, Rayleigh relaxation and harmonic and biharmonic diffusion are terms of `sesmax_param.parameterizations` (sesmax#262), so a model is `dynamics + wind + drag + diffusion`. A prior sits on its leaf (`with_prior`, `lognormal`) and `priors(model)` reads them back by path (sesmax#263). Model error (sesmax#264) comes next. The design is [`docs/design/sesmax_param.md`](https://github.com/jejjohnson/sesmax/blob/main/docs/design/sesmax_param.md).
