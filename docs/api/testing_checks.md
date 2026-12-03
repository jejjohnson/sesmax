# Model checks

Checks that take any sesmax model and say whether its code keeps its equations, in the package `sesmax-testing` (import `sesmax_testing`). A `Case` holds a model, a state that is random in every field and in every cell, and what is known about them: the invariants, the periodic axes, the land. Each check turns the case into the arguments of a check of `pipekit_array.testing` and returns a `Report`: the number it measured, the tolerance and whether it passed. `report.raise_if_failed()` makes it a test, and `print(report)` a line of a notebook or a run report. The checks run in float64. This is steps T2 and T3 of the testing design (sesmax#258, sesmax#105).

| Check | Measures | Default tolerance |
|---|---|---|
| `conservation` | the ratio $\rho = \vert \sum_i g_i f_i \vert / \sum_i \vert g_i f_i \vert$ of the tendency $f$ and the gradient $g$ of each invariant | 1e-14 |
| `translation` | $\max \vert f(S x) - S f(x) \vert / \max \vert f(x) \vert$, with $S$ a roll along the periodic axes | 1e-13 |
| `boundary` | $\max \vert m(x) - B\, m(x) \vert / \max \vert B\, m(x) \vert$ after a run $m$, on the interior and on the ghost ring apart | 1e-14 |
| `contract` | the structure of the tendency, `jit`, `vmap`, gradients on the model's leaves, and located fields against arrays | no failure |
| `reference` | $\max \vert x_T - x_\mathrm{ref} \vert / \max \vert x_\mathrm{ref} \vert$ against a run stored by `store_reference` | 1e-12 |
| `adjoint` | $\vert \langle M v, w \rangle - \langle v, M^\top w \rangle \vert$ relative to the larger product of norms, with $M$ the tangent-linear model of a window from forward mode and $M^\top$ from reverse mode | 1e-12 |
| `gradient` | how far the smallest slope of $\log r(\epsilon)$ falls short of 2, with $r$ the Taylor remainder of the reverse-mode gradient of $\frac{1}{2} \Vert m(x) \Vert^2$ over a window, along a direction that moves each field in proportion to its own size | 0.1 (a slope of 1.9) |
| `convergence` | how far the last observed order $p = \log_2 e(\Delta) / e(\Delta / 2)$ falls short of the case's `order`, against an exact solution or a fine run | 0.2 |

`horizon(case, sizes=...)` measures $t_\epsilon$, the longest window over which the gradient agrees with a central difference of size $\epsilon$; it has no tolerance and returns a dictionary, and the [window guide](../../choosing-a-window/) shows how to read it. `check_all(case)` runs every check that applies to a case (`checks_for`), and `run_id` names a check or a case for `pytest.mark.parametrize`. `lorenz96_two_tier()` is a ready case: the two-tier Lorenz-96 model at $F = 20$ on its attractor, whose `growth_rate` records how fast a small difference grows in its coarse model.

Checking one model while writing it:

```python
import jax
import sesmax_testing as sxt
from gridax import area_sum
from sesmax_ocean.swm import NonlinearShallowWater2D, NonlinearSW2DState

with jax.enable_x64(True):
    model = NonlinearShallowWater2D.create(nx=32, ny=24, Lx=1e6, Ly=8e5)
    noise = jax.random.normal(jax.random.key(0), (3, 26, 34))
    state = NonlinearSW2DState(
        thickness=500.0 + noise[0],
        zonal_velocity=0.1 * noise[1],
        meridional_velocity=0.1 * noise[2],
    )

case = sxt.Case(
    name="nonlinear",
    model=model,
    state=state,
    dt=600.0,
    invariants={"mass": lambda m, x: area_sum(x.thickness, m.grid)},
    periodic=("y", "x"),
)
for report in sxt.check_all(case):
    print(report)
```

::: sesmax_testing.checks
