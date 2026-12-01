# Experiment problems

The estimation half of `sesmax-experiment`: a `Problem` says which of the state, the parameters and the forcing are unknown, with what priors, over which `Window` and against which `Observations`, and the verbs `simulate` and `estimate` use it. The unknowns map a path to a `Gaussian` (re-exported from `sesmax_param`); what is not listed is fixed, and with no unknowns given the problem reads the defaults that the terms (`sesmax_param.priors`) and the components (`Component.priors`) declare. The control every method takes is whitened, $z = \mu_z + \Sigma_z^{1/2} w$, so the cost is $\mathcal{J}(w) = \frac{1}{2} \Vert w \Vert^2 + \frac{1}{2} \Vert r(w) \Vert^2$ with $r$ the stacked misfits divided by the observation error.

Run an estimation in float64 (`jax.enable_x64`): 4D-Var on a chaotic model loses digits in float32.

```python
import dataclasses

import jax
import optimistix as optx
import sesmax_experiment.problem as sxe
from sesmax_testing import Lorenz96

jax.config.update("jax_enable_x64", True)

model = Lorenz96.create(F=8.0)
window = sxe.Window(dt=0.05, n_steps=20)

# Simulate: x_t at the prior means, no observations needed
trajectory = sxe.simulate(sxe.Problem(model=model, state=state, window=window, observations=None))

# Estimate a state: y_t = x_t[::2] + ε_t, with σ_ε = 0.5
observations = sxe.Observations(values=y, std=0.5, operator=lambda s: s.x[::2])
problem = sxe.Problem(
    model=model,
    state=background,
    window=window,
    observations=observations,
    unknowns={"state": sxe.Gaussian(background, 1.0)},
)
result = sxe.estimate(problem, method=sxe.Minimise(optx.BFGS(rtol=1e-8, atol=1e-8)))

# Estimate the state and a parameter together: one more key
joint = dataclasses.replace(
    problem,
    unknowns={"state": sxe.Gaussian(background, 1.0), "params.F": sxe.Gaussian(7.0, 1.0)},
)
result = sxe.estimate(joint, method=sxe.Minimise(optx.BFGS(rtol=1e-8, atol=1e-8)))
print(result.estimate["params.F"], result.dof_signal)
```

A `Result` holds the estimate by path, the whitened Gauss–Newton posterior covariance $P = (I + J_r^\top J_r)^{-1}$ and the degrees of freedom for signal $d_s = D_z - \operatorname{tr} P$ (both from argminax), and the cost at the start, at the end and its expectation $\frac{1}{2} N_y$.

::: sesmax_experiment.problem
