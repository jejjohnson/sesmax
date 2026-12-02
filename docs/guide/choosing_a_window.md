---
title: Choosing a window length
short_title: Choosing a window
description: How to choose the length of a 4D-Var window from the horizon over which the gradient of the model agrees with a finite change.
---

# Choosing a window length

A 4D-Var window is as long as the gradient over it is worth following. In a chaotic model a difference between two runs grows like $e^{\lambda t}$, with $\lambda$ the leading Lyapunov exponent {cite}`lorenz1963deterministic`, and the gradient of a scalar of the window grows at the same rate. Over a long window the gradient is still the exact derivative at the point, but it stops saying how the scalar changes for a change of the finite size that an analysis increment has {cite}`lea2000sensitivity,kohl2002adjoint`.

[`horizon`](xref:api#sesmax_testing.horizon) measures where that happens. It is a measurement of the model and the state, so it has no tolerance and does not pass or fail: it returns the longest window for each size of the change.

## The horizon

Write $\mathcal{L}_t(\mathbf{x}) = \tfrac{1}{2} \Vert m_t(\mathbf{x}) \Vert^2$ for a scalar of the window of length $t$, with $m_t$ the map from the state to the state at the end of the window. For a direction $\mathbf{v}$ of unit norm and a size $\epsilon$, the central difference is

$$
d_\epsilon(t) = \frac{\mathcal{L}_t(\mathbf{x} + \epsilon \mathbf{v}) - \mathcal{L}_t(\mathbf{x} - \epsilon \mathbf{v})}{2 \epsilon}
$$ (window-central-difference)

and the horizon at the size $\epsilon$ is the longest window over which the gradient agrees with it to the tolerance $\tau$:

$$
t_\epsilon = \max \left\lbrace t : \frac{\vert \nabla \mathcal{L}_t^\top \mathbf{v} - d_\epsilon(t) \vert}{\vert \nabla \mathcal{L}_t^\top \mathbf{v} \vert} \leq \tau \right\rbrace
$$ (window-horizon)

where $\tau$ is the argument `rtol`, 0.01 by default. The check tries the windows in increasing order and stops at the first one that disagrees, so $t_\epsilon$ is 0 when even the shortest window disagrees.

| Symbol | Meaning | Shape |
| --- | --- | --- |
| $\mathbf{x}$, $\mathbf{v}$ | the state at the start of the window, a direction of unit norm | $\mathbb{R}^{D_x}$ |
| $\mathcal{L}_t$ | the scalar of the window of length $t$ | $\mathbb{R}$ |
| $\epsilon$ | the size of the change, absolute | $\mathbb{R}_{> 0}$ |
| $\tau$ | the tolerance on the relative difference, `rtol` | $\mathbb{R}_{> 0}$ |
| $t_\epsilon$ | the horizon at the size $\epsilon$, in units of time | $\mathbb{R}_{\geq 0}$ |

## Measure it

The case is the one-tier Lorenz-96 model with forty variables, from a state on its attractor, with windows that are multiples of one unit of time. The windows are the argument `windows`, in multiples of `n_steps * dt`.

```python
import jax
import jax.numpy as jnp
import numpy as np
import sesmax_testing as sxt
from sesmax_core.train import rollout

jax.config.update("jax_enable_x64", True)
model = sxt.Lorenz96.create()
x0 = jnp.asarray(np.random.default_rng(0).normal(size=40))
start = rollout(model, sxt.L96State(x=x0), dt=0.01, n_steps=2000).x[-1]
case = sxt.Case(
    name="lorenz96",
    model=model,
    state=sxt.L96State(x=start),
    dt=0.01,
    n_steps=100,
    axes=("x",),
    ghosts=0,
)
```

The horizon for two sizes of the change:

```python
limits = sxt.horizon(case, sizes=(1e-5, 1e-3), windows=(1, 2, 4, 6, 8, 12))
print(limits)
```

```text
{1e-05: 6.0, 0.001: 4.0}
```

A gradient over a window of 6 agrees with a change of 1e-5, and over a window of 4 with a change of 1e-3. Beyond them it does not.

## Read the table

[The notebook](../notebooks/window_horizon_table.ipynb) prints the relative difference behind these numbers. Each entry is the left-hand side of {eq}`window-horizon` for one window and one size, on the same case.

| Window | Norm of the gradient | $\epsilon = 10^{-7}$ | $\epsilon = 10^{-5}$ | $\epsilon = 10^{-3}$ |
| --- | --- | --- | --- | --- |
| 1 | 5.7e+01 | 2.0e-08 | 4.7e-11 | 6.1e-07 |
| 2 | 1.7e+02 | 9.7e-09 | 4.3e-09 | 4.0e-05 |
| 4 | 8.6e+03 | 1.5e-08 | 3.5e-07 | 3.5e-03 |
| 6 | 4.1e+05 | 4.0e-07 | 2.1e-03 | 1.4e+00 |
| 8 | 6.2e+06 | 8.3e-06 | 1.2e-02 | 1.0e+00 |
| 12 | 1.1e+10 | 1.3e+00 | 1.0e+00 | 1.0e+00 |

Three things follow from it.

**The horizon depends on the size of the change.** At a window of 6 the gradient is right to 4e-7 for a change of 1e-7 and wrong by 140 % for a change of 1e-3. The horizons of the notebook are 8, 6 and 4 for the three sizes, so there is no single horizon of a model, only one per size.

**The gradient grows quickly and then says nothing.** Its norm grows by a factor of about 700 from a window of 4 to a window of 8. At a window of 12 the relative difference is 1 for a change of 1e-5 and of 1e-3: the gradient is still exact at the point, but the finite change of the scalar is a negligible fraction of what the gradient predicts.

**Choose $\epsilon$ at the size of your analysis increment.** A minimiser takes steps that are as large as the increment, so the gradient has to be right for a change of that size, not for an infinitesimal one. Measure the size of a first increment from a short window, give it to `sizes`, and take a window no longer than the horizon it returns. If the increment is larger than the horizon allows for the length you want, shorten the window or cycle the window in time.

:::{note}
The horizon is for one state and one random direction (`seed`). It is a measurement, so repeat it from a few states of the attractor before relying on one number.
:::

## See also

- [Chaos and predictability](chaos_and_predictability.md): the growth of a difference that sets the horizon.
- [`gradient`](xref:api#sesmax_testing.gradient): the Taylor test of the same gradient, which sweeps $\epsilon$ and has a tolerance.
