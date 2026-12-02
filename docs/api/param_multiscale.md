# Param: multiscale

The residual of a coarse model against a fine one, in the package `sesmax-param` (import `sesmax_param`). For a linear restriction $\mathcal{R}$ from the full state $\mathbf{x}$ to the kept state $\bar{\mathbf{x}} = \mathcal{R} \mathbf{x}$, what is kept obeys $\mathrm{d}\bar{\mathbf{x}} / \mathrm{d}t = f_c(\bar{\mathbf{x}}) + \mathbf{s}(\mathbf{x})$ exactly, with the subgrid tendency $\mathbf{s}(\mathbf{x}) = \mathcal{R} f(\mathbf{x}) - f_c(\mathcal{R} \mathbf{x})$ in the tendency units of the kept state. It is the target a closure is fitted to offline, and its size says how much the coarse model is missing. This is step M2 of the multiscale design, face 1 (sesmax#267).

`residual(fine, coarse, restrict)` takes the two models (each a `Model` or a function of its state that returns a tendency) and the restriction, and returns a function `s(state, t=0.0, args=None)` of the full state. It is an Equinox module, so `jax.vmap` maps it over samples and `jax.grad` reaches the leaves of both models.

## Recipe: fit a polynomial closure offline

On the two-tier Lorenz-96 model the restriction keeps the slow variables $X_k$, the coarse model is the one-tier `Lorenz96`, and the residual is the coupling term $-(hc/b) \sum_j Y_{j,k}$. The fast variables are stored with the fast index first, so the sum for sector $k$ is over `y.reshape(J, K)[:, k]`. A closure in the kept state is a polynomial $c(X_k) = \sum_p a_p X_k^p$ (Wilks, 2005), fitted by least squares on the first half of the samples and scored on the second.

```python
import jax
import numpy as np
from sesmax_param import residual
from sesmax_testing import L96State, Lorenz96, Lorenz96t

F = 20.0
fine = Lorenz96t.create(F=F, h=1.0, b=10.0, c=10.0)
s = residual(fine, Lorenz96.create(F=F), lambda state: L96State(x=state.x))

# traj: an L96TState of N samples of a run of the fine model, x of shape (N, K)
S, X = np.asarray(jax.vmap(s)(traj).x), np.asarray(traj.x)        # (N, K) each
n = len(X) // 2
A = lambda x: np.stack([x.ravel() ** p for p in range(4)], 1)       # cubic
a = np.linalg.lstsq(A(X[:n]), S[:n].ravel(), rcond=None)[0]
explained = 1 - np.var(S[n:].ravel() - A(X[n:]) @ a) / np.var(S[n:])
```

With $K = 36$, $J = 10$, $F = 20$, $h = 1$, $b = c = 10$ and 2,000 time units after a spin-up of 1,000, a linear closure explains about half of the residual's variance and a cubic one slightly more; what a function of the present kept state cannot explain is left to a memory or a noise term.

::: sesmax_param.multiscale
