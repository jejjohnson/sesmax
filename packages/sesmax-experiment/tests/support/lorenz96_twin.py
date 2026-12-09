"""The Lorenz-96 twin of the experiment design, shared by the method tests.

Lorenz-96 with 40 variables spun up from a perturbed equilibrium, 20 steps of
0.05, every second variable observed with noise 0.5 (N_y = 400), and a
background one prior draw (standard deviation 1) away from the truth, with
seed 0; the same draws as ``tests/problem/test_problem.py``. Call it under
``jax.enable_x64``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from sesmax_core.train import rollout
from sesmax_experiment.problem import Observations, TimeWindow
from sesmax_testing import L96State, Lorenz96


WINDOW = TimeWindow(dt=0.05, n_steps=20)
N_Y = 400


def twin() -> tuple[L96State, L96State, Observations]:
    """The truth at the start, the background, and the observations."""
    spun = rollout(
        Lorenz96.create(F=8.0),
        L96State(x=8.0 + jnp.sin(jnp.arange(40.0))),
        dt=0.05,
        n_steps=400,
    )
    truth = L96State(x=spun.x[-1])
    k_background, k_noise = jax.random.split(jax.random.key(0))
    background = L96State(x=truth.x + jax.random.normal(k_background, (40,)))
    seen = rollout(Lorenz96.create(F=8.0), truth, dt=0.05, n_steps=20).x[:, ::2]
    y = seen + 0.5 * jax.random.normal(k_noise, seen.shape)
    observations = Observations(values=y, std=0.5, operator=lambda s: s.x[::2])
    return truth, background, observations
