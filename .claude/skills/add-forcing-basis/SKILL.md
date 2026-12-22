---
name: add-forcing-basis
description: Add a forcing or a reduced-order basis to sesmax — a ForcingProtocol subclass, a spatial_from_* constructor with its per-mode prior, or a TemporalBasis, with the public exports, the API page and the tests they join. Use when asked to add a forcing field, a spatial dictionary, a temporal gate or a control basis for assimilation.
---

# Add a forcing or a basis

Read "Forcing" under "The contracts" in `.claude/rules/code.md` first. A forcing returns a field; `ForcingTerm` turns that field into a tendency, so a new forcing never touches the term algebra.

## 1. Which one

| You need | Write | It goes in |
|---|---|---|
| A field as a function of time | a `ForcingProtocol` subclass | `packages/sesmax-core/src/sesmax_core/_src/forcing.py` |
| A new spatial dictionary | a `spatial_from_<name>(domain, ...)` returning a `SpatialBasis` | `packages/sesmax-param/src/sesmax_param/_src/forcing_bank.py` |
| A new time gate | a `TemporalBasis` subclass implementing `weights(t)` | `packages/sesmax-param/src/sesmax_param/_src/forcing_bank.py` |
| Atoms with several components | a `spatial_from_<name>(domain, ...)` returning a `VectorSpatialBasis`, which feeds `VectorBasisForcing` and `add_vector_to` | `packages/sesmax-param/src/sesmax_param/_src/forcing_bank.py` |

The dictionary's maths belongs upstream: a constructor evaluates a basis from `functax.basis` on `domain.coords` and does not re-derive it. The slot (`ForcingProtocol`, `ForcingTerm`, `add_to`, `add_vector_to`) is in the core, and the bases are in `sesmax-param` (#261).

## 2. Write it

A spatial constructor builds `Phi` with shape `(Ngrid, m)` and gives each mode a prior standard deviation: from a spectral density for a spectral basis (`matern_spectral_density`), prescribed for a frame.

The pieces then compose, and `coeffs` is the only control:

```python
import equinox as eqx
import jax.numpy as jnp

import sesmax_core as sx
import sesmax_param as sxp


class Tracer(sx.State):
    q: jnp.ndarray


forcing = sxp.BasisForcing(
    coeffs=jnp.zeros(2),
    spatial=sxp.SpatialBasis.from_array(jnp.eye(4)[:, :2]),
    temporal=sxp.ConstantInTime(m=2),
    grid_shape=(2, 2),
)
term = sx.ForcingTerm(forcing, place=sx.add_to("q"))
tendency = term(0.0, Tracer(q=jnp.zeros((2, 2))))
control, fixed = eqx.partition(forcing, sxp.control_filter(forcing))
```

## 3. Export and document it

Add the name to `__all__` in `sesmax_param/basis.py` (a basis) or `sesmax_param/forcing.py` (a forcing term), and in the top-level `sesmax_param/__init__.py`; a forcing of the core goes into `sesmax_core/forcing.py` and `sesmax_core/__init__.py`. `docs/api/param_basis.md`, `docs/api/param_forcing.md` and `docs/api/forcing.md` render them from there; update the row in `docs/api/index.md`, then run `uv run poe capabilities`.

## 4. Test it

Tests join `packages/sesmax-param/tests/forcing/` for a forcing term (`packages/sesmax-core/tests/core/test_forcing.py` for one of the core's) and `packages/sesmax-param/tests/test_basis.py` for a basis. Check the field's shape, that `eqx.filter_grad` reaches the coefficients, and, for a spectral basis, the prior against its density. The bar is `test_basis.py`'s check that a one-column `BasisForcing` reproduces a hand-written wind forcing.

```bash
uv run pytest --no-cov packages/sesmax-param/tests -v
```

Finish with `pre-pr-check`.
