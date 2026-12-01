"""The core of sesmax: what every simple Earth-system model shares.

``sesmax_core`` holds the model-agnostic machinery moved from somax (at
commit ``9cb19b3``): the state and parameter types and their constraints,
the model base classes, the term algebra, non-dimensionalisation and
standardisation (``Scales``, ``StateAffine``, ``ScaledModel``), means carried by
the solve (``Accumulated``), the
layered-fluid pieces (``ModalTransform``), and the slot a forcing
enters a model through (``ForcingProtocol``, ``ForcingTerm``); the
reduced-order bases are in ``sesmax_param``. The data-assimilation adapters, the flowjax
bridge and rollouts are in their own submodules, some behind an extra
(``[da]``, ``[flows]``); the I/O functions are also top-level and import xarray
only when called (``[xarray]``). Monitors and checkpoints are in
``sesmax_experiment``.

A model is an :class:`equinox.Module` whose ``vector_field`` is a pure
function of time, state and parameters, so ``jax.jit``, ``jax.grad`` and
``jax.vmap`` go through a whole integration window.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sesmax_core._src.accumulated import Accumulated, AccumulatedState
from sesmax_core._src.covariates import Covariates
from sesmax_core._src.driver import solve_pde
from sesmax_core._src.forcing import (
    ConstantForcing,
    ForcingProtocol,
    ForcingTerm,
    InterpolatedForcing,
    NoForcing,
    add_to,
    add_vector_to,
)
from sesmax_core._src.forcing_ops._base import (
    AbstractForcing,
    ForcingProduct,
    ForcingSum,
    TimeVaryingForcing,
)
from sesmax_core._src.forcing_ops.drag import (
    LinearDrag2D,
    LinearDrag3D,
    QuadraticDrag2D,
    QuadraticDrag3D,
)
from sesmax_core._src.forcing_ops.functional import (
    linear_drag_tendency,
    quadratic_drag_tendency,
    rayleigh_tendency,
)
from sesmax_core._src.forcing_ops.rayleigh import (
    RayleighDamping2D,
    RayleighDamping3D,
)
from sesmax_core._src.forcing_ops.relaxation import (
    linear_drag,
    rayleigh_relaxation,
)
from sesmax_core._src.gfd.inversion import (
    pressure_from_divergence,
    pv_inversion,
    streamfunction_from_vorticity,
)
from sesmax_core._src.gfd.modal import ModalTransform, StratificationProfile
from sesmax_core._src.io import (
    append_to_dataset,
    apply_scale_metadata,
    dataset_to_state,
    load_dataset,
    save_dataset,
    scales_attrs,
    snapshots_to_dataset,
    state_to_dataset,
    transform_attrs,
)
from sesmax_core._src.model import Model, TermModel
from sesmax_core._src.scaled import ScaledModel
from sesmax_core._src.scales import Scales
from sesmax_core._src.state_affine import StateAffine
from sesmax_core._src.terms import (
    Compose,
    Scaled,
    Sum,
    Term,
    TermFn,
    build_diffrax_terms,
    explicit,
    implicit,
    partition,
)
from sesmax_core._src.types import (
    Diagnostics,
    Params,
    PhysConsts,
    State,
    as_parameter,
    frozen,
    interval,
    positive,
    trainable_mask,
)
from sesmax_core.solvers import stable_step


if TYPE_CHECKING:
    from sesmax_core._src.operator_term import OperatorTerm


__version__ = "0.3.1"  # x-release-please-version

__all__ = [
    "AbstractForcing",
    "Accumulated",
    "AccumulatedState",
    "Compose",
    "ConstantForcing",
    "Covariates",
    "Diagnostics",
    "ForcingProduct",
    "ForcingProtocol",
    "ForcingSum",
    "ForcingTerm",
    "InterpolatedForcing",
    "LinearDrag2D",
    "LinearDrag3D",
    "ModalTransform",
    "Model",
    "NoForcing",
    "OperatorTerm",
    "Params",
    "PhysConsts",
    "QuadraticDrag2D",
    "QuadraticDrag3D",
    "RayleighDamping2D",
    "RayleighDamping3D",
    "Scaled",
    "ScaledModel",
    "Scales",
    "State",
    "StateAffine",
    "StratificationProfile",
    "Sum",
    "Term",
    "TermFn",
    "TermModel",
    "TimeVaryingForcing",
    "__version__",
    "add_to",
    "add_vector_to",
    "append_to_dataset",
    "apply_scale_metadata",
    "as_parameter",
    "build_diffrax_terms",
    "dataset_to_state",
    "explicit",
    "frozen",
    "implicit",
    "interval",
    "linear_drag",
    "linear_drag_tendency",
    "load_dataset",
    "partition",
    "positive",
    "pressure_from_divergence",
    "pv_inversion",
    "quadratic_drag_tendency",
    "rayleigh_relaxation",
    "rayleigh_tendency",
    "save_dataset",
    "scales_attrs",
    "snapshots_to_dataset",
    "solve_pde",
    "stable_step",
    "state_to_dataset",
    "streamfunction_from_vorticity",
    "trainable_mask",
    "transform_attrs",
]


def __getattr__(name: str) -> object:
    """Import ``OperatorTerm`` on first use.

    It needs pipekit-jax, which a plain ``import sesmax_core`` does not load.
    """
    if name == "OperatorTerm":
        from sesmax_core._src.operator_term import OperatorTerm

        return OperatorTerm
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
