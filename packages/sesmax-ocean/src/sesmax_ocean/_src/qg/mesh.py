"""The quasi-geostrophic models on a triangle mesh.

The equations, the parameters and the constants are those of
:mod:`sesmax_ocean._src.qg.barotropic` and :mod:`sesmax_ocean._src.qg.baroclinic`; the
state is one value per vertex, and the operators are meshax's finite volumes on the
median dual.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import einx
import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PyTree

from sesmax_core import (
    Diagnostics,
    ModalTransform,
    State,
    StratificationProfile,
    Term,
    TermFn,
    as_parameter,
)
from sesmax_core.forcing import ConstantForcing, ForcingTerm, add_to
from sesmax_ocean._src.errors import ConfigurationError, GeometryError
from sesmax_ocean._src.meshes import COAST, missing_meshax
from sesmax_ocean._src.qg.baroclinic import (
    BaroclinicQGParams,
    BaroclinicQGPhysConsts,
)
from sesmax_ocean._src.qg.barotropic import (
    BarotropicQGParams,
    BarotropicQGPhysConsts,
    _is_none,
    wind_curl,
)
from sesmax_ocean._src.qg.coast import WallSolution, solve_walls, wall_solution
from sesmax_ocean._src.terms import LateralViscosity, SumOfTerms, VorticityDrag


if TYPE_CHECKING:
    from meshax import MeshGeometry, TriMesh


class BarotropicMeshQGState(State):
    """State for the barotropic quasi-geostrophic model on a mesh.

    Attributes:
        potential_vorticity: The PV anomaly q = ζ = ∇²ψ, one value per vertex.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.qg import BarotropicMeshQGState
        >>> BarotropicMeshQGState(
        ...     potential_vorticity=jnp.zeros(12)
        ... ).potential_vorticity.shape
        (12,)
    """

    scale_kinds: ClassVar[dict[str, str]] = {"potential_vorticity": "vorticity"}

    potential_vorticity: Float[Array, " vertex"]


class BarotropicMeshQGDiagnostics(Diagnostics):
    """Diagnostics for the barotropic QG model on a mesh.

    Attributes:
        streamfunction: The streamfunction ψ, at the vertices.
        zonal_velocity: u = −∂ᵧψ, one value per cell.
        meridional_velocity: v = ∂ₓψ, one value per cell.
        kinetic_energy: ∫ ½ (u² + v²) dA.
        enstrophy: ∫ ½ q² dA.
        relative_vorticity: ζ = ∇²ψ, at the vertices.

    Examples:
        >>> import jax.numpy as jnp
        >>> import numpy as np
        >>> from sesmax_ocean.meshes import basin_mesh
        >>> from sesmax_ocean.qg import BarotropicMeshQG, BarotropicMeshQGState
        >>> square = 1.0e6 * np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
        >>> model = BarotropicMeshQG.create(basin_mesh(square, coast=2.5e5))
        >>> rest = BarotropicMeshQGState(
        ...     potential_vorticity=jnp.zeros(model.mesh.n_vertices)
        ... )
        >>> sorted(model.diagnose(rest).invariants())
        ['enstrophy', 'kinetic_energy']
    """

    streamfunction: Float[Array, " vertex"]
    zonal_velocity: Float[Array, " cell"]
    meridional_velocity: Float[Array, " cell"]
    kinetic_energy: Float[Array, ""]
    enstrophy: Float[Array, ""]
    relative_vorticity: Float[Array, " vertex"]

    def invariants(self) -> dict[str, Float[Array, ""]]:
        """The energy and the enstrophy, under the names of the model on a grid."""
        return {"kinetic_energy": self.kinetic_energy, "enstrophy": self.enstrophy}


class _MeshQG(SumOfTerms):
    """What the quasi-geostrophic models on a mesh share: all but the inversion.

    A field has one value per vertex, after a layer in a layered model.
    """

    params: Any
    consts: Any
    geometry: MeshGeometry
    interior: Float[Array, " vertex"]
    y_offset: Float[Array, " vertex"]
    wind_forcing: Float[Array, " vertex"]
    #: The streamfunction that :meth:`vector_field` shares between the terms.
    _psi: Float[Array, "*layer vertex"] | None = eqx.field(default=None, repr=False)
    #: The discretisation of the advection, which a manifest records. The flux of a
    #: streamfunction has no divergence, so the centred form keeps ∫ q dA and, but
    #: for the coast, ∫ ½ (q + βy)² dA; it keeps the energy only as the mesh is
    #: refined, unlike Arakawa's Jacobian on a grid.
    jacobian: ClassVar[str] = "median_dual_centred"

    @property
    def mesh(self) -> TriMesh:
        """The mesh, with its ``vertices`` (m) and ``cell_vertices``."""
        return self.geometry.mesh

    @property
    def smallest_spacing(self) -> float:
        """The shortest edge (m), which bounds the time step."""
        return float(np.min(self.geometry.edge_length))

    @property
    def largest_spacing(self) -> float:
        """The longest edge (m), which a deformation radius is held against."""
        return float(np.max(self.geometry.edge_length))

    @property
    def coast_spacing(self) -> float:
        """The mean edge with an end on the coast (m).

        The resolution checks hold the width of a boundary current against it.
        """
        on_coast = np.asarray(self.interior)[self.mesh.edge_vertices] == 0.0
        return float(np.mean(np.asarray(self.geometry.edge_length)[on_coast.any(1)]))

    @property
    def beta_y(self) -> Float[Array, " vertex"]:
        """The planetary vorticity β (y − y₀), with β = ``consts.coriolis_gradient``."""
        return self.consts.coriolis_gradient * self.y_offset

    def _invert_pv(
        self, q: Float[Array, "*layer vertex"]
    ) -> Float[Array, "*layer vertex"]:
        """The streamfunction of a PV anomaly, zero on the coast."""
        raise NotImplementedError

    def _streamfunction(
        self, q: Float[Array, "*layer vertex"]
    ) -> Float[Array, "*layer vertex"]:
        """ψ of q: the one :meth:`vector_field` shares, or a new inversion."""
        return self._invert_pv(q) if self._psi is None else self._psi

    @property
    def terms(self) -> Term:
        """The right-hand side as a sum: dynamics + wind + drag + viscosity."""
        return TermFn(self.dynamics) + self.wind + self.drag + self.viscosity

    @property
    def wind(self) -> ForcingTerm:
        """The wind on the vorticity."""
        raise NotImplementedError

    @property
    def drag(self) -> VorticityDrag:
        """The bottom drag on the relative vorticity."""
        raise NotImplementedError

    def dynamics(self, t: float, state: PyTree, args: PyTree | None = None) -> PyTree:
        """The advection of the total PV, −∇·(u (q + βy))."""
        import meshax as mx

        potential_vorticity = state.potential_vorticity
        # ψ from q
        streamfunction = self._streamfunction(potential_vorticity)
        # the area flux of u = k × ∇ψ through each face of the dual
        flux = mx.dual_flux_from_streamfunction(streamfunction, self.geometry)
        # q + βy, the total PV
        total_vorticity = einx.add(
            "... vertex, vertex -> ... vertex",
            self._with_coast(potential_vorticity),
            self.beta_y,
        )
        # ∂ₜq = −∇·(u (q + βy))
        advection = mx.advect(
            total_vorticity, flux, self.geometry, at="vertex", scheme=mx.Centred()
        )
        return type(state)(potential_vorticity=advection)

    @property
    def viscosity(self) -> LateralViscosity:
        """The lateral viscosity, ν ∇²q."""
        return LateralViscosity(
            self.params.lateral_viscosity,
            lambda field, at: self._laplacian(self._with_coast(field), at),
            fields=(("potential_vorticity", "vertex"),),
        )

    def _offshore(self, field: Float[Array, "*layer vertex"]) -> Any:
        """``field``, and zero on the coast."""
        return einx.multiply(
            "... vertex, vertex -> ... vertex",
            field,
            jnp.asarray(self.interior, field.dtype),
        )

    def _with_coast(
        self, q: Float[Array, "*layer vertex"]
    ) -> Float[Array, "*layer vertex"]:
        """q with the PV that the tendency reads on the coast: q itself here."""
        return q

    def _curl_of_flow(
        self, psi: Float[Array, "*layer vertex"]
    ) -> Float[Array, "*layer vertex"]:
        """∇²ψ offshore, and zero on the coast, where the flow slips freely."""
        return self._offshore(self._laplacian(psi, "vertex"))

    def _laplacian(self, field: Any, at: str) -> Any:
        """meshax's Laplacian at the vertices, the one the inversion undoes."""
        import meshax as mx

        return mx.laplacian(field, self.geometry, at=at)

    def vector_field(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        """The PV anomaly tendency: the sum :attr:`terms`, zero on the coast.

        ψ is inverted once here and shared by the dynamics and the drag.
        """
        # ψ from q, once
        streamfunction = self._invert_pv(state.potential_vorticity)
        shared = eqx.tree_at(
            lambda model: model._psi, self, streamfunction, is_leaf=_is_none
        )
        return self.apply_boundary_conditions(shared.terms(t, state, args))

    def apply_boundary_conditions(self, state: PyTree) -> PyTree:
        """q = 0 at the vertices on the coast (free slip)."""
        return type(state)(
            potential_vorticity=self._offshore(state.potential_vorticity)
        )

    def _flow(
        self, streamfunction: Float[Array, "*layer vertex"]
    ) -> tuple[Float[Array, "*layer cell"], Float[Array, "*layer cell"]]:
        """(u, v) = (−∂ᵧψ, ∂ₓψ), one per cell."""
        import meshax as mx

        slope = mx.cell_gradient(streamfunction, self.geometry)
        return -slope[..., 1], slope[..., 0]

    @classmethod
    def _of(cls, mesh: TriMesh, wind_profile: str) -> dict[str, Any]:
        """The fields that a mesh and the shape of the wind decide.

        Raises:
            ImportError: If meshax is not installed (the ``mesh`` extra).
            GeometryError: If the mesh has another boundary than the coast.
        """
        try:
            import meshax as mx
        except ImportError as error:
            raise ImportError(missing_meshax(cls.__name__)) from error

        if set(mesh.tag_names) != {COAST}:
            raise GeometryError(
                f"{cls.__name__} needs a mesh with coasts alone around it, tagged "
                f"{COAST!r}; got boundaries tagged {mesh.tag_names}"
            )
        y = np.asarray(mesh.vertices)[:, 1]
        length = float(np.ptp(y))
        northward = jnp.asarray(y - y.min())
        return {
            "geometry": mx.plane_geometry(mesh),
            "interior": jnp.asarray(mesh.interior, northward.dtype),
            # y − y₀, which consts.coriolis_gradient multiplies
            "y_offset": northward - length / 2.0,
            "wind_forcing": wind_curl(wind_profile, northward, length),
        }


class BarotropicMeshQG(_MeshQG):
    """Barotropic quasi-geostrophic model on a triangle mesh.

    ∂ₜq = −∇·(u (q + βy)) + τ₀ F − κ ∇²ψ + ν ∇²q, with ∇²ψ = q and u = k × ∇ψ. It is
    the equation of `BarotropicQG`, since ∇·(u x) = J(ψ, x) for that flow, on a basin
    of any shape whose coast has ψ = 0 and q = 0 (free slip). ψ = 0 holds on islands
    too, so no net flow passes between an island and the mainland.

    Algorithm:
        1. Invert the PV once: G ψ = −W q, with ψ = 0 on the coast, G the stiffness
           matrix of the cotangent weights and W the areas around the vertices.
        2. Sum the terms: the centred flux of q + βy through the median dual, the
           wind, the drag and the viscosity, the drag reading the same ψ.
        3. Hold the coast, where q does not change.

    The inversion is a sparse LU of SciPy on the host, factorised once
    (``meshax.solvers.HostLU``). ``jit`` and ``grad`` go through it, and ``vmap``
    solves one member at a time. The host's thread does not see a
    ``jax.enable_x64()`` context, so set ``jax_enable_x64`` in ``jax.config``.

    Attributes:
        params: Differentiable parameters, those of `BarotropicQG`.
        consts: Physical constants, those of `BarotropicQG`.
        geometry: The mesh and its lengths and areas (``meshax.MeshGeometry``).
        stiffness: G, with ψ = 0 on the coast (``meshax.solvers.EllipticOperator``).
        interior: One at the vertices offshore, zero on the coast.
        y_offset: y − y₀ at the vertices, from the middle of the basin.
        wind_forcing: F, the normalised curl of the wind stress, at the vertices.

    Examples:
        A round basin, spun by the wind from rest:

        >>> import jax.numpy as jnp
        >>> import numpy as np
        >>> from sesmax_ocean.meshes import basin_mesh
        >>> from sesmax_ocean.qg import BarotropicMeshQG, BarotropicMeshQGState
        >>> angle = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
        >>> coastline = 5.0e5 * np.stack([np.cos(angle), np.sin(angle)], axis=1)
        >>> mesh = basin_mesh(coastline, coast=1.0e5)
        >>> model = BarotropicMeshQG.create(mesh, wind_amplitude=1e-12)
        >>> rest = BarotropicMeshQGState(
        ...     potential_vorticity=jnp.zeros(mesh.n_vertices)
        ... )
        >>> tendency = model.vector_field(0.0, rest).potential_vorticity
        >>> (
        ...     tendency.shape == (mesh.n_vertices,),
        ...     bool(jnp.abs(tendency).max() > 0.0),
        ... )
        (True, True)
    """

    params: BarotropicQGParams
    consts: BarotropicQGPhysConsts
    stiffness: Any = eqx.field(kw_only=True)

    def _invert_pv(self, q: Float[Array, " vertex"]) -> Float[Array, " vertex"]:
        """The streamfunction of a PV anomaly: G ψ = −W q, with ψ = 0 on the coast."""
        from meshax import solvers

        # −W q
        source = -jnp.asarray(self.geometry.vertex_area, q.dtype) * q
        return solvers.solve_poisson(self.stiffness, source, solver=solvers.HostLU())

    @property
    def wind(self) -> ForcingTerm:
        """The wind, τ₀ F with F the normalised curl of the stress."""
        # τ₀ F
        curl = self.params.wind_amplitude * self.wind_forcing
        return ForcingTerm(ConstantForcing(curl), place=add_to("potential_vorticity"))

    @property
    def drag(self) -> VorticityDrag:
        """The bottom drag, −κ ∇²ψ, on the relative vorticity."""
        return VorticityDrag(self.params.bottom_drag, self._relative_vorticity)

    def _relative_vorticity(
        self, q: Float[Array, " vertex"]
    ) -> Float[Array, " vertex"]:
        """ζ = ∇²ψ of the streamfunction that q inverts to, zero on the coast."""
        return self._curl_of_flow(self._streamfunction(q))

    def diagnose(self, state: PyTree) -> BarotropicMeshQGDiagnostics:
        """The streamfunction, the velocity, the energy and the enstrophy."""
        import meshax as mx

        potential_vorticity = state.potential_vorticity
        # ψ = (∇²)⁻¹ q
        streamfunction = self._invert_pv(potential_vorticity)
        # (u, v) = (−∂ᵧψ, ∂ₓψ), one per cell
        zonal_velocity, meridional_velocity = self._flow(streamfunction)
        speed_square = zonal_velocity**2 + meridional_velocity**2
        return BarotropicMeshQGDiagnostics(
            streamfunction=streamfunction,
            zonal_velocity=zonal_velocity,
            meridional_velocity=meridional_velocity,
            kinetic_energy=mx.area_sum(0.5 * speed_square, self.geometry, at="cell"),
            enstrophy=mx.area_sum(
                0.5 * potential_vorticity**2, self.geometry, at="vertex"
            ),
            relative_vorticity=self._curl_of_flow(streamfunction),
        )

    @staticmethod
    def create(
        mesh: TriMesh,
        *,
        coriolis_parameter: float = 1e-4,
        coriolis_gradient: float = 1.6e-11,
        lateral_viscosity: float = 0.0,
        bottom_drag: float = 0.0,
        wind_amplitude: float = 0.0,
        wind_profile: str = "doublegyre",
    ) -> BarotropicMeshQG:
        """Convenience factory.

        Args:
            mesh: The mesh of the basin, in metres, with ``"coast"`` as its only
                tag, such as :func:`sesmax_ocean.meshes.basin_mesh` makes.
            coriolis_parameter: The reference Coriolis parameter f₀ (1/s).
            coriolis_gradient: β, the meridional gradient of f (1/(m s)).
            lateral_viscosity: The harmonic viscosity ν (m²/s).
            bottom_drag: The linear bottom drag κ (1/s).
            wind_amplitude: The amplitude τ₀ of the wind forcing.
            wind_profile: The profile F of the curl of the wind stress over the
                extent L_y of the basin: ``"doublegyre"`` gives −sin(2πy/L_y),
                ``"single"`` sin(πy/L_y), with y from its southernmost point.

        Returns:
            A ``BarotropicMeshQG`` model instance.

        Raises:
            ImportError: If meshax is not installed (the ``mesh`` extra).
            GeometryError: If the mesh has another boundary than the coast.

        Examples:
            >>> import numpy as np
            >>> from sesmax_ocean.meshes import basin_mesh
            >>> from sesmax_ocean.qg import BarotropicMeshQG
            >>> square = 1.0e6 * np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
            >>> model = BarotropicMeshQG.create(basin_mesh(square, coast=2.5e5))
            >>> 2.0e5 < model.coast_spacing < 3.0e5
            True
        """
        fields = BarotropicMeshQG._of(mesh, wind_profile)

        import meshax as mx
        from meshax import solvers

        return BarotropicMeshQG(
            **fields,
            stiffness=solvers.stiffness_operator(
                fields["geometry"], boundary={COAST: mx.Dirichlet(0.0)}
            ),
            params=BarotropicQGParams(
                lateral_viscosity=as_parameter(lateral_viscosity),
                bottom_drag=as_parameter(bottom_drag),
                wind_amplitude=as_parameter(wind_amplitude),
            ),
            consts=BarotropicQGPhysConsts(
                coriolis_parameter=coriolis_parameter,
                coriolis_gradient=coriolis_gradient,
            ),
        )


class BaroclinicMeshQGState(State):
    """State for the multilayer quasi-geostrophic model on a mesh.

    Attributes:
        potential_vorticity: The PV anomaly qₖ of each layer, one value per vertex.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.qg import BaroclinicMeshQGState
        >>> BaroclinicMeshQGState(
        ...     potential_vorticity=jnp.zeros((3, 12))
        ... ).potential_vorticity.shape
        (3, 12)
    """

    scale_kinds: ClassVar[dict[str, str]] = {"potential_vorticity": "vorticity"}

    potential_vorticity: Float[Array, "layer vertex"]


class BaroclinicMeshQGDiagnostics(Diagnostics):
    """Diagnostics for the multilayer QG model on a mesh.

    Attributes:
        streamfunction: The streamfunction ψₖ of each layer, at the vertices.
        zonal_velocity: uₖ = −∂ᵧψₖ, one value per cell.
        meridional_velocity: vₖ = ∂ₓψₖ, one value per cell.
        kinetic_energy: ∫ ½ (uₖ² + vₖ²) dA of each layer.
        total_kinetic_energy: Σₖ ∫ ½ (uₖ² + vₖ²) dA.
        enstrophy: ∫ ½ qₖ² dA of each layer.
        total_enstrophy: Σₖ ∫ ½ qₖ² dA.
        relative_vorticity: ζₖ = ∇²ψₖ, at the vertices.
        rossby_radii: The deformation radius of each vertical mode.

    Examples:
        >>> import jax.numpy as jnp
        >>> import numpy as np
        >>> from sesmax_ocean.meshes import basin_mesh
        >>> from sesmax_ocean.qg import BaroclinicMeshQG, BaroclinicMeshQGState
        >>> square = 1.0e6 * np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
        >>> model = BaroclinicMeshQG.create(basin_mesh(square, coast=2.5e5))
        >>> rest = BaroclinicMeshQGState(
        ...     potential_vorticity=jnp.zeros((3, model.mesh.n_vertices))
        ... )
        >>> sorted(model.diagnose(rest).invariants())
        ['total_enstrophy', 'total_kinetic_energy']
    """

    streamfunction: Float[Array, "layer vertex"]
    zonal_velocity: Float[Array, "layer cell"]
    meridional_velocity: Float[Array, "layer cell"]
    kinetic_energy: Float[Array, " layer"]
    total_kinetic_energy: Float[Array, ""]
    enstrophy: Float[Array, " layer"]
    total_enstrophy: Float[Array, ""]
    relative_vorticity: Float[Array, "layer vertex"]
    rossby_radii: Float[Array, " mode"]

    def invariants(self) -> dict[str, Float[Array, ""]]:
        """The energy and the enstrophy, under the names of the model on a grid."""
        return {
            "total_kinetic_energy": self.total_kinetic_energy,
            "total_enstrophy": self.total_enstrophy,
        }


class BaroclinicMeshQG(_MeshQG):
    """Multilayer quasi-geostrophic model on a triangle mesh.

    ∂ₜqₖ = −∇·(uₖ (qₖ + βy)) + ν ∇²qₖ in each layer k, plus the wind τ₀ F / H₁ on the
    top layer and the drag −κ ζ_K on the bottom one, with q = (∇² − f₀² A) ψ. It is
    the equation of `BaroclinicQG` on a basin of any shape, whose coast, that of its
    islands too, is free slip.

    Algorithm:
        1. Project the PV on the vertical modes: q̃ = C_lm q.
        2. Solve per mode m: (G + f₀² λₘ W) ψ̃ₘ = −W q̃ₘ, with ψ̃ = 0 on the coast, G
           the stiffness matrix of the cotangent weights and W the areas around the
           vertices.
        3. Add to each mode the constant on the coast that keeps the volume of every
           layer, ∫ ψ̃ₘ dA = 0, as `BaroclinicQG` does. The coast is one body of water's,
           so ψₖ is one number on it.
        4. Project back on the layers, ψ = C_ml ψ̃.
        5. Sum the terms, the drag reading the same ψ, and hold the coast.

    The inversion is that of `BarotropicMeshQG`, a sparse LU on the host per mode, with
    the same limits. f₀ is read at every call, so ``grad`` reaches it.

    Attributes:
        params: Differentiable parameters, those of `BaroclinicQG`.
        consts: Physical constants, those of `BaroclinicQG`.
        geometry: The mesh and its lengths and areas (``meshax.MeshGeometry``).
        interior: One at the vertices offshore, zero on the coast.
        y_offset: y − y₀ at the vertices, from the middle of the basin.
        wind_forcing: F, the normalised curl of the wind stress, at the vertices.
        modal: Precomputed modal transform.
        strat: Stratification profile.
        walls: The solution that is one on the coast, with which the inversion keeps
            the volume of each layer, or ``None`` for ψ = 0 on the coast.

    Examples:
        The wind reaches only the top layer:

        >>> import jax.numpy as jnp
        >>> import numpy as np
        >>> from sesmax_ocean.meshes import basin_mesh
        >>> from sesmax_ocean.qg import BaroclinicMeshQG, BaroclinicMeshQGState
        >>> square = 1.0e6 * np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
        >>> mesh = basin_mesh(square, coast=2.0e5)
        >>> model = BaroclinicMeshQG.create(mesh, wind_amplitude=1e-9)
        >>> rest = BaroclinicMeshQGState(
        ...     potential_vorticity=jnp.zeros((3, mesh.n_vertices))
        ... )
        >>> tendency = model.vector_field(0.0, rest).potential_vorticity
        >>> (
        ...     bool(jnp.abs(tendency[0]).max() > 0.0),
        ...     float(jnp.abs(tendency[1:]).max()),
        ... )
        (True, 0.0)
    """

    params: BaroclinicQGParams
    consts: BaroclinicQGPhysConsts
    modal: ModalTransform = eqx.field(kw_only=True)
    strat: StratificationProfile = eqx.field(kw_only=True)
    walls: WallSolution | None = eqx.field(kw_only=True, default=None)

    @property
    def helmholtz_lambdas(self) -> Float[Array, " mode"]:
        """f₀² λₘ, the modal eigenvalues λₘ scaled by ``consts.coriolis_parameter``."""
        return self.consts.coriolis_parameter**2 * self.modal.eigenvalues

    def _solve_modes(
        self, q: Float[Array, "mode vertex"], lambdas: Float[Array, " mode"]
    ) -> Float[Array, "mode vertex"]:
        """ψ̃ₘ of (∇² − f₀² λₘ) ψ̃ₘ = q̃ₘ, zero on the coast."""
        import meshax as mx
        from meshax import solvers

        # −W q̃
        source = -einx.multiply(
            "mode vertex, vertex -> mode vertex",
            q,
            jnp.asarray(self.geometry.vertex_area, q.dtype),
        )
        modes = []
        for index in range(self.modal.eigenvalues.shape[0]):
            # G + f₀² λₘ W, with ψ̃ = 0 on the coast
            operator = solvers.helmholtz_operator(
                self.geometry,
                shift=lambdas[index],
                boundary={COAST: mx.Dirichlet(0.0)},
            )
            # (G + f₀² λₘ W) ψ̃ₘ = −W q̃ₘ
            modes.append(
                solvers.solve_helmholtz(
                    operator, source[index], solver=solvers.HostLU()
                )
            )
        return jnp.stack(modes)

    def _invert_pv(
        self, q: Float[Array, "layer vertex"]
    ) -> Float[Array, "layer vertex"]:
        """The streamfunction of each layer's PV anomaly, constant on the coast."""
        lambdas = self.helmholtz_lambdas
        # q̃ = C_lm q
        modal_streamfunction = self._solve_modes(self.modal.to_modal(q), lambdas)
        if self.walls is not None:
            homogeneous = wall_solution(self, lambdas)
            area = jnp.asarray(self.geometry.vertex_area, q.dtype)

            def integral(field: Float[Array, "mode vertex"]) -> Float[Array, " mode"]:
                return einx.dot("mode vertex, vertex -> mode", field, area)

            # αₘ = −∫ ψ̃ₘ dA / ∫ hₘ dA
            wall_value = -integral(modal_streamfunction) / integral(homogeneous)
            # ψ̃ₘ + αₘ hₘ
            modal_streamfunction = modal_streamfunction + einx.multiply(
                "mode, mode vertex -> mode vertex", wall_value, homogeneous
            )
        # ψ = C_ml ψ̃
        return self.modal.to_layer(modal_streamfunction)

    def _with_coast(
        self, q: Float[Array, "layer vertex"]
    ) -> Float[Array, "layer vertex"]:
        """q with qₖ = −f₀² Σⱼ Aₖⱼ ψⱼ on the coast, where ζ = 0."""
        if self.walls is None:
            return q
        streamfunction = self._streamfunction(q)
        # −f₀² λₘ ψ̃ₘ
        stretching = self.modal.to_layer(
            einx.multiply(
                "mode, mode vertex -> mode vertex",
                -self.helmholtz_lambdas,
                self.modal.to_modal(streamfunction),
            )
        )
        return jnp.where(self.interior > 0.0, q, stretching)

    @property
    def wind(self) -> ForcingTerm:
        """The wind on the top layer, τ₀ F / H₁."""
        # τ₀ F / H₁
        curl = self.params.wind_amplitude * self.wind_forcing / self.strat.H[0]
        forcing = ConstantForcing(curl)
        return ForcingTerm(forcing, place=add_to("potential_vorticity", layer=0))

    @property
    def drag(self) -> VorticityDrag:
        """The bottom drag, −κ ∇²ψ_K on the bottom layer."""
        return VorticityDrag(self.params.bottom_drag, self._bottom_vorticity, layer=-1)

    def _bottom_vorticity(
        self, q: Float[Array, "layer vertex"]
    ) -> Float[Array, " vertex"]:
        """ζ_K = ∇²ψ_K of the bottom layer, from the inversion of q."""
        return self._curl_of_flow(self._streamfunction(q)[-1])

    def diagnose(self, state: PyTree) -> BaroclinicMeshQGDiagnostics:
        """The streamfunction, the velocity, the energy and the enstrophy per layer."""
        import meshax as mx

        potential_vorticity = state.potential_vorticity
        streamfunction = self._invert_pv(potential_vorticity)
        # (uₖ, vₖ) = (−∂ᵧψₖ, ∂ₓψₖ), one per cell
        zonal_velocity, meridional_velocity = self._flow(streamfunction)
        speed_square = zonal_velocity**2 + meridional_velocity**2
        kinetic_energy = mx.area_sum(0.5 * speed_square, self.geometry, at="cell")
        enstrophy = mx.area_sum(
            0.5 * potential_vorticity**2, self.geometry, at="vertex"
        )
        return BaroclinicMeshQGDiagnostics(
            streamfunction=streamfunction,
            zonal_velocity=zonal_velocity,
            meridional_velocity=meridional_velocity,
            kinetic_energy=kinetic_energy,
            total_kinetic_energy=einx.sum("[layer]", kinetic_energy),
            enstrophy=enstrophy,
            total_enstrophy=einx.sum("[layer]", enstrophy),
            relative_vorticity=self._curl_of_flow(streamfunction),
            rossby_radii=self.modal.rossby_radii,
        )

    @staticmethod
    def create(
        mesh: TriMesh,
        *,
        coriolis_parameter: float = 9.375e-5,
        coriolis_gradient: float = 1.754e-11,
        H: Sequence[float] = (400.0, 1100.0, 2600.0),
        g_prime: Sequence[float] = (9.81, 0.025, 0.0125),
        lateral_viscosity: float = 0.0,
        bottom_drag: float = 0.0,
        wind_amplitude: float = 0.0,
        wind_profile: str = "doublegyre",
        keep_volume: bool = True,
    ) -> BaroclinicMeshQG:
        """Convenience factory.

        Args:
            mesh: The mesh of the basin, in metres, with ``"coast"`` as its only
                tag, such as :func:`sesmax_ocean.meshes.basin_mesh` makes.
            coriolis_parameter: The reference Coriolis parameter f₀ (1/s).
            coriolis_gradient: β, the meridional gradient of f (1/(m s)).
            H: The layer thicknesses Hₖ (m), top to bottom.
            g_prime: The reduced gravities g′ₖ (m/s²) at each interface, the surface
                first.
            lateral_viscosity: The harmonic viscosity ν (m²/s).
            bottom_drag: The linear bottom drag κ (1/s).
            wind_amplitude: The amplitude τ₀ of the wind forcing.
            wind_profile: The profile F of the curl of the wind stress, as in
                :meth:`BarotropicMeshQG.create`.
            keep_volume: Whether the inversion keeps the volume of each layer.
                ``False`` has ψ = 0 on the coast.

        Returns:
            A ``BaroclinicMeshQG`` model instance.

        Raises:
            ImportError: If meshax is not installed (the ``mesh`` extra).
            ConfigurationError: If ``H`` and ``g_prime`` differ in length.
            GeometryError: If the mesh has another boundary than the coast.

        Examples:
            >>> import numpy as np
            >>> from sesmax_ocean.meshes import basin_mesh
            >>> from sesmax_ocean.qg import BaroclinicMeshQG
            >>> square = 1.0e6 * np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
            >>> model = BaroclinicMeshQG.create(basin_mesh(square, coast=2.5e5))
            >>> model.consts.num_layers
            3
        """
        if len(H) != len(g_prime):
            raise ConfigurationError(
                f"H and g_prime need one number per layer, got {len(H)} and "
                f"{len(g_prime)}"
            )
        strat = StratificationProfile.from_layers(H=list(H), g_prime=list(g_prime))
        model = BaroclinicMeshQG(
            **BaroclinicMeshQG._of(mesh, wind_profile),
            params=BaroclinicQGParams(
                lateral_viscosity=as_parameter(lateral_viscosity),
                bottom_drag=as_parameter(bottom_drag),
                wind_amplitude=as_parameter(wind_amplitude),
            ),
            consts=BaroclinicQGPhysConsts(
                coriolis_parameter=coriolis_parameter,
                coriolis_gradient=coriolis_gradient,
                num_layers=strat.nl,
            ),
            modal=ModalTransform.from_stratification(strat, coriolis_parameter),
            strat=strat,
        )
        if not keep_volume:
            return model
        lambdas = model.helmholtz_lambdas
        walls = WallSolution(solve_walls(model, lambdas), lambdas)
        return dataclasses.replace(model, walls=walls)
