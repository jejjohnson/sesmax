"""The barotropic quasi-geostrophic model on a triangle mesh.

The equation, the parameters and the constants are those of
:mod:`sesmax_ocean._src.qg.barotropic`; the state is one value per vertex, and the
operators are meshax's finite volumes on the median dual.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PyTree

from sesmax_core import Diagnostics, State, Term, TermFn, as_parameter
from sesmax_core.forcing import ConstantForcing, ForcingTerm, add_to
from sesmax_ocean._src.errors import GeometryError
from sesmax_ocean._src.meshes import COAST, missing_meshax
from sesmax_ocean._src.qg.barotropic import (
    BarotropicQGParams,
    BarotropicQGPhysConsts,
    _is_none,
    wind_curl,
)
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


class BarotropicMeshQG(SumOfTerms):
    """Barotropic quasi-geostrophic model on a triangle mesh.

    ∂ₜq = −∇·(u (q + βy)) + τ₀ F − κ ∇²ψ + ν ∇²q, with ∇²ψ = q and u = k × ∇ψ. It is
    the equation of `BarotropicQG`, since ∇·(u x) = J(ψ, x) for that flow, on a basin
    of any shape whose coast has ψ = 0 and q = 0 (free slip).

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
    geometry: MeshGeometry
    stiffness: Any
    interior: Float[Array, " vertex"]
    y_offset: Float[Array, " vertex"]
    wind_forcing: Float[Array, " vertex"]
    #: The streamfunction that :meth:`vector_field` shares between the terms.
    _psi: Float[Array, " vertex"] | None = eqx.field(default=None, repr=False)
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

    def _invert_pv(self, q: Float[Array, " vertex"]) -> Float[Array, " vertex"]:
        """The streamfunction of a PV anomaly: G ψ = −W q, with ψ = 0 on the coast."""
        from meshax import solvers

        # −W q
        source = -jnp.asarray(self.geometry.vertex_area, q.dtype) * q
        return solvers.solve_poisson(self.stiffness, source, solver=solvers.HostLU())

    def _streamfunction(self, q: Float[Array, " vertex"]) -> Float[Array, " vertex"]:
        """ψ of q: the one :meth:`vector_field` shares, or a new inversion."""
        return self._invert_pv(q) if self._psi is None else self._psi

    @property
    def terms(self) -> Term:
        """The right-hand side as a sum: dynamics + wind + drag + viscosity."""
        return TermFn(self.dynamics) + self.wind + self.drag + self.viscosity

    def dynamics(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> BarotropicMeshQGState:
        """The advection of the total PV, −∇·(u (q + βy))."""
        import meshax as mx

        potential_vorticity = state.potential_vorticity
        # ψ = (∇²)⁻¹ q
        streamfunction = self._streamfunction(potential_vorticity)
        # the area flux of u = k × ∇ψ through each face of the dual
        flux = mx.dual_flux_from_streamfunction(streamfunction, self.geometry)
        # q + βy, the total PV
        total_vorticity = potential_vorticity + self.beta_y
        # ∂ₜq = −∇·(u (q + βy))
        advection = mx.advect(
            total_vorticity, flux, self.geometry, at="vertex", scheme=mx.Centred()
        )
        return BarotropicMeshQGState(potential_vorticity=advection)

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

    @property
    def viscosity(self) -> LateralViscosity:
        """The lateral viscosity, ν ∇²q."""
        return LateralViscosity(
            self.params.lateral_viscosity,
            self._laplacian,
            fields=(("potential_vorticity", "vertex"),),
        )

    def _relative_vorticity(
        self, q: Float[Array, " vertex"]
    ) -> Float[Array, " vertex"]:
        """ζ = ∇²ψ of the streamfunction that q inverts to, zero on the coast."""
        return self._curl_of_flow(self._streamfunction(q))

    def _curl_of_flow(self, psi: Float[Array, " vertex"]) -> Float[Array, " vertex"]:
        """∇²ψ offshore, and zero on the coast, where the flow slips freely."""
        return jnp.asarray(self.interior, psi.dtype) * self._laplacian(psi, "vertex")

    def _laplacian(self, field: Any, at: str) -> Any:
        """meshax's Laplacian at the vertices, the one the inversion undoes."""
        import meshax as mx

        return mx.laplacian(field, self.geometry, at=at)

    def vector_field(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> BarotropicMeshQGState:
        """The PV anomaly tendency: the sum :attr:`terms`, zero on the coast.

        ψ is inverted once here and shared by the dynamics and the drag.
        """
        # ψ = (∇²)⁻¹ q, once
        streamfunction = self._invert_pv(state.potential_vorticity)
        shared = eqx.tree_at(
            lambda model: model._psi, self, streamfunction, is_leaf=_is_none
        )
        return self.apply_boundary_conditions(shared.terms(t, state, args))

    def apply_boundary_conditions(self, state: PyTree) -> BarotropicMeshQGState:
        """q = 0 at the vertices on the coast (free slip)."""
        q = state.potential_vorticity
        return BarotropicMeshQGState(
            potential_vorticity=jnp.asarray(self.interior, q.dtype) * q
        )

    def diagnose(self, state: PyTree) -> BarotropicMeshQGDiagnostics:
        """The streamfunction, the velocity, the energy and the enstrophy."""
        import meshax as mx

        potential_vorticity = state.potential_vorticity
        # ψ = (∇²)⁻¹ q
        streamfunction = self._invert_pv(potential_vorticity)
        # (u, v) = (−∂ᵧψ, ∂ₓψ), one per cell
        slope = mx.cell_gradient(streamfunction, self.geometry)
        zonal_velocity, meridional_velocity = -slope[:, 1], slope[:, 0]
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
            mesh: The mesh of the basin, in metres, with ``"coast"`` as its one
                boundary, such as :func:`sesmax_ocean.meshes.basin_mesh` makes.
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
            GeometryError: If the mesh has an island or another boundary than the
                coast.

        Examples:
            >>> import numpy as np
            >>> from sesmax_ocean.meshes import basin_mesh
            >>> from sesmax_ocean.qg import BarotropicMeshQG
            >>> square = 1.0e6 * np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
            >>> model = BarotropicMeshQG.create(basin_mesh(square, coast=2.5e5))
            >>> 2.0e5 < model.coast_spacing < 3.0e5
            True
        """
        try:
            import meshax as mx
            from meshax import solvers
        except ImportError as error:
            raise ImportError(missing_meshax("BarotropicMeshQG")) from error

        n_loops = len(mx.boundary_loops(mesh))
        if n_loops != 1 or set(mesh.tag_names) != {COAST}:
            raise GeometryError(
                "BarotropicMeshQG needs a mesh with one coast around it, tagged "
                f"{COAST!r}, and no island; got {n_loops} boundaries tagged "
                f"{mesh.tag_names}"
            )
        geometry = mx.plane_geometry(mesh)
        y = np.asarray(mesh.vertices)[:, 1]
        length = float(np.ptp(y))
        northward = jnp.asarray(y - y.min())
        return BarotropicMeshQG(
            params=BarotropicQGParams(
                lateral_viscosity=as_parameter(lateral_viscosity),
                bottom_drag=as_parameter(bottom_drag),
                wind_amplitude=as_parameter(wind_amplitude),
            ),
            consts=BarotropicQGPhysConsts(
                coriolis_parameter=coriolis_parameter,
                coriolis_gradient=coriolis_gradient,
            ),
            geometry=geometry,
            stiffness=solvers.stiffness_operator(
                geometry, boundary={COAST: mx.Dirichlet(0.0)}
            ),
            interior=jnp.asarray(mesh.interior, northward.dtype),
            # y − y₀, which consts.coriolis_gradient multiplies
            y_offset=northward - length / 2.0,
            wind_forcing=wind_curl(wind_profile, northward, length),
        )
