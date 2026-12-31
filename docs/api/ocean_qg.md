# Ocean: QG models

The quasi-geostrophic models, moved from somax. Their tendencies, end states and diagnostics are held to stored reference arrays at a relative 1e-12 in float64 (`packages/sesmax-ocean/tests/qg/test_reference.py`). `BarotropicQG`, `BaroclinicQG` and `ReparameterizedQG` stop at a coast: with a mask, ψ is held on every corner that touches a dry cell, as on the walls, and no flow crosses it. In the first and the last ψ is zero on all the coasts, islands included, so no net flow passes between an island and the mainland. The inversion of `BaroclinicQG` is factorised for that coast, f₀ and stratification in `create` (4 s and 48 MB for the North Atlantic on 256² cells in float32), so a model whose f₀ is changed afterwards raises; the gradient in f₀ is right. The same holds for `ReparameterizedQG`; that of `BarotropicQG` reads neither.

They differ from somax's beside land: no operation of gridax reads a dry cell, so the Laplacian takes no flux through a coast, and the rotated gradient averages the wet cells around a corner. somax's finitevolX read what land held there.

## The Jacobian

`BarotropicQG` advects the PV, and `BaroclinicQG` with `scheme=None` as well, with Arakawa's (1966) Jacobian, the average of three forms, which conserves energy and enstrophy in the discrete sum (`gridax.arakawa_jacobian`). A run's manifest records it as `"jacobian": "arakawa_three_term"` (`Component.describe_numerics`). Dubinkina and Frank (2007) show that the energy-conserving, enstrophy-conserving and combined schemes give different long-run statistics of unforced, inviscid flow; gridax offers only the combined one. `packages/sesmax-ocean/tests/qg/test_jacobian_statistics.py` stores one such statistic, the fluctuation of the PV at a monitor point of a small unforced, inviscid run with β = 0, and bounds it by four of its own standard errors (from batch means). The same run checks that the energy $-\frac{1}{2}\sum \psi q$ and the enstrophy $\sum q^2$ hold to the stepper's error. The run has β = 0 because with β and free-slip walls the enstrophy of the relative PV is not an invariant (the β term exchanges it with the planetary part), and the walls make the total PV's enstrophy non-conservative too; the energy $-\frac{1}{2}\sum \psi q$ is conserved either way. `BarotropicQG`'s `diagnose().kinetic_energy` sums over the faces, where the velocities are, and equals that energy times the cell area.

`BaroclinicQG` advects q + βy in flux form with the face values of a `scheme`, by default `gridax.schemes.WENO(9, variant="z")`. In a run spec it is `scheme` in the `discretization`: `wenoz9` unless given, or `arakawa` for the Jacobian. The manifest records `"jacobian": "flux_form"` and the scheme. Behind a wall the scheme reads the odd reflection of ψ and q, so it keeps its order up to the walls. A flux with an upwinded scheme conserves neither energy nor enstrophy: it damps the PV at the grid scale, which Arakawa's Jacobian leaves to the viscosity. On cells of 31 km, with a viscosity of 15 m²/s, the three-layer double gyre fills with noise under the Jacobian and stays smooth under WENO, with about half the kinetic energy. On the same states WENO-Z of order 9 removes about 40 % less energy than order 5, and a step takes about a third longer; order 7 removes as much as order 5. Behind a coast inside the grid the scheme reads the total PV reflected the same way, along the normal of each face, so a straight coast gives the fluxes of a wall, and what lies behind the land has no effect. The exception is two lands with a strait between them that are together narrower than about twice the stencil.

## The volume of the layers

`BaroclinicQG` and `BaroclinicMeshQG` keep the volume of every layer. An interface lies $f_0 (\psi_{k+1} - \psi_k) / g'_{k+1}$ above its depth at rest, so the volumes hold only if the integral of each $\psi_{k+1} - \psi_k$ does. The inversion therefore lets ψ take one value per layer on all the walls, coasts and islands of a connected piece of water, which changes in time, as MQGeometry does ([Thiry et al., 2024](https://doi.org/10.5194/gmd-17-1749-2024)); no water crosses them. With ψ = 0 there instead, a wind whose curl has one sign fills or drains the top layer: in a single cyclonic gyre of 4000 km on cells of 31 km the upper interface rises by 43 m on average in two years, and the kinetic energy is about a ninth of what it is with the volumes kept. The two halves of a symmetric double gyre cancel, and it changes little.

`create(keep_volume=False)`, or `keep_volume: false` in the `model.params` of a run spec, has ψ = 0 on the walls. It is to repeat an older run. A model with [open edges](#open-edges) never keeps the volumes, because water crosses its edges.

ψ has the same value on an island as on the mainland, so no water flows on balance between the two. A circulation condition for each island is not there yet.

## Friction along the coast, and a sea floor

Both are options of `BaroclinicQG`, off unless given.

`create(slip=0.6)` lets 60 % of the current beside a wall or a coast slip along it, between free slip (1, the default) and no slip (0). With $\psi_0$ on the coast and $\psi_1$ one node offshore, a distance $d$ away, the vorticity on the coast is

$$
\zeta = 2 (1 - s) \frac{\psi_1 - \psi_0}{d^2} ,
$$

with $s$ the slip coefficient; at no slip this is Thom's formula. The flow carries that vorticity offshore and the viscosity diffuses it, which is where the energy is lost: Arakawa's Jacobian without viscosity makes another flow of it, and takes no energy. A coast that rubs lets a western boundary current leave it further south. `params.slip` is a leaf, so a fit may estimate it. The velocities and the vorticity of `diagnose` do not show the vorticity on the coast.

`create(seabed=b)` puts a sea floor of height $b$ (m) above the base of the bottom layer, at the nodes of ψ. The flow of that layer then carries $f_0 b / H_K$ with its PV,

$$
\partial_t q_K = -J\!\left(\psi_K,\ q_K + \beta y + \frac{f_0 b}{H_K}\right) + \dots
$$

QG takes $b$ to be small against $H_K$. A real floor is not, so smooth it: in a run spec `model.params.seabed_smoothing`, a width in metres, cuts the bathymetry of a basin at the top of the bottom layer and smooths it over the water. Without that key a basin with a bathymetry is refused, as before. A model with [open edges](#open-edges) takes a sea floor and no `slip`. The models on a mesh, on the sphere and of one barotropic layer have neither.

## Backscatter

A grid that only just resolves the eddies damps them. The upwinded scheme and the viscosity take energy at the grid scale, and the real ocean returns most of that energy to larger scales. `BackscatterQG.around(model)` is a `BaroclinicQG` that keeps the energy in a store $e$ (m²/s², per unit mass of the column) and gives it back through a negative viscosity, after [Jansen et al. (2015)](https://doi.org/10.1016/j.ocemod.2015.07.015):

$$
\partial_t q_k = \dots + \nabla^2 G \left( \nu\, G \nabla^2 \psi_k \right),
\qquad
\nu = -c\, \Delta \frac{2e}{\sqrt{2e + \varepsilon^2}} ,
$$

$$
\partial_t e = S(\dot e_{\text{loss}}) + \nu \sum_k \frac{H_k}{H} \left( G \nabla^2 \psi_k \right)^2 - r e - \nabla \cdot \left( \bar{\mathbf{u}} e - K \nabla e \right) .
$$

$G$ averages over about a cell, so nothing returns to the grid scale itself, and $S$ averages the loss over a `reach` of 100 km with the same sum. Without it the store goes below zero in places, because the loss at one node also holds the error of the scheme in moving energy from node to node, and the flow gets back more than it lost.

```python
model = BackscatterQG.around(BaroclinicQG.create(nx=160, ny=160, slip=0.6))
state = model.state_of(q)  # the PV of a run without it, and an empty store
model.eddy_budget(state)  # "loss", "return", "decay" and "transport", at the nodes
```

The loss comes from the fluxes that act on the PV, so the energy of the flow and that of the store together change by the wind, the drag and the decay $r e$ alone. The tests hold that to 1e-13 of the loss, with coasts, a `slip` and either advection. The step costs about a fifth more. `efficiency`, `decay` and `spreading` are leaves that a fit can estimate.

Kinetic energy of a three-layer double gyre in a box of 2560 km (cm²/s², top to bottom, mean of months 7 to 24 from one state; deformation radii 41 and 26 km):

| Run | Layer 1 | Layer 2 | Layer 3 |
|---|---|---|---|
| 8 km | 633 | 204 | 159 |
| 16 km | 548 | 168 | 127 |
| 16 km, `BackscatterQG`, store lost in 58 days (`decay=2e-7`) | 679 | 257 | 206 |
| 16 km, store lost in 12 days (`1e-6`) | 645 | 233 | 186 |
| 16 km, store lost in 4 days (`3e-6`, the default) | 638 | 219 | 168 |

The `decay` is the one coefficient chosen on this gyre; the others were not tuned. With a slow decay the bottom layer gets too much energy, because one viscosity acts on all the layers.

It suits a spacing below the deformation radius. It cannot make eddies that the grid does not hold. It is for closed boxes: a model with [open edges](#open-edges) is refused, and so are the other QG models. For layered shallow water see `MultilayerShallowWater2D.with_eddies`, whose store is not yet given back.

## A Coriolis parameter and a stratification that vary

A layered model has one $f_0$ and one stratification, so one deformation radius for a whole ocean. In the North Atlantic the real one goes from 100 km near 15°N to 15 km near 45°N. `with_maps` gives the model $f$ on each row of nodes and the speed $c$ of the first internal wave on the grid:

```python
from geophysix.rotation import coriolis

model = BaroclinicQG.create(nx=nx, ny=ny, Lx=Lx, Ly=Ly, mask=mask, slip=0.6)
y = Ly / ny * jnp.arange(ny + 2)  # the rows of nodes
f = coriolis(9.0 + y / 111.2e3)  # (y,), in 1/s
model = model.with_maps(coriolis_parameter=f, wave_speed=c)  # c is (y, x), in m/s
```

With $f_0 \psi$ the pressure over the density, $\mathbf{u} = (f_0 / f)\, \mathbf{k} \times \nabla \psi$, $\zeta = \nabla^2 \psi$ and $S = f^2 A$, the stretching matrix of each place,

$$
\partial_t q_k = -\frac{f_0}{f} \left[ J(\psi_k, \zeta_k) - \sum_j S_{kj} J(\psi_k, \psi_j) \right] - J(\psi_k, f) + \frac{f}{f_0} \frac{\tau_0 F}{H_1} \delta_{k1} + \dots ,
\qquad
q_k = \zeta_k - \sum_j S_{kj} \psi_j .
$$

This is multiple-scale QG ([Deremble et al., 2023](https://par.nsf.gov/servlets/purl/10512638)): the maps change over a thousand kilometres and an eddy over a hundred, so $S$ stands outside the Jacobian and only the slope of $f$ remains, as β. Energy is kept only as far as the other slopes are small. In that paper the eddies ride on a mean flow that is given; for that, open the mapped model around it with `OpenBaroclinicQG.around(model, psi_mean)`.

One map serves all the layers: every internal mode keeps its ratio to the first, and the wave of the surface keeps $\sqrt{gH}$. In GLORYS between 8 and 49°N the speed of the first mode is 1.8 to 2.2 times that of the second in half of the ocean, and 1.7 to 2.4 times in nine tenths. So the modes stay apart, and the inversion is one multigrid solve for each. [Below](#the-sea-level-in-blocks) is a recipe for $c$.

The North Atlantic from 9 to 49°N at 17 km, from GLORYS of 1 January 2019, days 120 to 270 (the eddy energy is that of the surface current, south from 75 to 30°W, and of the Gulf Stream over 75 to 45°W and 33 to 45°N):

| | eddy energy 12 to 30°N, cm²/s² | eddy energy of the Gulf Stream, cm²/s² | path of the Gulf Stream, mean and rms error |
| --- | --- | --- | --- |
| Satellite altimetry (DUACS) | 111 | 882 | |
| One $f$, $c$ = 3.9 m/s | 7 | 171 | 0.3°, 1.0° |
| One $f$, $c$ = 2.7 m/s | 18 | 285 | −0.1°, 1.8° |
| $f$ of each latitude, $c$ = 3.9 m/s | 16 | 150 | 0.4°, 1.2° |
| $f$ and $c$ of each place | 38 | 248 | 0.4°, 1.6° |

The maps bring back a third of the eddies of the subtropics, where one $c$ of 3.9 m/s leaves 6 % and one of 2.7 m/s 16 %. The Gulf Stream itself is no better: a smaller $c$ alone gives it as many eddies, its path is not nearer to the real one, and it stays too weak in every run. A step took 2.7 times as long.

A model with maps takes no `seabed` and no backscatter, `spectral_energy_budget` refuses it, and a run spec has no key for the maps yet. The maps are constants, as are $f_0$, β and the stratification: their gradients are zero.

## A mixed layer under a reanalysis

The wind of a `BaroclinicQG` is a curl that is given, whatever the ocean does. `MixedLayerQG.around(model, wind, air, flux)` computes the stress from the wind at 10 m instead, with the current of the top layer and the temperature $T$ of a slab of water at the surface, after [Hogg et al. (2009)](https://doi.org/10.1175/2009JCLI2629.1):

$$
\boldsymbol{\tau} = \rho_a C \left[ 1 + s \left( T - T_a \right) \right] \left\| \mathbf{U} - r \mathbf{u} \right\| \left( \mathbf{U} - r \mathbf{u} \right),
\qquad
\partial_t q_1 = \dots + \frac{\hat{\mathbf{z}} \cdot \nabla \times \boldsymbol{\tau}}{\rho_0 H_1} ,
$$

$$
\partial_t T = - \left( \mathbf{u} + \frac{\boldsymbol{\tau} \times \hat{\mathbf{z}}}{\rho_0 f h} \right) \cdot \nabla T + \frac{Q + \lambda \left( T_a - T \right)}{\rho_0 c\, h} + K \nabla^2 T .
$$

`current_feedback` is $r$: with 1 the wind takes energy from the eddies, with 0 it does not see them. `temperature_feedback` is $s$ (1/K), zero by default.

```python
wind = InterpolatedForcing.from_data(seconds, uv10)  # at the nodes, (time, 2, y, x)
air = InterpolatedForcing.from_data(seconds, t2m)  # (time, y, x)
# the flux of the reanalysis, corrected for the temperature of its own surface
flux = InterpolatedForcing.from_data(seconds, q_net - 35.0 * (t2m - sst))
model = MixedLayerQG.around(basin, wind, air, flux, heat_exchange=35.0)
state = model.state_of(q, sst[0])  # the PV of a run without it, and a first T
ocean_observables(model)["sst"]
```

The air temperature, the flux and the first $T$ may be NaN on land. Fill them on the water, where the coast of the reanalysis is not the model's.

With that $Q$ the slab gets $Q_r - \lambda (T - T_r)$ for the flux $Q_r$ and the surface temperature $T_r$ of the reanalysis ([Barnier et al., 1995](https://doi.org/10.1016/0924-7963(94)00034-9)). This draws $T$ to $T_r$ over some two months for a depth of 50 m, so $T$ is not a prediction that owes nothing to the observations.

The North Atlantic in three layers at 17 km, from GLORYS of 1 January 2019, under the 6-hourly ERA5 of that year, days 120 to 270. The Gulf Stream is 75 to 45°W, 33 to 45°N:

| Run | Eddy energy of the Gulf Stream, cm²/s² | Work of the wind on the eddies, mW/m² | Error of $T$ there against ERA5, °C |
|---|---|---|---|
| Satellite altimetry (DUACS) | 882 | | |
| `BaroclinicQG`, stress of the month | 171 | | |
| `current_feedback=0` | 176 | 0.093 | 3.2 |
| `current_feedback=1` | 142 | 0.003 | 3.2 |
| `current_feedback=1`, `temperature_feedback=0.05` | 134 | 0.010 | 3.2 |
| The slab alone, with no currents | | | 3.6 |

A wind that feels the current takes a fifth of the eddies here, and 27 % in a repeat whose wind differed off Europe only, so one year does not fix the number. It moves the energy further from the altimetry: the eddies of this grid were too weak before. $T$ is 2 °C too cold in the Gulf Stream, which brings too little heat. Over the whole basin the currents do not lower the error of $T$ (1.6 °C with and without).

The slab has a constant depth and gives nothing to the layers below. $T$ changes the flow through $s$ alone: neither the density of the layers nor their thickness feels it, and the entrainment of Q-GCM is left out, because it needs one temperature for each whole layer. The water that wells up has the temperature of the slab, so there is no cold tongue over an upwelling. It works with maps of $f$ and $c$; a `BackscatterQG`, a box with open edges and the energy budget refuse it.

## Open edges

`OpenBaroclinicQG.around(model, streamfunction)` opens the box of a `BaroclinicQG` to a flow that crosses its edges, such as the ocean of one real day. It writes $\psi = \psi_r + \psi'$ and $q = q_r + q'$ around that reference flow and steps $q'$ with the full advection. $\psi'$ is zero on the edges and the coasts, so the inversion of the closed box serves unchanged, and the current enters and leaves where it did in the reference for the whole run. `balanced` adds a steady tendency that holds a mean flow in place, and `edge_rate` damps $q'$ in a rim along the edges.

`state_of(streamfunction)` gives the state of another flow, to start from it inside the same edges.

Three scripts of `packages/sesmax-ocean/scripts/` use it for a hindcast of the Gulf Stream, from 80° to 45°W and 30° to 47°N. `gulf_stream_data.py` gathers the DUACS maps of sea level and the GLORYS12 reanalysis from the Copernicus Marine Service, which needs a free account. `gulf_stream_hindcast.py` starts the three layers from one day and scores the sea level of the days that follow. `gulf_stream_fit.py` first fits the flow ten days earlier to the maps of those ten days (4D-Var, 1710 unknowns), and starts from where that run ends. The settings were chosen on starts of 2019. The table is the RMS error of the sea level (cm) over the first days of the twelve months of 2018, on 20 km cells:

| day | persistence | trend | fade to the mean | model, one day | model, fitted | one day and fade | fitted and fade |
|---|---|---|---|---|---|---|---|
| 1 | 2.2 | 1.0 | 2.3 | 2.1 | 2.0 | 2.2 | 2.0 |
| 5 | 10.1 | 8.4 | 9.8 | 9.7 | 9.4 | 9.6 | 9.1 |
| 10 | 16.4 | 15.8 | 15.0 | 15.8 | 15.7 | 14.9 | 14.4 |
| 20 | 23.0 | 22.9 | 19.2 | 21.6 | 22.8 | 18.7 | 18.9 |
| 30 | 25.9 | 26.2 | 20.3 | 25.0 | 26.0 | 20.1 | 20.1 |
| 60 | 28.3 | 28.8 | 20.5 | 28.8 | 30.2 | 20.4 | 20.5 |

Persistence is the first map unchanged, the trend carries on the change of the last two days with a decay of two days, and the fade relaxes the first map to the mean of many years in 30 days. From one day the model beats persistence by 2 to 6 % until day 45, and adds up to 3 % to the fade. The fit improves the first ten days a little, by about 3 % at day 5, and makes the forecast worse after day 15. The gain on the four tuning starts was larger, so do not judge the fit on those. Up to day 5 the trend beats every model. Part of that is the maps themselves: each is an analysis that has seen the satellite passes of the days after it, so a real forecast would do worse at first. Cells of 10 km gave the same ratios on eight starts of 2019.

## A box that wraps around

`PeriodicBaroclinicQG` is the layered model without walls: what leaves the box in the east comes back in the west, and the same north and south. Each layer $k$ has a steady current $U_k$ to the east, and the state is the departure from it, so it wraps around although the current's streamfunction $-U_k y$ does not. It is the usual box for eddies that feed on a sheared current, with statistics that are the same everywhere. With $\mathbf{q} = (\nabla^2 - f_0^2 \mathbf{A}) \boldsymbol{\psi}$,

$$
\partial_t q_k = -J(\psi_k, q_k) - U_k \partial_x q_k - \Gamma_k \partial_x \psi_k - \delta_{kK} \kappa \nabla^2 \psi_K - r q_k + \nu \nabla^2 q_k - \nu_4 \nabla^4 q_k,
\qquad \boldsymbol{\Gamma} = \beta \mathbf{1} + f_0^2 \mathbf{A} \mathbf{U} .
$$

```python
from sesmax_ocean.qg import PeriodicBaroclinicQG

# the Gulf Stream's shear in two layers: eddies grow on it
model = PeriodicBaroclinicQG.create(
    nx=128, ny=128, Lx=1.024e6, Ly=1.024e6,
    H=(500.0, 4000.0),
    g_prime=(9.81, 0.018),
    background_current=(0.25, 0.0),  # m/s
    bottom_drag=1.0e-7,
    hyperviscosity=1.0e10,
)
state = model.state_of(psi)  # ψ of each layer, (2, 128, 128), in m²/s
```

The state is a `BaroclinicQGState` on the nodes, without a ghost ring. Derivatives and the inversion are spectral, and the products are dealiased with the 2/3 rule, so with no friction and no current the energy and the enstrophy $\frac{1}{2} \sum_k H_k \int q_k^2 \, \mathrm{d}A$ change only by the error of the time step. The enstrophy of a single layer holds only for $\beta = 0$, because β exchanges it between the layers; so does `total_enstrophy` of `diagnose`, a sum without the depths. Everything that the model shows, in `diagnose` and in its [observables](ocean_observables.md), is the departure: add $U_k$ to a velocity, and $-f_0 U_1 y / g$ to a sea level, for the whole flow.

`nonlinear=False` leaves out $J(\psi_k, q_k)$. Each wavenumber then steps on its own, by the matrix that a covariance of linear quasi-geostrophic waves takes.

## The sea level, in blocks

`SeaLevelQG` is the forward model of a reduced-order 4D-Var of altimetry, as in Le Guillou et al. Its state is the sea level $\eta$ of a one-layer QG, what an altimeter sees. A step is a block of a few hours: the open model above carries $\psi = g \eta / f_0$ around the map of the start of the block, and then a flux is added,

$$
\eta(t + \Delta t) = \mathrm{QG}\big(\eta(t);\ \eta_b(t)\big) + \Delta t\, F(t).
$$

The edges follow the maps $\eta_b(t)$, such as daily maps in an `InterpolatedForcing`. $F$ is the control, usually [`wave_packet_forcing`](param_basis.md) on `model.domain`. The deformation radius is `wave_speed / coriolis_parameter`, the scheme third-order upwind, and `dynamics=False` leaves the flux alone, the run that says what the flow is worth.

```python
import equinox as eqx
from sesmax_core.forcing import InterpolatedForcing
from sesmax_ocean.qg import SeaLevelQG
from sesmax_param import wave_packet_forcing

DAY = 86400.0
maps = InterpolatedForcing.from_data(DAY * days, eta_b)  # (T, y, x), in m
model = SeaLevelQG.create(nx=100, ny=110, Lx=1.0e6, Ly=1.1e6, background=maps, substeps=18)
flux = wave_packet_forcing(
    model.domain,
    wavelengths=[80e3 * 1.43**j for j in range(8)],
    lifetime=lambda wavelength, centers: 5 * DAY * (wavelength / 3e5) ** 0.5,
    std=lambda wavelength, centers: 0.02 * min(1.0, (wavelength / 3e5) ** 2),
    duration=75 * DAY,
)
model = eqx.tree_at(lambda m: m.flux, model, flux, is_leaf=lambda leaf: leaf is None)
```

The model goes to a [`Problem`](experiment_problem.md) with a window of blocks, `TimeWindow(dt=21600.0, n_steps=300)`, `unknowns=priors(model)` and the tracks from `track_observations`. A gradient costs about five times a run, and holds one sea level per block. On this box, in float64 on four cores, a run took 0.02 s a block and a gradient 0.1 s.

`step_back` runs a block backward, and `nudged` pulls the sea level to observations through the PV, so that a pull on the thin line under a satellite spreads over about one deformation radius. [`back_and_forth`](experiment_mapping.md) needs the two. The backward block is a forward one of $-\psi$ with $-\beta$, not a negative $\Delta t$: an upwind scheme damps the small scales forward in time, and with a negative step it would amplify them until the run blows up.

Over ten degrees of latitude $f$ changes by a quarter, and the speed $c$ of the long waves falls from the warm to the cold side of the Gulf Stream. `create` takes both as maps: $f$ on the rows of nodes and $c$ on the grid. With $f_0$ the mean of $f$, $\psi = g \eta / f_0$ and $L_d = c / f$ of each place, the flow is that of $\mathbf{u} = (g / f)\, \mathbf{k} \times \nabla \eta$ above a deep layer at rest:

$$
\partial_t \left( \nabla^2 \psi - \frac{\psi}{L_d^2} \right) = -\frac{f_0}{f} J(\psi, \nabla^2 \psi) - J(\psi, f) .
$$

```python
from geophysix.rotation import coriolis

y = Ly / ny * jnp.arange(ny + 2)  # the rows of nodes
f = coriolis(33.0 + y / 111.2e3)  # (y,), in 1/s
model = SeaLevelQG.create(..., coriolis_parameter=f, wave_speed=c)  # c is (y, x), in m/s
```

The flow does not feel the slope of $1/L_d^2$ as a gradient of vorticity. If it did, as in the plain $J(\psi, q)$, the constant that a map of sea level is only known up to would change the drift of its eddies. $c$ comes from the density of a climatology, one column at a time:

```python
from sesmax_core.vertical import build_coupling_matrix, decompose_vertical_modes

# N² (1/s²) between the K levels of a column, dz (m) between them, H (m) of each
g_prime = jnp.concatenate([jnp.array([9.81]), N2 * dz])
radii, _, _ = decompose_vertical_modes(build_coupling_matrix(H, g_prime), f0=1e-4)
c = 1e-4 * radii[1]  # the first is the wave of the surface
```

Hindcasts of ten days between the maps of DUACS, in a box of 20° by 11.5° around the Gulf Stream (69 to 49°W, 10 km cells, twelve starts in 2019), as a share of the error of the first map kept as it is. $c$ is that of GLORYS in 2018, times 0.8:

| | 32 to 33°N | 41 to 43°N | whole box, cm |
| --- | --- | --- | --- |
| $c = 2.0$ m/s | 81 % | 97 % | 17.9 |
| $c = 2.9$ m/s | 70 % | 119 % | 19.1 |
| maps of $f$ and $c$ | 71 % | 93 % | 17.5 |
| maps, with the slope of $1/L_d^2$ felt | | | 19.8 |

One number fits the south or the north, and the maps fit both. In a box of 10° they gained 1 % over the best number. The factor 0.8 is tuned on these hindcasts, as the 2.0 is. The inversion is a multigrid solve, so a step takes four to six times as long.

In the Southern Ocean the eddies move east at 2 to 3 km per day, and one layer does not do that on its own. The slope of the sea level that makes a current $U$ also makes a gradient of vorticity, which holds the eddies back, so a wave of the wavenumber $\kappa$ moves at

$$
c_\text{lon} = \frac{U \kappa^2 - \beta}{\kappa^2 + L_d^{-2}} .
$$

`deep_current` is a steady current $\mathbf{U}_b$ (east, north) that is the same at all depths. It makes no such gradient, so it carries the eddies at its full speed, and `step_back` and `following_flux` see it too:

$$
\partial_t q' = -J(\psi, q_b + q' + \beta y) - \mathbf{U}_b \cdot \nabla (q_b + q') .
$$

```python
model = SeaLevelQG.create(..., background=maps, deep_current=(0.02, 0.0))  # m/s
```

The maps and the mean topography stay in $\psi$, so give it only what they do not hold. Eddies on the mean topography of two boxes of the Southern Ocean (CNES-CLS, 10 km cells, 20 days), as the shift between the anomaly and that of ten days later, in km per day to the east:

| Box | Mean current | One eddy, 69 km | Random eddies | with 2 cm/s: one eddy | random | Drift on the tracks of 2020 |
|---|---|---|---|---|---|---|
| Indian sector, 92°E 50°S, $L_d$ = 17 km | 9 cm/s | 0.6 | 1.0 | 2.3 | 2.7 | 3.0 |
| Pacific sector, 152°W 55°S, $L_d$ = 14 km | 13 cm/s | 0.8 | 1.3 | 2.5 | 3.0 | 1.8 |

So the current is a setting of a region, here about 2 cm/s in the first box and 0.5 cm/s in the second. Whether it makes better maps has not been tried. It is one velocity for the box, which can have no land then.

One-layer QG alone drifts away from the ocean, by about 7 cm in three days on the Gulf Stream. `following_flux` holds it a share $\alpha$ of the way to the maps,

$$
\eta(t + \Delta t) = \mathrm{QG}(\eta(t)) + \alpha \big(\eta_b(t + \Delta t) - \mathrm{QG}(\eta_b(t))\big).
$$

With $\alpha = 1/2$ and the maps of an optimal interpolation, the error along a satellite left out of the maps fell from 7.4 to 7.1 cm in the summer of 2016 and from 6.2 to 6.0 cm in the autumn for a 4D-Var, and from 8.0 to 7.7 cm and from 6.6 to 6.0 cm for a nudging run. It is a setting to tune.

```python
from sesmax_ocean.qg import following_flux
from sesmax_param import SumForcing

held = following_flux(model, n_blocks=300, dt=21600.0, share=0.5)
model = eqx.tree_at(lambda m: m.flux, model, SumForcing((flux, held)))
```

### Temperature that moves with the flow

The gaps between the tracks limit a map of altimetry, and images of the temperature are far denser. With a `temperature_background` $T_b(t)$ the state of `SeaLevelQG` is a `SeaLevelTemperatureState`, with the anomaly $T$ of the sea-surface temperature, which the flow of the sea level carries:

$$
\frac{\partial T}{\partial t} = -J(\psi, T) - \mathbf{U}_b \cdot \nabla T, \qquad T(t + \Delta t) \leftarrow T + \Delta t\, F_T(t) .
$$

$T$ is passive unless the model has a `steric_height` (see below): it does not act on the flow, and a model without it gives the same sea level. It still says something about the flow, because a misfit to an image has a gradient in the sea level that moved the water there. The nodes on and next to an edge hold $T_b$, which is what flows in. They hold it where water leaves too, so a map far from $T$ makes a step there. No heat crosses a coast, and what an image holds on land is not read. `temperature_flux` $F_T$ stands for what advection leaves out, and is a second control beside $F$, such as another `wave_packet_forcing`. The heating of the seasons is no advection: take a smooth field off the images first.

The model shows `"sst"` beside `"ssh"`, so a problem takes the tracks and the images as two sets of observations:

```python
zeros = ConstantForcing(jnp.zeros(shape))
model = SeaLevelQG.create(..., background=maps, temperature_background=zeros)
state = SeaLevelTemperatureState(sea_level=eta_0, temperature=T_0)
tracks = track_observations(passes, value="sla", std=0.03, observable="ssh", ...)
images = PointObservations(values=sst, std=0.5, coords=yx, times=t, valid=clear, observable="sst")
problem = Problem(model=model, state=state, window=window, observations=(tracks, images), unknowns=unknowns)
```

An image has errors that are alike over many pixels. Thin it or raise its `std`, or it outweighs the tracks.

### Temperature that acts on the flow: thermal QG

A warm layer is lighter, stands higher and pushes on the water beside it. With a `steric_height` $\sigma$ (m/K) the temperature does so, and the model is the thermal QG of [Warneford and Dellar (2013)](https://people.maths.ox.ac.uk/dellar/papers/ThermalQG.pdf). $T$ now stands for the whole moving layer of depth $H$, and $\sigma = \alpha H$ is the rise of the sea level when the layer warms by one kelvin:

$$
\psi = \frac{g}{f_0}\left(\eta - \tfrac{1}{2} \sigma T\right), \qquad \theta = \frac{g}{f_0}\, \tfrac{1}{2} \sigma T, \qquad \frac{\partial q'}{\partial t} = -J(\psi, q_b + q' + \beta y) + \frac{1}{L_d^2} J(\psi, \theta) .
$$

$\psi$ is the flow averaged over the layer, and $\psi + \theta = g \eta / f_0$ the flow at the surface, which an altimeter sees. The two carry $T$ alike, because $J(\theta, T) = 0$.

```python
model = SeaLevelQG.create(..., background=maps, temperature_background=T_b, steric_height=0.05)
```

- **What it adds.** Without friction and flux the energy $\frac{1}{2} \int (|\nabla\psi|^2 + \psi^2 / L_d^2)\, dA$ stays, but the source $J(\psi, \theta)$ makes and destroys vorticity where the flow crosses a front.
- **Fronts are unstable at every short scale.** Where the warm water is to the right of the current (in the northern hemisphere), as in the Gulf Stream, a short wave grows at the rate $\sqrt{\partial_y\psi\, \partial_y\theta} / L_d$, whatever its length. For two currents of 0.1 m/s and $L_d$ = 30 km that is an e-folding in 3.5 days. Keep the upwind scheme or a viscosity, and short windows.
- **What $T$ must stand for.** An image shows the skin of the ocean. A thin warm layer in summer, or salt that makes up for the heat, breaks the link to the layer, so $\sigma$ is a number to fit or tune, and a leaf of the model.
- **What it gave on real data.** With one altimeter and daily images of the Gulf Stream in 2016 (six windows of 15 days, 90 steps of conjugate gradients), the error along the satellite left out is 10.30 cm with the tracks alone, 9.07 cm with a passive temperature, 9.13 cm with $\sigma$ = 0.02 and 9.68 cm with 0.05. A fit with 0.05 also needs about twice the steps. So a passive temperature is the better choice for a map, and thermal QG is there to study fronts.
- **What it does not have.** A `deep_current` and maps of $f$ or $c$ are refused. A flux $F_T$ heats the layer under a fixed sea level, and the rise that comes with it belongs in $F$.

## The spectral energy budget

`spectral_energy_budget(model, state)` splits the energy of a layered QG state, `E = -(1/2) Σₖ (Hₖ/H) ∫ (ψₖ - ψₖ(wall)) qₖ dA`, over rings of wavenumber, and says how fast each term of the tendency changes each ring: the kinetic and potential energy carried across scales by the Jacobian, the Rossby waves, the wind, the bottom drag and the lateral viscosity. With a `scheme` there is one more term, what that scheme does beyond Arakawa's Jacobian. A sea floor, a coast with a `slip` and the return of a `BackscatterQG` add one each. The basin has walls, so the transform is the sine transform on which the PV inversion works (DST-I, `gridax.solvers.dstn`), not the periodic Fourier transform of pyqg or of diagnostix's spectra.

`residual` is the rate from the model's whole tendency minus the sum of the named terms. It is round-off, measured at 5e-16 of the largest term of a ring on a random two-layer state, and the tests bound it at 1e-14. `imbalance` is the net rate over the sum of the terms' magnitudes; how small it must be for a run to count as equilibrated has not been measured yet, so no threshold is set.

## On a mesh

`BarotropicMeshQG` is `BarotropicQG`'s equation, and `BaroclinicMeshQG` that of `BaroclinicQG`, on a mesh of triangles from [`basin_mesh`](ocean_meshes.md), with the operators of [meshax](https://jejjohnson.github.io/meshax/). The state is one value of the PV per vertex, in each layer. The coast can have any shape and is followed without steps, and the edges can be short near the coast and long offshore.

| | On a grid | On a mesh |
|---|---|---|
| Inversion, per vertical mode | a sine transform | a sparse LU, factorised once |
| Advection | Arakawa's Jacobian, which keeps the energy and the enstrophy, or for `BaroclinicQG` a WENO flux by default | the centred flux of q + βy through the median dual, which keeps the total PV and its square; the energy only as the mesh is refined |
| Coast | free slip on the four walls, or a `slip` in `BaroclinicQG` | free slip along the coastline and the islands |

A one-layer double gyre in a square basin of 1000 km, spun up from rest for 360 days with a step of 30 minutes, gives this kinetic energy against a grid of 128²:

| Run | Points | Energy | Time on a CPU |
|---|---|---|---|
| grid of 64² | 4 225 | −0.4 % | 15 s |
| mesh, edges of 15.6 km | 4 818 | −0.2 % | 133 s |
| mesh, 15.6 km within 200 km of the coast and 31 km offshore | 3 515 | −1.3 % | not timed alone |

So on a square a grid is the better tool: the mesh is for a coast that a grid does not follow. On a graded mesh the current has a small bump where the two spacings meet, because the pointwise error of the Laplacian does not shrink there.

The North Atlantic in three layers, spun up from rest for a year by the mean wind with a step of one hour (`north_atlantic_bc_qg_mesh`, and `north_atlantic_bc_qg` with its default scheme, WENO-Z 9):

| | Grid, 27 by 30 km | Mesh, 15 km near the coast and 30 km offshore |
|---|---|---|
| Unknowns per layer | about 42 000 wet cells of 65 536 | 72 993 vertices |
| Transport streamfunction | −32.8 to 31.0 Sv | −33.5 to 30.3 Sv |
| Sea level | −32 to 14 cm | −33 to 13 cm |
| Surface kinetic energy, area mean | 4.39 cm²/s² | 4.39 cm²/s² |
| Fastest surface current | 0.56 m/s | 0.84 m/s |

The gyres are the same, and the finer edges give a narrower, faster boundary current. The mesh took 49 minutes and the grid 29, side by side on one machine of four cores. With `scheme: arakawa` the grid has 4.58 cm²/s² and 0.59 m/s.

ψ has one value on every coast, the islands included, as on a grid, so no net flow passes between an island and the mainland. In the ocean ψ on an island is a constant that the circulation around it decides, which no condition here solves for. The models show no [observables](ocean_observables.md) and have no [prior](ocean_priors.md) of its own yet, since both read a grid.

::: sesmax_ocean.qg
