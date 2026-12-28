# Param: covariances

Covariances of a field in space and time, in the package `sesmax-param` (import `sesmax_param`), for [`optimal_interpolation`](experiment_mapping.md). Each is a composition of [kernellib](https://jejjohnson.github.io/kernellib/)'s kernels, on points $(t, y, x)$. The covariance of wave packets is on [another page](param_basis.md), beside the packets.

## Settings that change by region

One set of scales does not describe the ocean: the eddies of a jet are tall, live for days and may move east, and those of a gyre are low, live for weeks and move west. `blended_covariance` takes a covariance $k_c$ for each class of region and weights $w_c$ that add up to one,

$$
k(s, s') = \sum_c \sqrt{w_c(s)}\; k_c(s, s')\, \sqrt{w_c(s')} .
$$

It is a covariance for any weights. Inside a class it is that class, and its variance is the weighted mean of theirs, so nothing jumps at a border. The price is a loss of correlation there: with weights $\cos^2$ and $\sin^2$ over a width $W$, two points $d$ apart keep the factor $\cos(\pi d / 2W)$, which is 0.95 for 100 km in a border of 500 km.

`drifting_covariance` gives any kernel a drift, wave packets too, whose centres then move.

A jet whose eddies move 6 km per day to the east, beside a gyre whose eddies move 5 km per day to the west, in km and days:

```python
import jax.numpy as jnp
import kernellib as kl
from sesmax_experiment.mapping import optimal_interpolation
from sesmax_param import blended_covariance, drifting_covariance


def eddies(std, lifetime, east):
    still = kl.RBF(lengthscale=jnp.array([lifetime, 60.0, 60.0]), variance=std**2)
    return drifting_covariance(still, (0.0, east), reference=10.0)


def weights(point):  # the jet is west of x = 500, and the border 400 km wide
    share = jnp.clip((point[2] - 500.0) / 400.0 + 0.5, 0.0, 1.0)
    return jnp.stack([jnp.cos(0.5 * jnp.pi * share) ** 2, jnp.sin(0.5 * jnp.pi * share) ** 2])


kernel = blended_covariance(
    {"jet": eddies(0.2, 10.0, 6.0), "gyre": eddies(0.04, 30.0, -5.0)}, weights
)
maps = optimal_interpolation(tracks, kernel, places, days, reach=10.0)
```

On a made-up sea of this kind, seen at 500 points with an error of 2 cm, the RMS error of the map was:

| Covariance | Jet | Gyre |
|---|---|---|
| the blend | 2.7 cm | 1.4 cm |
| the jet everywhere | 2.7 cm | 2.1 cm |
| the gyre everywhere | 9.0 cm | 4.0 cm |

Weights on a map are read between its cells. `points` leaves out the classes that a patch does not touch, which would only cost time:

```python
from jax.scipy.ndimage import map_coordinates
from jax.tree_util import Partial


def read(maps, corner, cell, point):  # maps: (C, y, x), which add up to one in each cell
    index = (point[1:] - corner) / cell
    return jnp.stack([map_coordinates(each, list(index), order=1, mode="nearest") for each in maps])


weights = Partial(read, class_maps, corner, cell)
kernel = blended_covariance(classes, weights, points=jnp.column_stack([tracks.times, tracks.coords]))
```

A class that was left out and has a weight at a point of the map is an error, so give the points of the maps too if they reach further than the tracks. The blend is not stationary, so `optimal_interpolation` leaves the origin where it is: use double precision, or an origin near the patch.

## Waves along the equator

Within about 10° of the equator the signals are hundreds of kilometres wide and move fast, and the covariance of eddies says nothing about that. `equatorial_wave_covariance` is the covariance of the waves that the equator traps, a term beside the scales of an optimal interpolation or the packets of MIOST. With $\xi = (y - y_\text{eq}) / L_\text{eq}$ and $L_\text{eq} = \sqrt{c / \beta}$, 338 km for a wave speed $c$ of 2.6 m/s:

| Wave | Sea level across the equator | Speed | At 2.6 m/s |
|---|---|---|---|
| Kelvin | $e^{-\xi^2/2}$ | $c$, east | 225 km per day |
| Rossby 1 | $(1 + 2\xi^2)\, e^{-\xi^2/2}$ | $-c/3$, west | 75 km per day |
| Rossby $m$ | $\propto (H_{m+1} + 2(m+1) H_{m-1})\, e^{-\xi^2/2}$ | $-c/(2m+1)$, west | 45 km per day for $m = 2$ |

A band of the equatorial Pacific, 15 000 km long, with $y$ counted from 5°N:

```python
import jax.numpy as jnp
import kernellib as kl
from sesmax_experiment.mapping import optimal_interpolation
from sesmax_param import equatorial_wave_covariance

eddies = kl.RBF(lengthscale=jnp.array([15.0, 80.0, 80.0]), variance=0.02**2)
waves = equatorial_wave_covariance(
    wave_speed=2.6 * 86.4,  # km/day
    equator=-5 * 111.2,  # the y of the equator, in km
    std=(0.03, 0.04),  # Kelvin, Rossby 1
    length=(1000.0, 500.0),
    lifetime=(20.0, 60.0),
)
maps = optimal_interpolation(tracks, eddies + waves, places, days, reach=21.0)
only_waves = optimal_interpolation(
    tracks, eddies + waves, places, days, reach=21.0, target_kernel=waves
)
kelvin, rossby = waves.kernels  # each may be a target_kernel too
```

The sizes and lifetimes are placeholders. The speed is a prior and not a constant: in a box of the Pacific a covariance with one drift moved 30 km per day to the west, slower than the first Rossby wave, as a mixture of waves may. Fit it with `fit_covariance`, on a log scale with a width of a factor of two.

On a made-up band of 8000 km with both waves and eddies, seen along the tracks of one satellite, the RMS error of the maps was 1.7 cm with the waves, whose settings were off by a tenth to a half, and 1.9 cm with the best broad scale and drift that a fit found in their place. It has not been tried on real tracks. A Kelvin wave crosses 4700 km in 21 days, so take a band as long as the basin, a `reach` of weeks and double precision.

## Rossby waves away from the equator

An eddy that keeps its place while it fades is the usual covariance. Linear theory says that it moves west instead, and that its long waves move faster than its short ones. `rossby_wave_covariance` takes any covariance in space, splits it into the waves of a periodic box, and moves each at its own speed:

$$
\omega(\kappa) = u \cdot \kappa - \frac{\beta\, \kappa_\text{lon}}{\lVert \kappa \rVert^2 + L_d^{-2}} .
$$

At 15° of latitude, where the deformation radius $L_d$ is about 60 km, in km and days:

```python
import jax.numpy as jnp
import kernellib as kl
from sesmax_experiment.mapping import optimal_interpolation
from sesmax_param import rossby_wave_covariance

waves = rossby_wave_covariance(
    kl.RBF(lengthscale=80.0, variance=0.1**2),  # in space
    kl.RBF(lengthscale=60.0),  # in time: how long a wave lasts
    deformation_radius=60.0,
    coriolis_gradient=1.9e-3,  # beta, 1/(km day)
    box=1500.0,  # larger than the region, since the waves repeat after it
    shortest=125.0,
)
maps = optimal_interpolation(tracks, waves, places, days, reach=30.0)
```

On a made-up ocean of such waves, 10 cm tall and seen at 300 points with an error of 1 cm, the expected error of the map was 0.9 cm with this covariance, 1.0 cm with the best single drift to the west and 1.3 cm with a covariance that stands still. This checks the maths only, since the ocean came from the same equations. At 15° a wave of 400 km moves by 3.6 km per day. In the Gulf Stream $L_d$ is 24.5 km, the same wave moves by 0.8 km per day, and the term does not matter.

On real tracks it hardly changed the maps ([below](#on-real-tracks)). The data do fit moving waves better in the two gyres, where the log evidence rose by 60 and 159. But three or four altimeters seem to pass often enough that the map gains little from knowing where an eddy goes. Fewer satellites, forecasts and regions closer to the equator, where the motion matters more, were not tried.

## Internal tides beside the eddies

A pass sees eddies and internal tides at once. If the covariance knows eddies only, the tide goes into their map. `inertia_gravity_covariance` is the covariance of waves of one period. Shallow water ties the period to a wavelength, so the wavenumbers lie near a ring, at 162 km for the lunar tide with the numbers below:

```python
from sesmax_param import inertia_gravity_covariance

eddies = kl.RBF(lengthscale=jnp.array([15.0, 80.0, 80.0]), variance=0.06**2)
tide = inertia_gravity_covariance(
    wave_speed=2.7 * 86.4,  # c, km/day
    coriolis_parameter=9.4e-5 * 86400.0,  # f0, 1/day
    period=12.42 / 24.0,
    std=0.03,
    spread=0.03,  # the width of the ring over its radius
    lifetime=15.0,
    box=3000.0,  # the waves repeat after it, and go 173 km per day
)
only_eddies = optimal_interpolation(
    tracks, eddies + tide, places, days, reach=21.0, target_kernel=eddies
)
```

The times must keep their hours, since the tide turns almost twice a day. A wide ring holds many frequencies, which lose their common phase within days whatever `lifetime` is, so fit the two together. A box that is too small lets the tide come back from its other side, and the cost grows with its square. On made-up eddies of 6 cm and a tide of 3 cm in a box of 8000 km, seen at 300 points, the expected error of the eddy map was 1.7 cm with this term, 2.0 cm with the tide as noise without a pattern and 2.5 cm with the tide ignored. This too checks the maths and not the ocean: real tides bend around eddies and lose their phase.

On real tracks it changed nothing (next section). The tracks of DUACS come with a predicted internal tide taken out, of 0.65 cm near Hawaii. With that put back in, the map got worse by 0.022 cm, and this term won 0.011 cm of it back. Wide swaths, such as those of SWOT, were not tried.

## On real tracks

Both covariances were tried on nadir altimeters in December 2026, for [#549](https://github.com/jejjohnson/sesmax/issues/549) and [#569](https://github.com/jejjohnson/sesmax/issues/569). Each model was fitted by its evidence on the satellites that make the maps. The error is that on a satellite which no fit and no map used, CryoSat-2 in 2020 and SARAL in 2016, over four windows of 45 days in the gyres and two in the Gulf Stream:

| Region | Eddies that stand still | Rossby waves | With an internal tide |
| --- | --- | --- | --- |
| North Pacific gyre, 20 to 30° N, 2020 | 3.490 cm | 3.493 cm | 3.491 cm |
| South Atlantic gyre, 20 to 30° S, 2020 | 2.996 cm | 2.982 cm | 2.996 cm |
| Gulf Stream, 33 to 43° N, 2016 | 6.940 cm | 6.943 cm | 6.943 cm |

A change of 0.1 cm would have counted as a gain, so neither helps a map from such tracks. The fits of the tide stopped at 100 steps, with an evidence at most 3 above that without the tide.

::: sesmax_param.covariance
