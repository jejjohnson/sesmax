# Maps from tracks

Maps of a field, such as the sea level, from the points that altimeters leave along their tracks. These methods need no gradient of a model; the 4D-Var of the same tracks is a [`Problem`](experiment_problem.md).

`optimal_interpolation` gives the mean of a Gaussian process with covariance $k$, from the $N$ points $S$ within `reach` of each map,

$$
\hat{x}(s_*) = k(s_*, S)\,\big(k(S, S) + \sigma_\varepsilon^2 I\big)^{-1} y .
$$

The covariance is a [kernellib](https://jejjohnson.github.io/kernellib/) kernel on points $(t, y, x)$, and it decides the method. A Gaussian of 1° and 7 days with $\sigma_\varepsilon$ = 5 cm is the reference of the 2020a data challenge, and [`wave_packet_covariance`](param_basis.md) is MIOST. The field has mean zero, so subtract a mean map from the values first if there is one.

```python
import jax.numpy as jnp
import kernellib as kl
import numpy as np
from jax import Array
from sesmax_experiment.mapping import blend_windows, optimal_interpolation
from sesmax_param import wave_packet_covariance

DAY = 86400.0
scales = jnp.array([7 * DAY, 1.0, 1.0])  # (t, y, x), in s and degrees

gaussian = kl.RBF(lengthscale=scales / jnp.sqrt(2))  # exp(−∑ (lag / scale)²)

# tracks: a PointObservations from track_observations, placed in degrees
# → (T, M)
maps = optimal_interpolation(tracks, gaussian, places, DAY * np.arange(76), reach=7 * DAY)

# MIOST: one covariance and one solve per window of 15 days, on tracks in metres
windows = [DAY * np.arange(first, first + 16) for first in range(0, 65, 8)]
solved = [
    optimal_interpolation(
        tracks_in_metres,
        wave_packet_covariance(
            domain, start=days[0], duration=15 * DAY, wavelengths=wavelengths, lifetime=lifetime, std=std
        ),
        domain.coords,
        days,
        reach=0.5 * DAY,
        group=len(days),
    )
    for days in windows
]
times, series = blend_windows(windows, solved)
```

The columns of the points are $(t, y, x)$, so a kernel that reads the time from the last one, such as kernellib's `Advected`, needs `.select((1, 2, 0))`. [`blended_covariance`](param_covariance.md) joins the settings of several regions into one covariance.

The solve is gaussx's, and the map is the mean that a `GPPrior` of pyrox-gp gives with the same kernel. pyrox-gp gives its variance too, and samples the parameters of a kernel, which `fit_covariance` below fits.

`fit_covariance` finds the scales of a covariance from the points of several windows. It adds the evidence of each window, $\log \mathcal{N}(y_w; 0, K_w(\theta) + s^2 \Sigma_\varepsilon)$, and a prior on the scales, since two weeks of tracks say little about a field that forgets over months. The windows count as independent, so leave more than the slowest time scale between them. `log_evidence` scores a covariance on windows that the fit did not see.

```python
def two_scales(scales):  # θ, on a log scale
    each = [
        kl.RBF(
            lengthscale=jnp.exp(scales["lengths"][i]),  # (t, y, x)
            variance=jnp.exp(2 * scales["size"][i]),
        )
        for i in range(2)
    ]
    return kl.Sum(*each)


start = {
    "lengths": jnp.log(jnp.array([[3 * DAY, 0.7, 0.7], [15 * DAY, 1.5, 1.5]])),
    "size": jnp.log(jnp.array([0.05, 0.1])),
}
fit = fit_covariance(
    two_scales,
    start,
    windows_of_tracks,  # one PointObservations per window, every fourth point
    # a factor of e either way
    log_prior=lambda scales: -0.5 * sum(jnp.sum((scales[k] - start[k]) ** 2) for k in start),
)
maps = optimal_interpolation(tracks, two_scales(fit.scales), places, days, reach=15 * DAY)
```

`fit.noise` is a factor on the errors that the observations were given, here not yet applied to `tracks`.

Where a part of the covariance costs much and the fit does not change it, `SeparableParts` computes it once per window: the pattern in place of the wave packets of each wavelength, while their sizes and lifetimes are fitted.

`optimal_interpolation` has three more uses of the same solve:

- `return_variance=True` returns the variance of each map beside it. The bar is right only if the covariance is.
- `target_kernel` maps one part of a sum of covariances: the eddies without the broad signal, or without a tide that a satellite samples as a wave of 62 days. The parts add up to the full map.
- Currents, from drifters or a radar, go beside the heights. They are slopes of the sea level, so they need no new scale.

```python
eddies, broad = two_scales(fit.scales).kernels
maps, variance = optimal_interpolation(
    tracks, eddies + broad, places, days, reach=15 * DAY, target_kernel=eddies, return_variance=True
)

# drifters: two PointObservations, with the observables "u" and "v" (m/s), on places in km
maps = optimal_interpolation(
    [tracks_in_km, u, v], kernel, places, days, reach=15 * DAY, slopes=geostrophic_slopes(9e-5, length=1000.0)
)
```

A twin experiment samples many simulated or reanalysis months along the same passes. The points, the kernel and the errors are then the same every month, so one factor of the covariance serves them all. `values` takes the months, one per row and one column per point, in `optimal_interpolation`, `log_evidence` and `fit_covariance`:

```python
maps = optimal_interpolation(tracks, kernel, places, days, reach=31.0, group=30, values=months)  # (month, day, place)
evidence = log_evidence(kernel, [tracks], values=[months])  # (month,)
fit = fit_covariance(two_scales, start, [tracks], values=[months], log_prior=log_prior)
```

For 20 months of 2000 points this took 0.3 s in place of 5 s for the maps, and 0.1 s in place of 2 s for the evidence, on four cores. It does not help with real satellites, whose passes move from month to month.

On the four satellites of the 2020a challenge, in float64 on four cores, a daily map from the 7900 points within 7 days of it took 2.5 s on a ¼° grid. One solve of MIOST with two maps, from 9000 points and packets of eight wavelengths (38 000 amplitudes), took 16 s.

`back_and_forth` is the back-and-forth nudging of Auroux and Blum: the model runs over a window forth, back and forth again, and after each step `gridded_pulls` draw it to the passes of the satellites within `fade` of that time. The model is any `Nudgeable`, such as [`SeaLevelQG`](ocean_qg.md), whose edges follow the maps of an optimal interpolation. The taper of the pulls is $\cos^2$ by default; filterax's `localization_matrix` holds the one of Gaspari and Cohn.

`CovariancePull` replaces the gain by a covariance. It takes the misfit of all the points of a step as the data of a small optimal interpolation, $\delta x = K_{*S} (K_{SS} + \rho^2 I)^{-1} r$, so its two numbers have a meaning: the width of the errors of the model, and the variance of the noise over that of those errors.

```python
nudged = CovariancePull(model, model.domain.coords_axis, kl.RBF(lengthscale=60e3), noise=0.3)
path = back_and_forth(nudged, start, pass_pulls(tracks, times), dt=dt)
```

Use it when you can say how wide the errors of the model are, or can tune the width on a made-up ocean: it reaches the nodes beside a track, and it gave the smaller error on the three made-up oceans that we tried (6.0 against 6.7 mm on average, each at its best of nine settings on those same oceans). `gridded_pulls` need no covariance, cost less where a step has thousands of points, and leave the spread away from a track to the `nudged` of the model.

The last run forth knows the passes before a time better than those after it. `both_ways=True` runs back once more from the end and returns the mean of the two.

`back_and_forth_ensemble` gives the maps error bars: each member starts from its own draw of the errors of the first guess and sees the tracks with a noise of its own.

```python
found = back_and_forth_ensemble(
    nudged,
    starts,  # (member, ...), draws of the optimal interpolation at the first time
    tracks,
    lambda seen: pass_pulls(seen, times),
    dt=dt,
    key=jax.random.key(0),
)
found.mean.sea_level, found.std.sea_level  # each (step, y, x)
```

A draw of an optimal interpolation is a draw $f$ of the prior, at the nodes and the points together, plus the map of $y + \varepsilon - f(S)$. The spread leaves out what the model itself gets wrong; the docstring has how often the truth was inside it on made-up oceans.

The corrections of a fit show what its model leaves out. If the model is right they cancel, and if a process is missing their mean has its pattern. `mean_correction` takes them from a nudging run, or from the flux of a 4D-Var, and `explained_by` compares the mean with the tendency of a candidate, such as the drift by β:

```python
path, increments = back_and_forth(nudged, start, pulls, dt=dt, return_increments=True)
mean = mean_correction(increments.sea_level, dt)
# or, for a fitted 4D-Var: mean_correction(dt * flux_series(fitted.flux, block_starts), dt)

# what β adds in one block, averaged over the states of the fit
drift = jnp.mean(
    (jax.vmap(step_with_beta)(states) - jax.vmap(step_without)(states)) / dt, axis=0
)
correlation, ratio = explained_by(mean, drift, rim=5)
```

`correction_pattern` reads three more patterns, each as one number:

| Pattern in the corrections | Number | What it points to |
|---|---|---|
| large only on the first days | `early` well above 1 | the starting map |
| the same over the whole box | `uniform` near 1 | a signal that QG can not make: give the problem a [rest](experiment_problem.md) |
| a pattern that stays for days | `persistence` longer than in draws from the prior | an error that lasts, which the prior should say |

```python
found = correction_pattern(corrections, dt, first=4)
```

A window of a few days with a few eddies has few independent parts. In our test on made-up oceans of 600 km and five days, the drift by a β five times too large stood out (correlations of 0.87, 0.92 and 0.62 without it in the model, and 0.49, 0.07 and -0.23 with it), and that of the real β did not. A 4D-Var of the first two of these oceans gave 0.92 and 0.97 without β, and 0.35 and 0.21 with it. Look for the same sign in several windows.

`dynamic_interpolation` is DYMOST (Ubelmann et al.): one map, at the middle of a few weeks, that the model run both ways carries to every point. The model is trusted less and less away from that time, and `unresolved_covariance` is the covariance of what it leaves out. The formula of the paper for it, as we read it, is not a covariance at the paper's own 15 and 14 days; this one has the same variance and always is.

```python
class InSpace(kl.AbstractStationaryKernel):
    """(1 + r + r²/6 − r³/6) exp(−r), the covariance of the paper."""

    lengthscale: Array
    variance: Array

    def shape(self, r2):
        r = jnp.sqrt(r2)
        return (1 + r + r2 / 6 - r * r2 / 6) * jnp.exp(-r)


in_space = InSpace(jnp.array(150e3), jnp.array(0.2**2)).select((1, 2))
in_time = kl.RBF(lengthscale=15 * DAY / jnp.sqrt(2)).select((0,))
ocean = in_space * in_time

points = jnp.column_stack([tracks.times, tracks.coords])  # of the tracks near one centre
left_out = unresolved_covariance(ocean, reference=middle * dt, fade=14 * DAY)
path = dynamic_interpolation(
    model,
    background,  # the states of a map by optimal interpolation, K + 1 of them
    modes.Phi,
    modes.std,
    read,  # the values of K + 1 states at the tracks
    tracks.values,
    left_out.gram(points) + 0.01**2 * jnp.eye(len(points)),
    reference=middle,
    dt=dt,
    fade=14 * DAY,
)
```

The error of a model that starts from a good map grows about linearly with the time from it, with opposite signs before and after. `drift_covariance` says so, where `unresolved_covariance` has the same sign on both sides: measure its two rates from runs of the model against a reference. `first_guess` starts the fit at given amplitudes, so that one iteration, whose cost is a run of the linearised model per mode, may be enough.

With one fit per centre, `blend_places` joins their maps into one.

`flow_smoother` is the variant of DYMOST that made the best maps of the Gulf Stream on real tracks: 5.9 cm on a satellite that was left out, against 7.5 cm for one fit per day with the published settings (geobench, `dymost_improved` and `dymost_plain` of `gulf_stream_2017`). It fits all the maps of a period at once. The model carries the map in blocks of a few hours, and what it gets wrong is a process in time that the next blocks carry on. The map is $x_b = L_b + \Phi w_b$, with the edges $L_b$ of an earlier map and $\Phi$ the `box_sines`, which vanish on the edges:

$$
w_{b+1} = \rho \odot (P_b w_b + c_b + \Delta t\, v_b) + \eta_{w,b},
\qquad
v_{b+1} = \rho \odot v_b + \eta_{v,b},
\qquad
\rho = e^{-\lambda \Delta t} .
$$

With `None` in place of the model it is an optimal interpolation, the run that says what the flow is worth.

```python
def qg_around(maps, substeps):  # the model around some maps
    background = InterpolatedForcing.from_data(DAY * jnp.arange(len(maps)), maps)
    return SeaLevelQG.create(**box, background=background, substeps=substeps)


sines = box_sines(*domain.coords_axis, shortest=80e3)
model_error = [
    (kl.RBF(lengthscale=jnp.array([84e3, 84e3]), variance=0.207**2), 12.0 * DAY),
    (kl.RBF(lengthscale=jnp.array([41e3, 41e3]), variance=0.07**2), 4.4 * DAY),
]
found = flow_smoother(
    qg_around,
    tracks,  # the anomaly, in metres and seconds from the first map
    sines,
    first_maps,  # daily, by optimal interpolation, with some days before and after
    model_error,
    state_of=SeaLevelQGState,
    dt=DAY / 4,
    fade=80e3,
    mean=mean_topography,
)
maps = found.at(places)  # (T, M)
```

`return_variance=True` finds the error bars too, as `found.variance_at(places)` and `found.variance_on_nodes()`. They are those of the linearised model: the variance falls to zero at the edges, which count as known, and the flow around the first maps counts as the true one. So expect them to be somewhat narrow.

`found.log_evidence` is $\log p(y)$ of the points, which chooses the settings that no map shows, such as the deformation radius of the model. Compare runs with the same points and the same first maps, without repeats, since a repeat runs around maps that have already seen the points:

```python
def evidence(wave_speed):  # c = f₀ L_d, in m/s
    def around(maps, substeps):
        background = InterpolatedForcing.from_data(DAY * jnp.arange(len(maps)), maps)
        return SeaLevelQG.create(
            **box, background=background, substeps=substeps, wave_speed=wave_speed
        )

    return flow_smoother(
        around, tracks, sines, first_maps, model_error, state_of=SeaLevelQGState,
        dt=DAY / 4, fade=80e3, mean=mean_topography, repeats=0,
    ).log_evidence


best = max([1.8, 2.2, 2.7, 3.3, 4.0], key=evidence)
```

The scales and lifetimes of the model error can be chosen the same way. Choose them with the radius: an error that changes within days explains the points without the flow, and the evidence then hardly depends on the radius.

The work grows as the cube of the number of sines. A large or very fine box is cheaper as patches that overlap, one call for each. With land, pass the model without it as `model_on_open_water` too.

`broad_map` fits the part of the sea level that is wider than a regional map, once for the whole ocean. A seasonal rise crosses a basin, so regions that each guess it alone disagree where they meet. The fit takes this backbone out of the points, the regions map what is left, and it is added back at the end.

$$
\bar{y} = A \Phi w + \varepsilon,
\qquad
\Big(I + \sum_g \Phi_g^\top \Sigma_{\varepsilon,g}^{-1} \Phi_g\Big)\, \hat{w} = \sum_g \Phi_g^\top \Sigma_{\varepsilon,g}^{-1} \bar{y}_g .
$$

- $\Phi$ are the `broad_shapes`, bumps spread evenly over the sea and over the period. With independent amplitudes $w \sim \mathcal{N}(0, I)$ their sum has the covariance $\sigma^2 e^{-(r/L)^2 - (t/T)^2}$, with $r$ the straight line through the Earth. A map of the sea makes them go round land, so the Pacific does not feel the Atlantic across Panama.
- $\bar{y} = A y$ are the `average_points` of pieces of the tracks, 300 km or so.
- $\Sigma_\varepsilon$ is the `EddyError`: the covariance of the eddies between averages, and the noise. It counts inside groups $g$ of averages, those of one tile of the sphere and one slab of time.

Places are points $(x, y, z)$ from the centre of the Earth, so the date line needs no care.

```python
from kernellib import EARTH_RADIUS_KM
from kernellib.functional import lonlat_to_unit

place = lambda lon, lat: EARTH_RADIUS_KM * lonlat_to_unit(jnp.stack([lon, lat], axis=1))

shapes = broad_shapes(
    std=0.099, length=1370.0, lifetime=103.0,  # m, km, days
    span=(0.0, 43.0),
    sea=(lat, lon, wet),  # cells of 1°, a narrow isthmus counted as land
    spacing=700.0,
)
eddies = kl.RBF(lengthscale=jnp.array([20.0, 120.0, 120.0, 120.0]) / jnp.sqrt(2), variance=0.1**2)
error = EddyError(eddies, tile=1000.0, slab=43.0)

# tracks: a PointObservations on place(lon, lat), one satellite after the other
means = average_points(tracks, length=300.0, pause=0.01)
broad = broad_map(means, shapes, error=error)

left = tracks.values - broad.at(tracks)  # (N,), what the regions map
maps = regional_maps + broad.at(place(lon_of_map, lat_of_map), days)  # (T, M)
```

The regions must see the points less the backbone, and see it once: maps that start a model or hold its edges may already contain it. The kernel of a region should then hold no broad part.

The system is a sum, so it can be built file by file:

```python
system = broad_system(means_of_first_slab, shapes, error=error)
system = system + broad_system(means_of_next_slab, shapes, error=error)
broad = system.solved()
```

Two calls count as independent, so cut the files at multiples of `slab`. Do not cut by satellite, because two satellites see the same eddies. The averages are few, so those of all satellites over a slab can be joined first.

On a made-up globe with five satellites over 43 days, 262,000 averages and 3,500 shapes took 60 s and 1.4 GB on four cores. The error of the map was 1.8 cm on a broad signal of 10 cm, under eddies of 10 cm. It held 3 % of the variance of the eddies.

A second, fast part, such as the waves that the wind makes, is another set of shapes: `broad_map(means, [slow, fast], error=error)`.

::: sesmax_experiment.mapping
