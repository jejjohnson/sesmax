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

The columns of the points are $(t, y, x)$, so a kernel that reads the time from the last one, such as kernellib's `Advected`, needs `.select((1, 2, 0))`.

The solve is gaussx's, and the map is the mean that a `GPPrior` of pyrox-gp gives with the same kernel. pyrox-gp is the place to fit the parameters of a kernel, by its `log_marginal`, and to get a variance; the fitted kernel then goes in here.

On the four satellites of the 2020a challenge, in float64 on four cores, a daily map from the 7900 points within 7 days of it took 2.5 s on a ¼° grid. One solve of MIOST with two maps, from 9000 points and packets of eight wavelengths (38 000 amplitudes), took 16 s.

`back_and_forth` is the back-and-forth nudging of Auroux and Blum: the model runs over a window forth, back and forth again, and after each step `gridded_pulls` draw it to the passes of the satellites within `fade` of that time. The model is any `Nudgeable`, such as [`SeaLevelQG`](ocean_qg.md), whose edges follow the maps of an optimal interpolation. The taper of the pulls is $\cos^2$ by default; filterax's `localization_matrix` holds the one of Gaspari and Cohn.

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

::: sesmax_experiment.mapping
