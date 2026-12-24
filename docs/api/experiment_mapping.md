# Maps from tracks

Maps of a field, such as the sea level, from the points that altimeters leave along their tracks. These methods need no gradient of a model; the 4D-Var of the same tracks is a [`Problem`](experiment_problem.md).

`optimal_interpolation` gives the mean of a Gaussian process with covariance $k$, from the $N$ points $S$ within `reach` of each map,

$$
\hat{x}(s_*) = k(s_*, S)\,\big(k(S, S) + \sigma_\varepsilon^2 I\big)^{-1} y .
$$

The covariance decides the method. A Gaussian of 1° and 7 days with $\sigma_\varepsilon$ = 5 cm is the reference of the 2020a data challenge, and [`wave_packet_covariance`](param_basis.md) is MIOST. The field has mean zero, so subtract a mean map from the values first if there is one.

```python
import jax.numpy as jnp
import numpy as np
from sesmax_experiment.mapping import blend_windows, optimal_interpolation
from sesmax_param import wave_packet_covariance

DAY = 86400.0
scales = jnp.array([7 * DAY, 1.0, 1.0])  # (t, y, x), in s and degrees


def gaussian(a, b):
    lags = (a[:, None] - b[None]) / scales
    return jnp.exp(-jnp.sum(lags**2, axis=-1))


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

On the four satellites of the 2020a challenge, in float64 on four cores, a daily map from the 7900 points within 7 days of it took 2.5 s on a ¼° grid. One solve of MIOST with two maps, from 9000 points and packets of eight wavelengths (38 000 amplitudes), took 16 s.

`back_and_forth` is the back-and-forth nudging of Auroux and Blum: the model runs over a window forth, back and forth again, and after each step `gridded_pulls` draw it to the passes of the satellites within `fade` of that time. The model is any `Nudgeable`, such as [`SeaLevelQG`](ocean_qg.md), whose edges follow the maps of an optimal interpolation. The taper of the pulls is $\cos^2$ by default; filterax's `localization_matrix` holds the one of Gaspari and Cohn.

::: sesmax_experiment.mapping
