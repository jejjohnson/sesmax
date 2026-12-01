# Forcing

Forcing fields and the reduced-order bases that let a data-assimilation run estimate a forcing: a few coefficients, each with a prior standard deviation, times spatial and temporal modes.

The module also holds the forcing operators, which take the fields they act on and return a tendency: wind stress and wind-stress curl, linear and quadratic bottom drag, Rayleigh damping, their raw tendency functions, and the mask-free `linear_drag` and `rayleigh_relaxation`.
A `ForcingProtocol` is a field of time and place, and an `AbstractForcing` is an operator on a state, so a model uses the first as an input and the second inside its tendency.

`InterpolatedForcing.from_data` reads samples of a forcing between their times.
`method="linear"` and `method="cubic"` build diffrax's paths, and a functax 1-D scheme (`CubicSpline()` for a C² spline, `Pchip()` for a reconstruction that stays between neighbouring samples, ...) builds an integrix `SampledPath`.
`outside` says what a scheme does past the samples; it extrapolates by default, as diffrax's paths do.
The reconstruction has a kink at every sample time, where a step that straddles it loses order, so pass `step_ts` to the step control (`imex_stepsize_controller(step_ts=forcing.step_ts)`) or take fixed steps that divide the sample spacing.

A covariate is a known field from outside the model: a wind product, a bathymetry, a land mask.
It does not depend on the state, it is not a tendency, and nothing estimates it, so it is not a forcing with unknowns such as `SeasonalWindForcing` or `BasisForcing`.
`Covariates` holds them by name, each either a record read by `InterpolatedForcing` or a constant array, and `covariates("u", t)` returns the field in its own units.
A term or an observation operator keeps the covariates it reads as a field of its own: every read is cut from the backward pass, `trainable_mask` marks every leaf under a `Covariates` `False`, and `step_ts` is the sorted union of the records' sample times.
A covariate that is uncertain is promoted to a parameter with a prior instead.

::: sesmax_core.forcing
