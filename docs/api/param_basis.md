# Param: bases

The reduced-order bases that let a data-assimilation run estimate a forcing, in the package `sesmax-param` (import `sesmax_param`): a few coefficients, each with a prior standard deviation, times fixed spatial and temporal modes.
`BasisForcing` is a scalar field and `VectorBasisForcing` a field with several components. The coefficients of a `BasisForcing` pair with its atoms one to one, or, as a $K \times M$ array, form a separable frame of $K$ temporal and $M$ spatial modes, $u(t) = \Phi c^\top b(t)$, for any temporal gate; their prior is the per-mode standard deviation of the spatial basis, or a prior on the leaf, `coeffs=with_prior(c, OperatorGaussian(...))` with the mean shaped like `c`, such as the Kronecker prior $L_t \otimes L_s$ on the coefficients flattened row-major, whose spatial factor may be a dense covariance on the grid; the `spatial_from_*` constructors build the spatial modes from functax's bases on a `Domain`, and `control_filter` selects the coefficients for an optimiser.
`wave_packet_forcing` is the control of a reduced-order 4D-Var of sea level (Le Guillou et al.): directional waves under compact tapers in space and time, one `BasisForcing` per wavelength in a `SumForcing`, whose lifetimes and prior standard deviations are functions of the wavelength, or of the wavelength and the place of a packet.
`flux_series` gives the fields of a forcing at many times in one matrix product per basis. A `TimeWindow` uses it for the flux of a `SeaLevelQG`: with 27 000 amplitudes on 107 × 71 nodes and 56 blocks, a gradient of the 4D-Var took 3.1 s on one core, against 5.0 s with one product per block.
`wave_packet_covariance` is the covariance of a field made of the same packets, a [kernellib](https://jejjohnson.github.io/kernellib/) kernel on points $(t, y, x)$. [`optimal_interpolation`](experiment_mapping.md) under it is MIOST (Ubelmann et al.), and never holds the amplitudes. To fit its standard deviations and lifetimes by gradient, give `shortest`, which fixes the windows in time.
`wave_packet_statistics` finds the standard deviation and the lifetime of each wavelength from a series of maps, for either of the two:

```python
found = wave_packet_statistics(domain, maps, 1.0, wavelengths=wavelengths)  # daily maps
# a wavelength that the others explain has no amplitude and no lifetime: leave it out
seen = {
    wavelength: (std, lifetime)
    for wavelength, std, lifetime in zip(wavelengths, *found, strict=True)
    if std > 0.0
}
covariance = wave_packet_covariance(
    domain,
    wavelengths=tuple(seen),
    std=lambda wavelength, centers: seen[wavelength][0],
    lifetime=lambda wavelength, centers: seen[wavelength][1],
    duration=15.0,
)
```

The same packets without a time are a smooth prior for a map, such as the start of a 4D-Var, through vardax's `LinearParameterization`: `unknowns={**priors(model), "state.sea_level": vardax.LinearParameterization(vardax.linear_basis(packets.Phi, variance=packets.std**2), background)}` with `packets = spatial_from_wave_packets(...)`.
They were in `sesmax_core` until sesmax#261; only the import changed. The core's `ForcingTerm` lifts any of them into a model's tendency.

::: sesmax_param.basis
