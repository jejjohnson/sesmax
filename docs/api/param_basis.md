# Param: bases

The reduced-order bases that let a data-assimilation run estimate a forcing, in the package `sesmax-param` (import `sesmax_param`): a few coefficients, each with a prior standard deviation, times fixed spatial and temporal modes.
`BasisForcing` is a scalar field and `VectorBasisForcing` a field with several components; the `spatial_from_*` constructors build the spatial modes from functax's bases on a `Domain`, and `control_filter` selects the coefficients for an optimiser.
They were in `sesmax_core` until sesmax#261; only the import changed. The core's `ForcingTerm` lifts any of them into a model's tendency.

::: sesmax_param.basis
