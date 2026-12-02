# Param: model error

Model error in the package `sesmax-param` (import `sesmax_param`), as a forcing in tendency units whose prior means the same at any time step (SP-1 of the param design, sesmax#264). `ModelError` is η(s, t) = ∑_c ∑_d χ_c(t) A_cd φ_d(s), a separable space-time basis with a Kronecker prior on the coefficients A, and is added to a tendency like any other forcing, with `ForcingTerm` and `add_to`. `bias` builds the one-mode, constant-in-time case. The prior of A_cd has standard deviation σ_c σ_d, so only that product has a scale: the constructors put the units of the tendency on the spatial σ_d. White noise stays out of the package (SP-2).

::: sesmax_param.error
