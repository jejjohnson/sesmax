# Param: model error in vardax

The bridge from a model error to vardax, in `sesmax_param.da`, which needs vardax (it comes with `sesmax-core[da]`) and is not imported by `import sesmax_param`. vardax adds its model error as an increment after each step, so `to_vardax` folds the step into the temporal modes, χ̄_kc = ∫ χ_c(t) dt over step k; `WeakFourDVar` then returns the coefficients of the `ModelError` in its own tendency units, and refining the step does not change the prior. `coloured` builds a model error with an AR(1) correlation in time from vardax's `ModelErrorBasis.ar1`, held constant over each step.

::: sesmax_param.da
