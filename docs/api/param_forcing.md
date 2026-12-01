# Param: forcing

Forcing terms in the package `sesmax-param` (import `sesmax_param`): fields in tendency units that do not read the state.
The wind-stress operators turn a surface stress into the momentum tendency of the top layer or into the vorticity forcing $\nabla \times \boldsymbol{\tau} / (\rho_0 H)$, and `SeasonalWindForcing` is a seasonal field with a learnable amplitude.
They were in `sesmax_core` until sesmax#261; only the import changed.

::: sesmax_param.forcing
