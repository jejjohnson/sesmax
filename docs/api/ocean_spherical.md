# Ocean: models on the sphere

The models on a latitude band of the sphere, moved from somax. Their tendencies, end states and diagnostics are held to stored reference arrays in float64, at a relative 1e-12 for `SphericalSWM` and 1e-9 for `SphericalQG`, whose streamfunction is solved to a tolerance (`packages/sesmax-ocean/tests/spherical/test_reference.py`).

A run differs from the same run in somax in three ways. somax's T rows were half a cell too far south of the band it was given; here they are its cell centres. The cell areas are exact, where somax's were `R² cos φ Δλ Δφ`. The default radius and rotation rate are geophysix's (6,371,008.8 m and 7.292115e-5 1/s); somax used 6,371,200 m and 2π/86,164 s.

Fixed since, in `SphericalSWM`:

- It conserves mass. somax took no flux through the edge faces, so the cells along the edge had a wrong thickness tendency.
- The Coriolis term and the Bernoulli gradient are right at a periodic edge. somax read ghosts there that no one had filled.
- The friction is the divergence of a trace-free stress on the sphere, `model.friction`, so solid-body rotation feels none, and it keeps angular momentum and drains energy. somax diffused each velocity component as a tracer.
- Walls and coasts are free slip. The potential vorticity on them is `f / h`, and no friction acts along a coast. In somax it was zero on coasts and on the southern wall, which halved the Coriolis term beside them.
- The Coriolis parameter is at T, and averaged to the corners once. somax averaged the one at the corners, which put it half a cell too far north.

Fixed since, in `SphericalQG`:

- The velocity is the rotated gradient of the streamfunction averaged to the corners, so it is non-divergent and none of it crosses the walls. somax averaged the two derivatives, whose ghosts no one had filled.
- The advection and the viscous term take their fluxes through the seam in longitude.
- The streamfunction is solved directly without land, and beside it by conjugate gradients that this solve preconditions, in about ten steps for compact land. somax ran plain conjugate gradients and stopped at 500 steps without a word: ψ was wrong by 0.9 % on 256 × 128 cells and by 4.6 % on 512 × 256, and a smooth field gave NaN in float32. An inversion that fails now raises.

::: sesmax_ocean.spherical
