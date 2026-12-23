import Noether
import Noether.Generated.UpwindConvectionNeverGainsEnergy

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: upwind_convection_never_gains_energy_never_positive stmt-hash=d461e4531197
theorem upwind_convection_never_gains_energy_never_positive (dx : ℝ) (u0 : ℝ) (u1 : ℝ) (u2 : ℝ) (hyp0 : dx > (0 : ℝ)) (hyp1 : u0 > (0 : ℝ)) (hyp2 : u1 > (0 : ℝ)) (hyp3 : u2 > (0 : ℝ)) (hdom0 : ((((3 : ℝ) * dx) / (3 : ℝ))) ≠ 0) (hdom1 : ((3 : ℝ)) ≠ 0) :
    (((0.5 : ℝ) * (((((0.5 : ℝ) * ((fun x => -x) ((((if (decide (((0.5 : ℝ) * (u0 + u1)) ≥ (0 : ℝ))) then u0 else u1) * ((0.5 : ℝ) * (u0 + u1))) - ((if (decide (((0.5 : ℝ) * (u2 + u0)) ≥ (0 : ℝ))) then u2 else u0) * ((0.5 : ℝ) * (u2 + u0)))) / (((3 : ℝ) * dx) / (3 : ℝ))))) * ((2 : ℝ) * u0)) + (((0.5 : ℝ) * ((fun x => -x) ((((if (decide (((0.5 : ℝ) * (u1 + u2)) ≥ (0 : ℝ))) then u1 else u2) * ((0.5 : ℝ) * (u1 + u2))) - ((if (decide (((0.5 : ℝ) * (u0 + u1)) ≥ (0 : ℝ))) then u0 else u1) * ((0.5 : ℝ) * (u0 + u1)))) / (((3 : ℝ) * dx) / (3 : ℝ))))) * ((2 : ℝ) * u1))) + (((0.5 : ℝ) * ((fun x => -x) ((((if (decide (((0.5 : ℝ) * (u2 + u0)) ≥ (0 : ℝ))) then u2 else u0) * ((0.5 : ℝ) * (u2 + u0))) - ((if (decide (((0.5 : ℝ) * (u1 + u2)) ≥ (0 : ℝ))) then u1 else u2) * ((0.5 : ℝ) * (u1 + u2)))) / (((3 : ℝ) * dx) / (3 : ℝ))))) * ((2 : ℝ) * u2)))) * (((3 : ℝ) * dx) / (3 : ℝ))) ≤ (0 : ℝ) := by
  have h01 : 0 ≤ 0.5 * (u0 + u1) := by positivity
  have h12 : 0 ≤ 0.5 * (u1 + u2) := by positivity
  have h20 : 0 ≤ 0.5 * (u2 + u0) := by positivity
  -- each face reads the cell on its left; the size of a cell cancels
  simp only [ge_iff_le, h01, h12, h20, decide_true, ite_true]
  -- a³ + 2b³ − 3ab² = (a − b)² (a + 2b), once for each face
  have k01 : 0 ≤ (u0 - u1) ^ 2 * (u0 + 2 * u1) := by positivity
  have k12 : 0 ≤ (u1 - u2) ^ 2 * (u1 + 2 * u2) := by positivity
  have k20 : 0 ≤ (u2 - u0) ^ 2 * (u2 + 2 * u0) := by positivity
  field_simp
  nlinarith [k01, k12, k20]

