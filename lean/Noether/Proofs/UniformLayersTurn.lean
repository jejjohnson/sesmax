import Noether
import Noether.Generated.UniformLayersTurn

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: uniform_layers_turn_is_zero stmt-hash=b4e7157b0e0b
theorem uniform_layers_turn_is_zero (f : ℝ) (g0 : ℝ) (g1 : ℝ) (H0 : ℝ) (H1 : ℝ) (h0 : ℝ) (h1 : ℝ) (u0 : ℝ) (u1 : ℝ) (v0 : ℝ) (v1 : ℝ) (a0 : ℝ) (a1 : ℝ) (b0 : ℝ) (b1 : ℝ) (hyp0 : h0 > (0 : ℝ)) (hyp1 : h1 > (0 : ℝ)) (hdom0 : (((0.25 : ℝ) * (((h0 + h0) + h0) + h0))) ≠ 0) (hdom1 : ((1 : ℝ)) ≠ 0) (hdom2 : (((0.25 : ℝ) * (((h1 + h1) + h1) + h1))) ≠ 0) :
    (((a0 * (((((0.5 : ℝ) * ((if (decide (((0.25 : ℝ) * (((h0 + h0) + h0) + h0)) = (0 : ℝ))) then Noether.nan else (((0.25 : ℝ) * (((f + f) + f) + f)) / ((0.25 : ℝ) * (((h0 + h0) + h0) + h0)))) + (if (decide (((0.25 : ℝ) * (((h0 + h0) + h0) + h0)) = (0 : ℝ))) then Noether.nan else (((0.25 : ℝ) * (((f + f) + f) + f)) / ((0.25 : ℝ) * (((h0 + h0) + h0) + h0)))))) * ((0.25 : ℝ) * ((((((0.5 : ℝ) * (h0 + h0)) * v0) + (((0.5 : ℝ) * (h0 + h0)) * v0)) + (((0.5 : ℝ) * (h0 + h0)) * v0)) + (((0.5 : ℝ) * (h0 + h0)) * v0)))) - (((((0.5 : ℝ) * (((0.5 : ℝ) * ((u0 ^ (2 : ℕ)) + (u0 ^ (2 : ℕ)))) + ((0.5 : ℝ) * ((v0 ^ (2 : ℕ)) + (v0 ^ (2 : ℕ)))))) + (g0 * ((h1 - H1) + (h0 - H0)))) - (((0.5 : ℝ) * (((0.5 : ℝ) * ((u0 ^ (2 : ℕ)) + (u0 ^ (2 : ℕ)))) + ((0.5 : ℝ) * ((v0 ^ (2 : ℕ)) + (v0 ^ (2 : ℕ)))))) + (g0 * ((h1 - H1) + (h0 - H0))))) / (1 : ℝ))) - (f * v0))) + (b0 * (((((fun x => -x) ((0.5 : ℝ) * ((if (decide (((0.25 : ℝ) * (((h0 + h0) + h0) + h0)) = (0 : ℝ))) then Noether.nan else (((0.25 : ℝ) * (((f + f) + f) + f)) / ((0.25 : ℝ) * (((h0 + h0) + h0) + h0)))) + (if (decide (((0.25 : ℝ) * (((h0 + h0) + h0) + h0)) = (0 : ℝ))) then Noether.nan else (((0.25 : ℝ) * (((f + f) + f) + f)) / ((0.25 : ℝ) * (((h0 + h0) + h0) + h0))))))) * ((0.25 : ℝ) * ((((((0.5 : ℝ) * (h0 + h0)) * u0) + (((0.5 : ℝ) * (h0 + h0)) * u0)) + (((0.5 : ℝ) * (h0 + h0)) * u0)) + (((0.5 : ℝ) * (h0 + h0)) * u0)))) - (((((0.5 : ℝ) * (((0.5 : ℝ) * ((u0 ^ (2 : ℕ)) + (u0 ^ (2 : ℕ)))) + ((0.5 : ℝ) * ((v0 ^ (2 : ℕ)) + (v0 ^ (2 : ℕ)))))) + (g0 * ((h1 - H1) + (h0 - H0)))) - (((0.5 : ℝ) * (((0.5 : ℝ) * ((u0 ^ (2 : ℕ)) + (u0 ^ (2 : ℕ)))) + ((0.5 : ℝ) * ((v0 ^ (2 : ℕ)) + (v0 ^ (2 : ℕ)))))) + (g0 * ((h1 - H1) + (h0 - H0))))) / (1 : ℝ))) + (f * u0)))) + ((a1 * (((((0.5 : ℝ) * ((if (decide (((0.25 : ℝ) * (((h1 + h1) + h1) + h1)) = (0 : ℝ))) then Noether.nan else (((0.25 : ℝ) * (((f + f) + f) + f)) / ((0.25 : ℝ) * (((h1 + h1) + h1) + h1)))) + (if (decide (((0.25 : ℝ) * (((h1 + h1) + h1) + h1)) = (0 : ℝ))) then Noether.nan else (((0.25 : ℝ) * (((f + f) + f) + f)) / ((0.25 : ℝ) * (((h1 + h1) + h1) + h1)))))) * ((0.25 : ℝ) * ((((((0.5 : ℝ) * (h1 + h1)) * v1) + (((0.5 : ℝ) * (h1 + h1)) * v1)) + (((0.5 : ℝ) * (h1 + h1)) * v1)) + (((0.5 : ℝ) * (h1 + h1)) * v1)))) - (((((0.5 : ℝ) * (((0.5 : ℝ) * ((u1 ^ (2 : ℕ)) + (u1 ^ (2 : ℕ)))) + ((0.5 : ℝ) * ((v1 ^ (2 : ℕ)) + (v1 ^ (2 : ℕ)))))) + ((g0 * ((h1 - H1) + (h0 - H0))) + (g1 * (h1 - H1)))) - (((0.5 : ℝ) * (((0.5 : ℝ) * ((u1 ^ (2 : ℕ)) + (u1 ^ (2 : ℕ)))) + ((0.5 : ℝ) * ((v1 ^ (2 : ℕ)) + (v1 ^ (2 : ℕ)))))) + ((g0 * ((h1 - H1) + (h0 - H0))) + (g1 * (h1 - H1))))) / (1 : ℝ))) - (f * v1))) + (b1 * (((((fun x => -x) ((0.5 : ℝ) * ((if (decide (((0.25 : ℝ) * (((h1 + h1) + h1) + h1)) = (0 : ℝ))) then Noether.nan else (((0.25 : ℝ) * (((f + f) + f) + f)) / ((0.25 : ℝ) * (((h1 + h1) + h1) + h1)))) + (if (decide (((0.25 : ℝ) * (((h1 + h1) + h1) + h1)) = (0 : ℝ))) then Noether.nan else (((0.25 : ℝ) * (((f + f) + f) + f)) / ((0.25 : ℝ) * (((h1 + h1) + h1) + h1))))))) * ((0.25 : ℝ) * ((((((0.5 : ℝ) * (h1 + h1)) * u1) + (((0.5 : ℝ) * (h1 + h1)) * u1)) + (((0.5 : ℝ) * (h1 + h1)) * u1)) + (((0.5 : ℝ) * (h1 + h1)) * u1)))) - (((((0.5 : ℝ) * (((0.5 : ℝ) * ((u1 ^ (2 : ℕ)) + (u1 ^ (2 : ℕ)))) + ((0.5 : ℝ) * ((v1 ^ (2 : ℕ)) + (v1 ^ (2 : ℕ)))))) + ((g0 * ((h1 - H1) + (h0 - H0))) + (g1 * (h1 - H1)))) - (((0.5 : ℝ) * (((0.5 : ℝ) * ((u1 ^ (2 : ℕ)) + (u1 ^ (2 : ℕ)))) + ((0.5 : ℝ) * ((v1 ^ (2 : ℕ)) + (v1 ^ (2 : ℕ)))))) + ((g0 * ((h1 - H1) + (h0 - H0))) + (g1 * (h1 - H1))))) / (1 : ℝ))) + (f * u1))))) = (0 : ℝ) := by
  -- every corner is wet, so the potential vorticity takes its regular branch
  simp only [hdom0, hdom2, decide_false, Bool.false_eq_true, ite_false]
  field_simp
  ring

