import Noether
import Noether.Generated.ModesSolveTheProjection

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: modes_solve_the_projection_is_zero stmt-hash=705f718a02e5
theorem modes_solve_the_projection_is_zero (dx : ℝ) (dy : ℝ) (f : ℝ) (a : ℝ) (b : ℝ) (c : ℝ) (e : ℝ) (values0 : ℝ) (values1 : ℝ) (psi0 : ℝ) (psi1 : ℝ) (psi2 : ℝ) (psi3 : ℝ) (psi4 : ℝ) (psi5 : ℝ) (psi6 : ℝ) (psi7 : ℝ) (psi8 : ℝ) (psi9 : ℝ) (psi10 : ℝ) (psi11 : ℝ) (psi12 : ℝ) (psi13 : ℝ) (psi14 : ℝ) (psi15 : ℝ) (psi16 : ℝ) (psi17 : ℝ) (w0 : ℝ) (w1 : ℝ) (hyp0 : dx > (0 : ℝ)) (hyp1 : dy > (0 : ℝ)) (hdom0 : (((((4 : ℝ) * dx) / (4 : ℝ)) ^ (2 : ℕ))) ≠ 0) (hdom1 : ((4 : ℝ)) ≠ 0) (hdom2 : (((((4 : ℝ) * dy) / (4 : ℝ)) ^ (2 : ℕ))) ≠ 0) (hdom3 : ((a * e)) ≠ 0) (hdom4 : (e) ≠ 0) :
    ((w0 * (((((((((a * psi5) + (b * psi14)) - ((2 : ℝ) * ((a * psi4) + (b * psi13)))) + ((a * psi3) + (b * psi12))) / ((((4 : ℝ) * dx) / (4 : ℝ)) ^ (2 : ℕ))) + (((((a * psi7) + (b * psi16)) - ((2 : ℝ) * ((a * psi4) + (b * psi13)))) + ((a * psi1) + (b * psi10))) / ((((4 : ℝ) * dy) / (4 : ℝ)) ^ (2 : ℕ)))) - (((f ^ (2 : ℕ)) * values0) * ((a * psi4) + (b * psi13)))) - ((a * (((((psi5 - psi4) - (psi4 - psi3)) / ((((4 : ℝ) * dx) / (4 : ℝ)) ^ (2 : ℕ))) + (((psi7 - psi4) - (psi4 - psi1)) / ((((4 : ℝ) * dy) / (4 : ℝ)) ^ (2 : ℕ)))) - ((f ^ (2 : ℕ)) * (((((c * b) + e) / (a * e)) * (values0 * ((a * psi4) + (b * psi13)))) + ((((fun x => -x) b) / (a * e)) * (values1 * (((c * a) * psi4) + (((c * b) + e) * psi13)))))))) + (b * (((((psi14 - psi13) - (psi13 - psi12)) / ((((4 : ℝ) * dx) / (4 : ℝ)) ^ (2 : ℕ))) + (((psi16 - psi13) - (psi13 - psi10)) / ((((4 : ℝ) * dy) / (4 : ℝ)) ^ (2 : ℕ)))) - ((f ^ (2 : ℕ)) * (((((fun x => -x) c) / e) * (values0 * ((a * psi4) + (b * psi13)))) + (((1 : ℝ) / e) * (values1 * (((c * a) * psi4) + (((c * b) + e) * psi13)))))))))) + ((((((c * b) + e) / (a * e)) * ((a * psi4) + (b * psi13))) + ((((fun x => -x) b) / (a * e)) * (((c * a) * psi4) + (((c * b) + e) * psi13)))) - psi4))) + (w1 * ((((((((((c * a) * psi5) + (((c * b) + e) * psi14)) - ((2 : ℝ) * (((c * a) * psi4) + (((c * b) + e) * psi13)))) + (((c * a) * psi3) + (((c * b) + e) * psi12))) / ((((4 : ℝ) * dx) / (4 : ℝ)) ^ (2 : ℕ))) + ((((((c * a) * psi7) + (((c * b) + e) * psi16)) - ((2 : ℝ) * (((c * a) * psi4) + (((c * b) + e) * psi13)))) + (((c * a) * psi1) + (((c * b) + e) * psi10))) / ((((4 : ℝ) * dy) / (4 : ℝ)) ^ (2 : ℕ)))) - (((f ^ (2 : ℕ)) * values1) * (((c * a) * psi4) + (((c * b) + e) * psi13)))) - (((c * a) * (((((psi5 - psi4) - (psi4 - psi3)) / ((((4 : ℝ) * dx) / (4 : ℝ)) ^ (2 : ℕ))) + (((psi7 - psi4) - (psi4 - psi1)) / ((((4 : ℝ) * dy) / (4 : ℝ)) ^ (2 : ℕ)))) - ((f ^ (2 : ℕ)) * (((((c * b) + e) / (a * e)) * (values0 * ((a * psi4) + (b * psi13)))) + ((((fun x => -x) b) / (a * e)) * (values1 * (((c * a) * psi4) + (((c * b) + e) * psi13)))))))) + (((c * b) + e) * (((((psi14 - psi13) - (psi13 - psi12)) / ((((4 : ℝ) * dx) / (4 : ℝ)) ^ (2 : ℕ))) + (((psi16 - psi13) - (psi13 - psi10)) / ((((4 : ℝ) * dy) / (4 : ℝ)) ^ (2 : ℕ)))) - ((f ^ (2 : ℕ)) * (((((fun x => -x) c) / e) * (values0 * ((a * psi4) + (b * psi13)))) + (((1 : ℝ) / e) * (values1 * (((c * a) * psi4) + (((c * b) + e) * psi13)))))))))) + ((((((fun x => -x) c) / e) * ((a * psi4) + (b * psi13))) + (((1 : ℝ) / e) * (((c * a) * psi4) + (((c * b) + e) * psi13)))) - psi13)))) = (0 : ℝ) := by
  -- the inverse of the matrix of the modes divides by a and by e
  have ha : a ≠ 0 := left_ne_zero_of_mul hdom3
  field_simp
  ring

