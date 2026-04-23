/-
MATH-benchmark-style problem (Algebra / Inequality, Level 2).

English statement:
  "Prove that x² + 1 ≥ 2x for all real x."

Reasoning (English):
  x² + 1 - 2x = (x - 1)² ≥ 0
  ⟹ x² + 1 ≥ 2x.

Equality holds iff x = 1 (not stated in this theorem — kept simple).
-/

import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

namespace LCA.Experiments

theorem sq_plus_one_ge_two_mul (x : ℝ) : x ^ 2 + 1 ≥ 2 * x := by
  nlinarith [sq_nonneg (x - 1)]

end LCA.Experiments
