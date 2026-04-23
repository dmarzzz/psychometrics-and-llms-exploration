/-
MATH-benchmark-style problem (Algebra, Level 1-2).

English statement:
  "If x + y = 10 and xy = 21, find x² + y²."

Expected answer: 58.

Reasoning (English):
  (x + y)² = x² + 2xy + y²
  100     = x² + 2(21) + y²
  x² + y² = 58

The Lean statement below captures BOTH the premises and the claimed answer.
You should hand-check that the English above and the theorem below say the same
thing. Everything after the `:=` is machine-checked.
-/

import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

namespace LCA.Experiments

theorem algebra1 (x y : ℝ) (h_sum : x + y = 10) (h_prod : x * y = 21) :
    x ^ 2 + y ^ 2 = 58 := by
  have h1 : (x + y) ^ 2 = x ^ 2 + 2 * (x * y) + y ^ 2 := by ring
  rw [h_sum, h_prod] at h1
  linarith

end LCA.Experiments
