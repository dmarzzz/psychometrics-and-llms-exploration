/-
MATH-benchmark-style problem (Number Theory, Level 1).

English statement:
  "The sum of any two consecutive integers is odd."

Formalization:
  For every integer n, there exists an integer k such that
  n + (n + 1) = 2 * k + 1.

Again: hand-check that the theorem statement says what the English says.
Proof is machine-checked.
-/

import Mathlib.Tactic.Ring

namespace LCA.Experiments

theorem consecutive_sum_odd (n : ℤ) : ∃ k : ℤ, n + (n + 1) = 2 * k + 1 := by
  exact ⟨n, by ring⟩

end LCA.Experiments
