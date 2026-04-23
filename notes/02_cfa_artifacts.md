# 02: Full CFA comparison + misleading-rankings artifact

## Five competing CFA models

| Model | χ² | df | CFI | TLI | RMSEA | AIC | BIC |
|---|---|---|---|---|---|---|---|
| M1: 1-factor (g) | 2027.8 | 275 | 0.462 | 0.413 | 0.321 | 36 | 143 |
| M2: 2-factor (Retrieve / Generate, EFA-derived) | 1452.6 | 274 | 0.638 | 0.604 | 0.263 | 56 | 165 |
| M3: 7-factor (declared HELMET categories) | 883.9 | 254 | 0.807 | 0.772 | 0.200 | 114 | 266 |
| M4: Bifactor (g + 7 specific) | 946.7 | 251 | 0.787 | 0.745 | 0.211 | 118 | 277 |
| M5: 2-bifactor (g + Retrieve + Generate) | 1006.4 | 250 | 0.768 | 0.722 | 0.221 | 118 | 279 |

## Interpretation (auto)

- Best CFI: **M3: 7-factor (declared HELMET categories)** (CFI = 0.807, RMSEA = 0.200)
- **No model meets conventional good-fit criteria (CFI ≥ .95, RMSEA ≤ .06).** This is itself a finding: HELMET's covariance structure is not well-described by any simple factor model. However, parallel analysis indicates only k = 2 factors are statistically distinguishable.

## Misleading-rankings artifact

- Found 15 top model pairs where one model wins on overall HELMET but the other wins on a latent factor.

Top 5 flips:

| Wins overall | Wins on latent | Factor | Overall gap | Latent gap |
|---|---|---|---|---|
| Yi-6B-200k | Llama-3-70B-θ | F2_generate | 31.25 | 0.06 |
| Gemma-3-12B | Qwen2.5-1.5B-Inst | F2_generate | 30.44 | 0.47 |
| Mistral-Nemo | Llama-3-70B-θ | F2_generate | 28.79 | 0.90 |
| Gemma-3-27B | Qwen2.5-3B-Inst | F2_generate | 28.36 | 0.18 |
| Jamba-1.5-Mini | Gemini-1.5-Flash | F2_generate | 0.55 | 27.86 |

This demonstrates Bean et al. (2025) recommendation #2 violation: HELMET's flat overall score conflates the two latent constructs and produces rankings that reverse when broken out by the underlying psychological dimensions.
