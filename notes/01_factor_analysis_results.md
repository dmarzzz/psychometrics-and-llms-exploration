# 01: Factor Analysis Results — HELMET sub-tasks at 128K input length
**N = 63 models × 25 sub-tasks across 7 declared categories.**
## Factorability
- Bartlett's test of sphericity: χ² = 2984.1, p = 0.00e+00
- KMO measure of sampling adequacy (overall): **0.873** (>.6 acceptable, >.8 good)
## Parallel analysis
- Horn's method (n_iter = 1000, 95th percentile) recommends **k = 2 factors**.
## EFA (Promax rotation)
- Variance explained per factor (%): [np.float64(42.6), np.float64(37.1)]
- Cumulative variance (%): [np.float64(42.6), np.float64(79.7)]
## CFA model comparison
| Model | χ² | df | CFI | TLI | RMSEA | AIC | BIC |
|---|---|---|---|---|---|---|---|
| M1: 1-factor (g) | 2027.8 | 275 | 0.462 | 0.413 | 0.321 | 36 | 143 |
| M2: 7-factor (declared categories) | 884.1 | 254 | 0.807 | 0.772 | 0.200 | 114 | 266 |
| M3: Bifactor (g + 7 specific) | 946.7 | 251 | 0.787 | 0.745 | 0.211 | 118 | 277 |

## Headline interpretation
(Auto-generated; review and rewrite for paper.)
**No CFA model met conventional good-fit criteria (CFI ≥ .95, RMSEA ≤ .06).** This is itself a finding: the declared HELMET category structure may not adequately represent the underlying covariance structure of long-context performance.
