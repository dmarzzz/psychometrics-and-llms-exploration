# 03: Expanded analyses (all 5 peer-review themes)

**Seed**: 20260415
**Main matrix**: 63 models × 25 sub-tasks at 128K

## T1: Bootstrap CIs
- K=1 eigenvalue: **15.34** [95% CI 13.87–16.98]
- K=2 eigenvalue: **4.83** [95% CI 4.06–5.73]
- K=3 eigenvalue: **1.19** [95% CI 1.00–1.84] — CI straddles Horn cutoff of 2.08

## T2: Reliability coefficients
| Scale | n items | Cronbach's α | McDonald's ω |
|---|---|---|---|
| Cite | 6 | 0.933 | 0.972 |
| ICL | 5 | 0.971 | 0.976 |
| LQA | 3 | 0.861 | 0.880 |
| RAG | 4 | 0.968 | 0.989 |
| ReR | 1 | nan | nan |
| Rec | 4 | 0.952 | 0.952 |
| Sum | 2 | 0.846 | 0.935 |
| F1 (Retrieve+Extract) | 16 | 0.968 | 0.977 |
| F2 (Synthesize+Generate) | 9 | 0.939 | 0.966 |
| Total (all 25 items) | 25 | 0.962 | 0.973 |

## T3: Cross-benchmark (HELMET × RULER)
- Matched models: 18
- HELMET F1 (Retrieve) × RULER mean: **r = 0.741**
- HELMET F2 (Generate) × RULER mean: **r = 0.513**

## T4: Systematic ranking flips
- Threshold: overall gap > 5 AND latent gap > 10 (opposite direction)
- Total flips found: **7** out of 1953 pairs (0.36%)

## T5: Rotation sensitivity (Tucker congruence)
| Rotation pair | Factor | Tucker φ |
|---|---|---|
| promax ↔ varimax | F1 | 0.965 |
| promax ↔ varimax | F2 | 0.954 |
| oblimin ↔ promax | F1 | 0.988 |
| oblimin ↔ promax | F2 | 0.998 |
| oblimin ↔ varimax | F1 | 0.994 |
| oblimin ↔ varimax | F2 | 0.971 |

## Measurement invariance
| Input length | N models | CFI | TLI | RMSEA |
|---|---|---|---|---|
| 8192.0 | 63.0 | 0.670 | 0.638 | 0.195 |
| 16384.0 | 63.0 | 0.656 | 0.623 | 0.236 |
| 32768.0 | 63.0 | 0.614 | 0.577 | 0.245 |
| 65536.0 | 63.0 | 0.549 | 0.506 | 0.281 |
| 131072.0 | 63.0 | 0.638 | 0.604 | 0.263 |

## Leave-one-out stability
- F1 Tucker φ: mean 1.000, min 0.998
- F2 Tucker φ: mean 1.000, min 0.996
