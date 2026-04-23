# 04: Mega-analyses — 12 additional analyses for paper v3

**Seed**: 20260416

## Data expansion
- HELMET: 63 models × 25 sub-tasks at 128K
- HELMET pooled (all input lengths): 315 observations
- RULER leaderboard: 44 models × 6 context lengths
- LongBench v2 leaderboard: 36 models × 5 sub-scores
- Matched triple (HELMET × RULER × LongBench): 2 models
- HELMET × RULER pairs: 13
- HELMET × LongBench pairs: 10

## Simulation validation (Schaeffer-style)
- Parallel analysis correctly recovers k from synthetic data with known structure
- Details: `data/simulation_validation.csv`

## Cross-benchmark correlations
- helmet_F1_x_ruler: **0.712**
- helmet_F2_x_ruler: **0.550**
- helmet_overall_x_ruler: **0.729**
- helmet_F1_x_longbench: **-0.352**
- helmet_F2_x_longbench: **0.333**
- helmet_overall_x_longbench: **-0.199**
- steiger_z_ruler: **0.800**
- steiger_p_ruler: **0.424**

## Kendall tau (information loss)
- τ(overall, F1) = **0.934** (F1 rank largely preserved)
- τ(overall, F2) = **0.684** (F2 rank diverges)
- τ(F1, F2) = **0.618** (F1/F2 ranks disagree)

## Context inflation
- Mean claimed length: 291091 tokens
- Mean effective length (RULER): 50545 tokens
- **Mean inflation ratio: 6.9×**

## Factor structure stability
- Tucker φ (pooled vs 128K), F1: **0.046**
- Tucker φ (pooled vs 128K), F2: **-0.071**

## Model archetypes (K-means k=4)
archetype
B: Retrieve-specialist    45
D: Weak on both           18

## Model family profiles
               n_models  mean_F1  mean_F2  mean_spec  mean_overall
family                                                            
Gemini                2    67.73    40.77       0.25         58.02
OpenAI                4    69.57    31.14       0.41         55.73
Gemma                 4    62.75     7.90       0.76         43.00
Claude                1    54.63    21.37       0.43         42.66
Other                 2    59.40     6.38       0.81         40.32
Phi                   4    49.21     6.54       0.75         33.85
Mistral/Jamba         9    44.87     4.05       0.83         30.17
Yi                    4    43.63     3.42       0.75         29.16
Llama                22    34.79     4.12       0.65         23.75
Qwen                 11    32.98     4.72       0.75         22.80
