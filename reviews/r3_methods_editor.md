# Reviewer 3 — Methods Editor (Reproducibility Focus)

*Methods editor at Behavior Research Methods / Psychometrika. Detail-oriented, checks every number.*

### Summary

The manuscript reports a psychometric audit of the HELMET long-context benchmark (N = 63 LLMs, 25 sub-tasks, 128K condition), concluding that two factors are sufficient. The substantive question is interesting and the analytic toolkit (KMO, Bartlett, Horn parallel analysis, EFA with Promax, competing CFAs in semopy) is broadly appropriate. However, as a methods reviewer I cannot in good conscience recommend this paper in its present form: the reporting falls well short of replication standards. A reader handed the GitHub repository today could not reproduce Table 2 to three decimal places, and in several places could not reproduce the qualitative conclusion (k = 2) with confidence. The paper needs substantial methodological documentation before further evaluation.

### Reproducibility concerns (ranked by severity)

1. **No frozen data snapshot.** The source is a Google Sheet with no access date, maintainer, or version identifier. Sheets mutate. The repository must contain the raw CSV with a SHA-256 hash and an ISO-8601 access date in the README, plus a statement on whether other input-length conditions (8K, 32K, 64K) exist in the source and how 128K was isolated.
2. **No random seed for parallel analysis.** Horn's method resamples; with 1000 iterations and N = 63, the 95th-percentile eigenvalue is stable but not bit-identical across runs. A `numpy`/`random` seed must be reported and set in the script.
3. **Model selection criterion undocumented.** "63 unique LLMs" — selected how? All models in the sheet at access time? Filtered by completeness? The "dropna thresh=20" mentioned in notes but absent from the manuscript is exactly the kind of silent exclusion that breaks replication.
4. **Pre-processing pipeline absent from text.** NaN handling, rescaling of any sub-task to [0,1], treatment of tasks with different metric ranges (F1 vs. accuracy vs. SubEM) — none documented.
5. **CFA identification constraints unspecified.** Marker indicator vs. fixed factor variance? Which indicator was the reference for each latent? Without this, M3's CFI = .807 and RMSEA = .200 cannot be reproduced.
6. **semopy estimator and convergence criteria not stated.** Default ML? Robust ML? WLS? Maximum iterations? Tolerance? Optimizer (SLSQP vs. L-BFGS-B)? semopy 2.3.11 defaults are not stable across the version's history.
7. **Sub-task name mapping undocumented.** The 25 items must be tied to raw HELMET task identifiers in a supplementary table.
8. **Repository "[redacted]" is acceptable for blinding, but the deposit must include a commit hash, environment file (`requirements.txt` or `environment.yml` with pinned versions), and a single `make reproduce` entry point.

### Methods reporting gaps (ranked by severity)

1. **No multivariate normality check.** HELMET scores are bounded proportions; skew and floor/ceiling are likely. ML estimation is then inappropriate. Mardia's test or at minimum univariate skewness/kurtosis should be reported, and robust ML (MLR) or WLSMV used as a sensitivity analysis.
2. **Heywood cases mentioned, not diagnosed.** Which citation tasks load > 1.0? What are the communalities? Standardized vs. unstandardized loadings? A Heywood case is a diagnostic event, not a footnote.
3. **No reliability statistics.** Cronbach's α (and ideally McDonald's ω) for each of the seven declared HELMET categories and for the two derived factors is the minimum bar. Without it, the "two abilities" claim is unanchored.
4. **No confidence intervals or bootstrap.** With N = 63, every point estimate (loadings, fit indices, eigenvalues) needs a bootstrap CI. The Horn cutoff itself should be reported with its empirical sampling distribution.
5. **AIC/BIC removed from Table 2.** Standard for nested and non-nested model comparison; their omission appears selective and must be restored.
6. **No residual correlation matrix inspection.** Standardized residuals > |.10| flag local misfit and should be tabulated.
7. **No power / sensitivity analysis.** With N = 63 and 25 indicators, the variable-to-case ratio is 1:2.5, well below the conventional 1:5–1:10. MacCallum-style RMSEA power and a Monte Carlo sensitivity for the chosen models are required.
8. **Unsourced "billions of dollars" framing.** Either cite (e.g., Epoch AI compute estimates) or remove.

### Specific numerical claims that need verification

- KMO = .873 and Bartlett χ² = 2984: degrees of freedom (should be 25·24/2 = 300) not stated; verify.
- "79.7% variance" after Promax: pre- or post-rotation? Promax is oblique, so reporting requires the factor correlation matrix.
- M3 CFI = .807, RMSEA = .200: with RMSEA = .200 the model is not acceptable on any conventional cutoff (Hu & Bentler .06; even lenient .10). Calling M3 "best fit" needs reframing — "least bad" is more accurate, and 90% CI on RMSEA must be reported.
- Parallel analysis k = 2: report the actual observed vs. simulated eigenvalues for components 1–5.

### Requirements to meet journal methods standards

(a) Frozen CSV with hash and access date; (b) `requirements.txt` with pinned versions and a fixed seed; (c) explicit CFA model syntax for all five models in an appendix; (d) robust estimator sensitivity analysis; (e) reliability table; (f) bootstrap CIs (≥ 1000 resamples) for loadings and fit indices; (g) supplementary task-name mapping; (h) restored AIC/BIC; (i) residual matrix; (j) power analysis.

### Recommendation

**Major revision.** The substantive argument may well survive scrutiny, but the manuscript as submitted is not replicable and several inferential claims rest on unreported choices.

### One-line takeaway

A promising audit undermined by under-documented methods: fix the reporting and the paper becomes publishable; leave it as is and the irony of an unreplicable paper about benchmark quality writes itself.
