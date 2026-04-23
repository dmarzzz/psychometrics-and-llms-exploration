# Reviewer 1 — Grumpy Psychometrician

*Senior quantitative psychologist, 30 years in factor analysis and SEM.*

### Summary of submission

The authors apply parallel analysis, EFA (Promax), and CFA (semopy) to a 63 (models) × 25 (HELMET sub-task) matrix and conclude that HELMET measures two latent abilities ("Retrieve & Extract" vs. "Synthesize & Generate"), not the seven the benchmark advertises. They report KMO = .873, parallel analysis k = 2, 79.7% variance, and CFA fits ranging from CFI = .462 (1-factor) to CFI = .807 (7-factor declared) — none meeting Hu & Bentler (1999) thresholds. They argue flat aggregate scoring conceals dimensional rank reversals (Jamba vs. Gemini). The framing is "audit," the implication is that benchmark consumers are being misled.

The question is psychometrically important. The execution is not yet defensible.

### Major concerns

1. **N = 63 is disqualifying for the CFA you ran, full stop.** With 25 indicators and 7+ factors, your subjects-to-variables ratio is 2.5:1 against MacCallum, Widaman, Zhang & Hong's (1999) recommendation of 10:1 (or 4:1 only with communalities ≥ .70 and overdetermined factors). Your CFI/RMSEA point estimates have standard errors so wide they are essentially uninterpretable. **Fix required**: report bootstrap (≥2000 resamples) bias-corrected 95% CIs on every fit index and every loading; run a Bayesian CFA in blavaan or Stan with weakly informative priors on loadings and residual variances; provide a sensitivity analysis showing how conclusions change at N = 40, 50, 63. Without this the entire CFA section should be removed or labeled exploratory.

2. **Heywood cases are reported but not diagnosed.** Citation loadings > 1.0 under Promax are a red flag, not a footnote. Following Van Driel (1978) and Kolenikov & Bollen (2012), you must distinguish (a) sampling fluctuation (test by bootstrap — does the CI cover values < 1?), (b) empirical underidentification, (c) overextraction, and (d) negative residual variance from collinearity among Citation items. **Fix required**: report the residual variances and their SEs; rerun with Citation items combined into a parcel; rerun fixing the offending residual to a small positive value and report the impact; or drop them and justify.

3. **"No model fits" is not yet a finding — it may be analyst error.** The differential fit (CFI .462 → .807) tells us your model space is wrong, not that HELMET is broken. Plausible omitted causes: (i) correlated residuals among methodologically near-identical Recall variants; (ii) ordinal/bounded scores treated as continuous (Wirth & Edwards, 2007 — use WLSMV with polychoric correlations or a Bayesian categorical model); (iii) multivariate non-normality (report Mardia's coefficient and rerun with MLR/Satorra-Bentler); (iv) a higher-order structure you never specified. Until these are tested, your headline claim is unsupported.

4. **Severe observational confounding; the construct may be "model capability," not "long-context ability."** Your 63 models span 1B to 1T+ parameters, mixed RLHF, mixed native context windows. The two factors may simply reflect (capability × task-format-difficulty) rather than substantive long-context dimensions. **Fix required**: partial out a capability proxy (e.g., MMLU or Arena-Elo) before factoring; report the residualized factor structure; or run a multi-group CFA splitting by parameter-count tertile and test metric/scalar invariance.

5. **Parallel analysis: methodological gaps.** State the extraction method (PAF vs. ML vs. minres), the correlation type (Pearson on bounded scores is suspect), and whether you used the mean or 95th percentile of simulated eigenvalues — Crawford et al. (2010) show these can disagree by a factor. With p/N near 0.4, conventional PA can over- or under-extract; replicate with Revised PA (Green et al., 2012) and the empirical Kaiser criterion (Braeken & van Assen, 2017).

6. **Missing psychometric fundamentals.** No Cronbach's α or McDonald's ω per declared subscale. No average variance extracted, no composite reliability, no HTMT for discriminant validity (Henseler et al., 2015). No measurement invariance across input lengths — yet HELMET's whole point is length scaling. No DIF. No IRT despite bounded item scores. For a paper titled "audit," these omissions are conspicuous.

7. **Rotation sensitivity untested.** Promax with default κ = 4 is one of many defensible choices. Replicate with Geomin (Mplus default), Oblimin (δ = 0), and Varimax. Report a Tucker congruence matrix across rotations; if congruence < .85 for either factor, the "clean" two-factor story dissolves.

8. **The ranking-flip example is anecdotal.** A 0.5-point overall gap is within any plausible noise band; the 27.9-point synthesis gap may be real but the "flip" framing is misleading. **Fix required**: pre-register a threshold (e.g., overall gap ≥ 1 SD AND dimensional gap ≥ 1 SD in opposite directions), then report the count and proportion of model pairs satisfying it across the full 63 × 62 / 2 comparisons, with FDR correction.

### Minor concerns

1. KMO = .873 and Bartlett are necessary but trivially passed at this N; do not oversell.
2. semopy estimator and convergence diagnostics not reported.
3. No data/code availability statement visible; for an audit paper this is non-negotiable.
4. "79.7% variance" — is this from EFA communalities or PCA? Be explicit.
5. Bifactor models with N = 63 are essentially uninterpretable; consider removing M4–M5 rather than reporting them.

### Questions for authors

1. Why Pearson rather than polychoric/Spearman correlations on bounded HELMET scores?
2. What are the bootstrap 95% CIs on the M2 vs. M3 ΔCFI?
3. Did you check for influential models (Cook's D, leave-one-out factor stability)?
4. How does the two-factor solution change if you stratify by native context length?
5. Are the Citation Heywood cases driven by 2–3 specific models?

### Recommendation

**Major revision.** The question matters and the EFA-side observations are suggestive, but the CFA is structurally underpowered, the Heywood cases unresolved, the confounding unaddressed, and core psychometric tools are absent. Resubmission requires bootstrap CIs, polychoric/categorical re-estimation, capability-residualized factoring, rotation and PA-method sensitivity, reliability and invariance analyses, and a pre-registered ranking-flip metric.

### One-line takeaway for the editor

Important question, premature paper — the authors have an EFA worth publishing and a CFA that the data cannot support; send back for substantial methodological repair before any claim about HELMET's dimensionality stands.
