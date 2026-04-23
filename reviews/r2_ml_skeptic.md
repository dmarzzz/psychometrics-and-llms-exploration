# Reviewer 2 — ML Benchmarks Skeptic

*Senior ML researcher, benchmark builder/critic. Cares about actionable upshots and novelty.*

### Summary of submission

The authors run Horn's parallel analysis and EFA/CFA on the 63-model × 7-category HELMET score matrix and conclude that HELMET measures two latent abilities ("Retrieve & Extract" vs "Synthesize & Generate") rather than seven. They show no CFA model passes conventional fit thresholds, surface a Jamba-vs-Gemini ranking flip, and frame the work as operationalizing recommendations 6 and 8 of Bean et al. (2025) on a benchmark family Bean et al. did not cover.

### Novelty concerns

The intellectual delta over Bean et al. is thin. Bean et al. already established, across 445 papers, that benchmarks routinely lack construct-validity justification; "here is one more benchmark with the same problem" is a worked example, not a contribution. The factor solution itself is exactly what any practitioner would sketch on a napkin: HELMET's Recall / RAG / ICL load on retrieval, Citation / Summarization / Re-ranking load on generation. RULER and the HELMET authors themselves have already argued that synthetic recall tasks measure "only a superficial form" of long-context ability — the two-factor result is a quantitative restatement of community folklore, not a discovery. Polo et al.'s tinyBenchmarks and Zhou et al.'s PSN-IRT both demonstrated latent-trait analyses of LLM benchmarks at greater scale; the present paper does less (one benchmark, classical FA instead of IRT) and claims more.

### Methodological critiques (from an ML perspective)

Single-benchmark scope is the central problem. Without RULER, LongBench, BABILong, or InfiniteBench, we cannot tell whether "two factors" is a property of long-context ability or a property of HELMET's particular task mix. Cross-benchmark convergent validity is the obvious experiment and its absence is conspicuous. The 63-model sample is also heterogeneous in a way that likely drives the result: floor-performing base models (Llama-2, early Mistral) inflate a generic "good model / bad model" first factor, and the second factor may evaporate on a frontier-only subset. No ablation on model tier, release year, or parameter scale is reported. The ranking-flip evidence is a single hand-picked pair with a 0.5-point overall gap — within run-to-run noise on most HELMET subtasks. A credible claim needs a systematic count of pairs where both the overall gap and the latent-dimension gap are substantively large and disagree in sign, ideally with bootstrap CIs on the latent scores.

### Practical utility concerns

Who acts on this paper? A model developer choosing between checkpoints already inspects per-category HELMET numbers; collapsing seven columns into two does not change that workflow and arguably loses information. A benchmark developer learns "your taxonomy is over-specified" but receives no replacement: there is no proposed scoring rubric, no validated subset a la tinyBenchmarks, no recommended reporting template, no code release implied for a "long-context profile" score. "Report both dimensions separately" is advice without an artifact. The "billion-dollar decisions" framing is rhetorical inflation — the causal chain from a HELMET cell to a procurement decision is long and mediated by many other signals, and the paper does not document a single real decision that would have flipped under the two-factor view. The Schaeffer "Mirage" template works when the artifact has clear downstream consequences (emergence claims drove training decisions); here the downstream consequence is unspecified.

### What's missing to make this publishable

(1) At least two additional long-context benchmarks analyzed with the same pipeline, and a convergent-validity analysis across them. (2) Subset ablations: frontier-only, post-2024-only, parameter-matched. (3) A systematic ranking-flip audit with effect sizes, not one anecdote. (4) A concrete deliverable — a proposed two-dimensional reporting card, a reduced-item subset with predictive validity against full HELMET, or an IRT-based tinyHELMET. (5) Direct engagement with HELMET's and RULER's own self-critiques, positioning the factor analysis as quantitative confirmation rather than novel discovery. (6) A clear statement of intended audience and the specific decision the paper changes for them.

### Recommendation

**Reject** (with encouragement to resubmit as a broader cross-benchmark study).

### One-line takeaway

A statistically competent confirmation of what long-context practitioners already suspected, applied to one benchmark, with no actionable artifact — interesting as a case study, not yet a contribution.
