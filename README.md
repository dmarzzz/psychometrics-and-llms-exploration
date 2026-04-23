# Long-Context Benchmark Psychometric Audit

A psychometric analysis of long-context LLM benchmarks (starting with HELMET), operationalizing construct-validity methods from the psychometrics literature.

Paper title: **"Long-Context AI Benchmarks Measure Three Skills, Not Seven — A Psychometric Audit of HELMET, RULER, and LongBench v2"**

## The paper

- **PDF**: `paper/main.pdf` (23 pages, ~3.9 MB)
- **LaTeX source**: `paper/main.tex`
- **BibTeX**: `paper/refs.bib`

Compile with:
```bash
cd paper && tectonic main.tex
```

## Headline findings

1. **Horn's parallel analysis** on 63 HELMET models × 25 sub-tasks indicates **k = 2 latent factors** at $N = 63$, not the 7 HELMET declares. At $N = 315$ (pooled across input lengths) a third factor emerges. KMO = .873, Bartlett $p \approx 0$.
2. **EFA cleanly separates the two factors**: **F1 — Retrieve & Extract** (Recall + RAG + ICL) and **F2 — Synthesize & Generate** (Citation + Re-ranking + Summarization). Cumulative variance 79.7%. Cronbach's $\alpha$: F1 = .97, F2 = .94.
3. **WLSMV CFA** (via R's `lavaan`) fully fits the 2-factor model: **CFI = .994, RMSEA = .048**, resolving the poor ML fit that was an artifact of bounded-score estimation.
4. **Flat scoring destroys the synthesis signal**. HELMET's overall average has no significant correlation with any reasoning-heavy benchmark (LongBench v2, MATH Lvl 5, MMLU-Pro, GPQA). F2 alone predicts all five ($r = .42$–$.71$, $n$ up to 48).
5. **Systematic ranking flips**, all on F2. Claude-3.5-Sonnet is the undervalued model in 4 of 5 top cases — its weaker retrieval suppresses its average, concealing clear synthesis strength.
6. **Context windows are inflated 6.9× on average** (claimed vs. RULER-effective), with InternLM2.5 claiming ~250× what it delivers.

## Extended nomological network (2026-04-17)

To test whether the F1/F2 split generalizes beyond long-context benchmarks, we matched our 63 HELMET models against four external reasoning/preference benchmarks:

| External benchmark | Matches $n$ | F1 $r$ [95% CI] | **F2 $r$ [95% CI]** | Overall $r$ [95% CI] |
|:---|---:|---:|---:|---:|
| MATH Lvl 5 | 48 | .19 (n.s.) | **.62 [.31, .80]** | .24 (n.s.) |
| MMLU-Pro | 48 | .20 (n.s.) | **.48 [.19, .69]** | .23 (n.s.) |
| GPQA | 48 | .26 (n.s.) | **.42 [.15, .65]** | .28 (n.s.) |
| Arena Elo (LMArena) | 23 | .45 [.21, .68] | **.56 [.38, .73]** | .51 [.30, .72] |

F2 dominates on every reasoning benchmark. F1 and the flat HELMET average do not.

## Reproducing the analysis

```bash
# One-time Python setup
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas matplotlib seaborn scipy scikit-learn pypdf \
            factor_analyzer semopy pingouin

# Run the full pipeline (outputs land in data/ and figures/)
python code/01_factor_analysis.py
python code/02_cfa_2factor_and_artifacts.py
python code/03_expanded_analyses.py
python code/04_mega_analyses.py
python code/05_100x.py
Rscript code/06_lavaan_cfa.R                       # WLSMV CFA fit
python code/07_extended_nomological.py             # MMLU-Pro/GPQA/MATH/Arena
```

## Repo structure

```
long-context-audit/
├── README.md                          (this file)
├── paper/
│   ├── main.tex                       (LaTeX source)
│   ├── main.pdf                       (compiled PDF)
│   ├── refs.bib
│   └── figures/
├── code/
│   ├── 01_factor_analysis.py          (parallel analysis + EFA + CFA)
│   ├── 02_cfa_2factor_and_artifacts.py
│   ├── 03_expanded_analyses.py
│   ├── 04_mega_analyses.py
│   ├── 05_100x.py
│   ├── 06_lavaan_cfa.R                (WLSMV CFA via lavaan)
│   └── 07_extended_nomological.py     (MMLU-Pro/GPQA/MATH/Arena)
├── data/
│   ├── raw/                           (scraped inputs)
│   ├── helmet_clean.csv               (63 × 25 cleaned matrix)
│   ├── model_scores_by_factor.csv
│   ├── extended_nomological.csv       (2026-04-17 extension)
│   └── [other intermediate CSVs]
├── figures/                           (all generated figures)
├── lean-formalization/                (Lean 4 / Mathlib side-experiment)
│   └── README.md                      (autoformalization demo)
├── notes/
│   ├── TOMORROW_PLAN.md
│   ├── STATUS_2026-04-17.md           (latest session status)
│   └── [analysis notes]
└── reviews/                           (agent-swarm peer review of v1)
```

## Companion experiment: formal verification of LLM math

`lean-formalization/` contains a small Lean 4 / Mathlib demo that makes the paper's Discussion-section epistemology concrete: three MATH-benchmark-style problems translated into Lean theorem statements, with machine-checked proofs. The trust boundary collapses from "trust the LLM" to "trust the theorem statement" (a short, inspectable artifact) plus Lean's tiny, audited kernel. See `lean-formalization/README.md`.

## Key references

- **Bean et al. (2025)** arXiv:2511.04703 — 445-benchmark construct-validity survey
- **HELMET** arXiv:2410.02694 — the audited benchmark (Yen et al., ICLR 2025)
- **Freiesleben (2026)** arXiv:2603.15121 — nomological networks for ML evaluation
- **Polo et al. (2024)** arXiv:2402.14992 — IRT precedent (tinyBenchmarks)
- **Hu & Bentler (1999)** — the .95/.06 CFA fit thresholds
