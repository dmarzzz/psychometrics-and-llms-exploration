# 05: 100x Analysis Suite

**Seed**: 20260416

## IRT Item Analysis
- Weak items (r_it < .30): 0
- Strong items (r_it > .70): 16
  - Rec_JSON_KV: r_it = 0.814
  - Rec_NIAH_MK_Needle: r_it = 0.854
  - Rec_NIAH_MK_UUID: r_it = 0.790
  - Rec_NIAH_MV: r_it = 0.900
  - RAG_NQ: r_it = 0.954
  - RAG_HotpotQA: r_it = 0.946
  - RAG_PopQA: r_it = 0.968
  - RAG_TriviaQA: r_it = 0.933
  - ReR_MSMARCO: r_it = 0.749
  - ICL_TREC_Fine: r_it = 0.754
  - ICL_BANKING77: r_it = 0.752
  - ICL_CLINIC150: r_it = 0.796
  - ICL_NLU: r_it = 0.780
  - LQA_NarrativeQA: r_it = 0.771
  - LQA_InfBench_QA: r_it = 0.849
  - LQA_InfBench_MC: r_it = 0.797

## PCA Biplot
- PC1: 61.3% variance
- PC2: 19.3% variance

## Regression (RULER prediction)
- Overall → RULER: R² = 0.532
- F1 alone → RULER: R² = 0.507
- F1 + F2 → RULER: R² = 0.532

## Regression (LongBench prediction)
- Overall → LB: R² = 0.041
- F1 alone → LB: R² = 0.090
- F1 + F2 → LB: R² = 0.203
