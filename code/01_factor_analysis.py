"""HELMET sub-task factor structure: parallel analysis, EFA, CFA model comparison.

Output:
  figures/parallel_analysis.png
  figures/efa_loadings_heatmap.png
  figures/cfa_model_comparison.png
  notes/01_factor_analysis_results.md
  data/efa_loadings.csv
  data/cfa_fit_indices.csv

Models compared via CFA:
  M1: 1-factor (g)
  M2: 7-factor (the declared HELMET categories, correlated)
  M3: Bifactor (g + 7 specific group factors, all uncorrelated)
"""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

# scikit-learn ≥ 1.6 renamed force_all_finite → ensure_all_finite. factor_analyzer
# 0.5.1 still uses the old name. Patch a thin shim so the call path works.
import sklearn.utils.validation as _skv
_orig_check_array = _skv.check_array
def _check_array_compat(*args, **kwargs):
    if "force_all_finite" in kwargs and "ensure_all_finite" not in kwargs:
        kwargs["ensure_all_finite"] = kwargs.pop("force_all_finite")
    return _orig_check_array(*args, **kwargs)
_skv.check_array = _check_array_compat
import sklearn.utils
sklearn.utils.check_array = _check_array_compat

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from factor_analyzer import FactorAnalyzer
from factor_analyzer.factor_analyzer import calculate_kmo, calculate_bartlett_sphericity
import semopy

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG = ROOT / "figures"
NOTES = ROOT / "notes"


# ── Data prep ────────────────────────────────────────────────────────────────


def load_helmet() -> pd.DataFrame:
    df = pd.read_csv(DATA / "helmet_clean.csv")
    df = df[df["Input length (L)"] == 131072].copy()  # 128K subset (largest coverage)
    task_cols = [c for c in df.columns if "__" in c and not c.startswith("Category averages")]
    for c in task_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=task_cols, thresh=20).reset_index(drop=True)
    return df, task_cols


def short_label(c: str) -> str:
    cat, task = c.split("__")
    cmap = {
        "Recall": "Rec",
        "Retrieval-augmented generation (RAG)": "RAG",
        "Generation with citation (Cite)": "Cite",
        "Passage Re-ranking": "ReR",
        "In-context learning (ICL)": "ICL",
        "Long-document QA": "LQA",
        "Summarization": "Sum",
    }
    # Sanitize for semopy: only word chars + underscore (no hyphens, no spaces)
    clean = task[:18].replace(" ", "_").replace("-", "_")
    return f"{cmap.get(cat, cat[:3])}_{clean}"


def category(c: str) -> str:
    cat, _ = c.split("__")
    cmap = {
        "Recall": "Rec",
        "Retrieval-augmented generation (RAG)": "RAG",
        "Generation with citation (Cite)": "Cite",
        "Passage Re-ranking": "ReR",
        "In-context learning (ICL)": "ICL",
        "Long-document QA": "LQA",
        "Summarization": "Sum",
    }
    return cmap.get(cat, cat[:3])


# ── Adequacy: KMO + Bartlett ─────────────────────────────────────────────────


def factorability(X: pd.DataFrame) -> dict:
    chi2, p = calculate_bartlett_sphericity(X)
    kmo_per_var, kmo_overall = calculate_kmo(X)
    return {
        "bartlett_chi2": chi2,
        "bartlett_p": p,
        "kmo_overall": kmo_overall,
        "kmo_per_var": dict(zip(X.columns, kmo_per_var)),
    }


# ── Parallel analysis (Horn's method) ────────────────────────────────────────


def parallel_analysis(X: pd.DataFrame, n_iter: int = 1000, percentile: int = 95,
                       random_state: int = 42) -> tuple[np.ndarray, np.ndarray, int]:
    """Returns (real_eigenvalues, simulated_percentile_eigenvalues, suggested_n_factors)."""
    n_obs, n_var = X.shape
    rng = np.random.default_rng(random_state)

    # Real data eigenvalues
    fa = FactorAnalyzer(n_factors=n_var, rotation=None)
    fa.fit(X)
    real_eig = fa.get_eigenvalues()[0]  # original eigenvalues

    # Simulated random-data eigenvalues
    sim = np.zeros((n_iter, n_var))
    for i in range(n_iter):
        rand = rng.standard_normal((n_obs, n_var))
        fa_r = FactorAnalyzer(n_factors=n_var, rotation=None)
        fa_r.fit(pd.DataFrame(rand, columns=X.columns))
        sim[i] = fa_r.get_eigenvalues()[0]
    sim_pct = np.percentile(sim, percentile, axis=0)

    n_factors_pa = int(np.sum(real_eig > sim_pct))
    return real_eig, sim_pct, n_factors_pa


# ── CFA helpers ──────────────────────────────────────────────────────────────


def cfa_one_factor(X: pd.DataFrame) -> str:
    items = X.columns.tolist()
    return "g =~ " + " + ".join(items)


def cfa_seven_factor(X: pd.DataFrame, item_to_cat: dict) -> str:
    """Each item loads on its declared category; categories may correlate."""
    cats: dict[str, list[str]] = {}
    for item, cat in item_to_cat.items():
        cats.setdefault(cat, []).append(item)
    lines = [f"{cat} =~ " + " + ".join(items) for cat, items in cats.items() if len(items) >= 1]
    return "\n".join(lines)


def cfa_bifactor(X: pd.DataFrame, item_to_cat: dict) -> str:
    """g loads on every item PLUS each category loads on its items.
    All factors set uncorrelated for identifiability."""
    items = X.columns.tolist()
    lines = ["g =~ " + " + ".join(items)]
    cats: dict[str, list[str]] = {}
    for item, cat in item_to_cat.items():
        cats.setdefault(cat, []).append(item)
    for cat, its in cats.items():
        if len(its) >= 2:  # bifactor specific factor needs ≥2 indicators
            lines.append(f"{cat} =~ " + " + ".join(its))
    # Force orthogonality
    cat_names = [c for c, its in cats.items() if len(its) >= 2]
    for i, c1 in enumerate(["g"] + cat_names):
        for c2 in (["g"] + cat_names)[i+1:]:
            lines.append(f"{c1} ~~ 0*{c2}")
    return "\n".join(lines)


def fit_cfa(model_desc: str, X: pd.DataFrame, label: str) -> dict:
    try:
        m = semopy.Model(model_desc)
        m.fit(X)
        stats = semopy.calc_stats(m)
        s = stats.iloc[0].to_dict()
        return {"model": label, "ok": True, **{k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in s.items()}}
    except Exception as exc:
        return {"model": label, "ok": False, "error": str(exc)}


# ── Main pipeline ────────────────────────────────────────────────────────────


def main() -> None:
    df, task_cols = load_helmet()
    X = df[task_cols].copy()
    X.columns = [short_label(c) for c in X.columns]
    item_to_cat = {short_label(c): category(c) for c in task_cols}

    print(f"Working matrix: {X.shape[0]} models × {X.shape[1]} sub-tasks")
    print(f"Categories: {sorted(set(item_to_cat.values()))}")
    print()

    # ── Adequacy
    print("=" * 60)
    print("FACTORABILITY")
    print("=" * 60)
    fact = factorability(X)
    print(f"Bartlett's chi²: {fact['bartlett_chi2']:.1f}, p = {fact['bartlett_p']:.2e}")
    print(f"KMO overall:     {fact['kmo_overall']:.3f}  (>.6 acceptable, >.8 good)")
    print()

    # ── Parallel analysis
    print("=" * 60)
    print("PARALLEL ANALYSIS (Horn 1965)")
    print("=" * 60)
    real_eig, sim_eig, n_pa = parallel_analysis(X)
    print(f"Suggested number of factors: {n_pa}")
    print(f"First 10 real eigenvalues:      {np.round(real_eig[:10], 2)}")
    print(f"First 10 simulated 95th %ile:   {np.round(sim_eig[:10], 2)}")
    print()

    # ── EFA at recommended k
    print("=" * 60)
    print(f"EFA: k = {n_pa} factors, Promax rotation")
    print("=" * 60)
    fa = FactorAnalyzer(n_factors=n_pa, rotation="promax")
    fa.fit(X)
    loadings = pd.DataFrame(fa.loadings_, index=X.columns,
                            columns=[f"F{i+1}" for i in range(n_pa)])
    var, prop, cum = fa.get_factor_variance()
    print(f"Variance explained per factor (%): {np.round(prop * 100, 1)}")
    print(f"Cumulative (%):                    {np.round(cum * 100, 1)}")
    print()
    loadings.to_csv(DATA / "efa_loadings.csv")

    # ── CFA model comparison
    print("=" * 60)
    print("CFA MODEL COMPARISON")
    print("=" * 60)

    # Fill remaining NaNs with item-mean for CFA (semopy needs complete data)
    Xc = X.fillna(X.mean())

    cfa_results = []
    for desc, label in [
        (cfa_one_factor(Xc), "M1: 1-factor (g)"),
        (cfa_seven_factor(Xc, item_to_cat), "M2: 7-factor (declared categories)"),
        (cfa_bifactor(Xc, item_to_cat), "M3: Bifactor (g + 7 specific)"),
    ]:
        r = fit_cfa(desc, Xc, label)
        cfa_results.append(r)
        if r.get("ok"):
            cfi = r.get("CFI", float("nan"))
            tli = r.get("TLI", float("nan"))
            rmsea = r.get("RMSEA", float("nan"))
            aic = r.get("AIC", float("nan"))
            bic = r.get("BIC", float("nan"))
            chi2 = r.get("chi2", float("nan"))
            df_ = r.get("DoF", float("nan"))
            print(f"  {label}")
            print(f"    chi² = {chi2:.1f}  df = {df_}  CFI = {cfi:.3f}  TLI = {tli:.3f}  RMSEA = {rmsea:.3f}")
            print(f"    AIC = {aic:.0f}  BIC = {bic:.0f}")
        else:
            print(f"  {label}: FAILED — {r.get('error', 'unknown')}")
    cfa_df = pd.DataFrame(cfa_results)
    cfa_df.to_csv(DATA / "cfa_fit_indices.csv", index=False)
    print()

    # ── Figures
    print("=" * 60)
    print("FIGURES")
    print("=" * 60)

    # Parallel analysis scree plot
    fig, ax = plt.subplots(figsize=(8, 5))
    k = min(15, len(real_eig))
    xs = np.arange(1, k + 1)
    ax.plot(xs, real_eig[:k], "o-", color="#d62728", label="Observed eigenvalues", linewidth=2, markersize=7)
    ax.plot(xs, sim_eig[:k], "s--", color="#7f7f7f", label="95th-%ile of random data", linewidth=1.5, markersize=5)
    ax.axhline(1.0, color="#aaaaaa", linestyle=":", linewidth=0.8, label="Kaiser criterion (eig > 1)")
    ax.axvline(n_pa + 0.5, color="#1f77b4", linestyle=":", linewidth=1, label=f"PA cutoff: k = {n_pa}")
    ax.set_xlabel("Factor number")
    ax.set_ylabel("Eigenvalue")
    ax.set_title(f"Parallel Analysis on {X.shape[0]} LLMs × {X.shape[1]} HELMET sub-tasks\n"
                 f"Horn's method recommends k = {n_pa} factors")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG / "parallel_analysis.png", dpi=160, bbox_inches="tight")
    plt.close()
    print(f"  → {FIG / 'parallel_analysis.png'}")

    # EFA loadings heatmap
    cat_order = ["Rec", "RAG", "Cite", "ReR", "ICL", "LQA", "Sum"]
    loadings_sorted = loadings.copy()
    loadings_sorted["__cat"] = [item_to_cat[i] for i in loadings_sorted.index]
    loadings_sorted = loadings_sorted.sort_values("__cat", key=lambda s: s.map({c: i for i, c in enumerate(cat_order)}))
    cats_seq = loadings_sorted["__cat"].tolist()
    loadings_sorted = loadings_sorted.drop(columns="__cat")

    fig, ax = plt.subplots(figsize=(1.5 + n_pa, 0.4 * len(loadings_sorted) + 1))
    sns.heatmap(loadings_sorted, ax=ax, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                annot=True, fmt=".2f", annot_kws={"size": 7}, cbar_kws={"label": "Loading"})
    # Draw category boundaries
    prev = None
    for i, c in enumerate(cats_seq):
        if prev is not None and c != prev:
            ax.axhline(i, color="black", linewidth=1.2)
        prev = c
    ax.set_title(f"EFA factor loadings (Promax rotation, k = {n_pa})")
    plt.tight_layout()
    plt.savefig(FIG / "efa_loadings_heatmap.png", dpi=160, bbox_inches="tight")
    plt.close()
    print(f"  → {FIG / 'efa_loadings_heatmap.png'}")

    # CFA fit comparison bar chart
    valid = [r for r in cfa_results if r.get("ok")]
    if valid:
        labels = [r["model"] for r in valid]
        cfis = [r.get("CFI", np.nan) for r in valid]
        rmseas = [r.get("RMSEA", np.nan) for r in valid]
        bics = [r.get("BIC", np.nan) for r in valid]
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
        for ax, vals, name, ref, ref_label in [
            (axes[0], cfis, "CFI", 0.95, "good fit ≥ 0.95"),
            (axes[1], rmseas, "RMSEA", 0.06, "good fit ≤ 0.06"),
            (axes[2], bics, "BIC", None, None),
        ]:
            colors = ["#1f77b4", "#ff7f0e", "#2ca02c"][:len(vals)]
            ax.bar(range(len(vals)), vals, color=colors)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([l.split(":")[0] for l in labels], rotation=0)
            ax.set_title(name)
            if ref is not None:
                ax.axhline(ref, color="grey", linestyle="--", linewidth=1)
                ax.text(len(vals) - 0.5, ref, f"  {ref_label}", va="center", fontsize=8, color="grey")
            for i, v in enumerate(vals):
                if not np.isnan(v):
                    ax.text(i, v, f"{v:.3f}" if name != "BIC" else f"{v:.0f}", ha="center", va="bottom", fontsize=9)
            ax.grid(True, alpha=0.3, axis="y")
        plt.suptitle(f"CFA model comparison ({Xc.shape[0]} models × {Xc.shape[1]} sub-tasks)", y=1.02)
        plt.tight_layout()
        plt.savefig(FIG / "cfa_model_comparison.png", dpi=160, bbox_inches="tight")
        plt.close()
        print(f"  → {FIG / 'cfa_model_comparison.png'}")

    # ── Notes
    NOTES.mkdir(exist_ok=True)
    md = []
    md.append("# 01: Factor Analysis Results — HELMET sub-tasks at 128K input length\n")
    md.append(f"**N = {X.shape[0]} models × {X.shape[1]} sub-tasks across 7 declared categories.**\n")
    md.append("## Factorability\n")
    md.append(f"- Bartlett's test of sphericity: χ² = {fact['bartlett_chi2']:.1f}, p = {fact['bartlett_p']:.2e}\n")
    md.append(f"- KMO measure of sampling adequacy (overall): **{fact['kmo_overall']:.3f}** (>.6 acceptable, >.8 good)\n")
    md.append("## Parallel analysis\n")
    md.append(f"- Horn's method (n_iter = 1000, 95th percentile) recommends **k = {n_pa} factors**.\n")
    md.append("## EFA (Promax rotation)\n")
    md.append(f"- Variance explained per factor (%): {list(np.round(prop * 100, 1))}\n")
    md.append(f"- Cumulative variance (%): {list(np.round(cum * 100, 1))}\n")
    md.append("## CFA model comparison\n")
    md.append("| Model | χ² | df | CFI | TLI | RMSEA | AIC | BIC |\n|---|---|---|---|---|---|---|---|\n")
    for r in cfa_results:
        if r.get("ok"):
            md.append(f"| {r['model']} | {r.get('chi2', float('nan')):.1f} | {int(r.get('DoF', 0))} | {r.get('CFI', float('nan')):.3f} | {r.get('TLI', float('nan')):.3f} | {r.get('RMSEA', float('nan')):.3f} | {r.get('AIC', float('nan')):.0f} | {r.get('BIC', float('nan')):.0f} |\n")
        else:
            md.append(f"| {r['model']} | (failed) | — | — | — | — | — | — |\n")
    md.append("\n## Headline interpretation\n")
    md.append("(Auto-generated; review and rewrite for paper.)\n")
    if any(r.get("ok") and r.get("CFI", 0) > 0.95 for r in cfa_results):
        md.append("At least one model fit well by conventional criteria.\n")
    else:
        md.append("**No CFA model met conventional good-fit criteria (CFI ≥ .95, RMSEA ≤ .06).** "
                 "This is itself a finding: the declared HELMET category structure may not adequately "
                 "represent the underlying covariance structure of long-context performance.\n")

    (NOTES / "01_factor_analysis_results.md").write_text("".join(md))
    print(f"  → {NOTES / '01_factor_analysis_results.md'}")
    print("\nDone.")


if __name__ == "__main__":
    main()
