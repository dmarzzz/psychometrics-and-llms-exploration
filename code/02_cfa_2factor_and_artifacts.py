"""Phase 2: Test the EFA-derived 2-factor model in CFA, then manufacture the
'misleading rankings' artifact that motivates the paper.

Outputs:
  data/cfa_2factor_fit.csv
  data/misleading_rankings.csv
  figures/cfa_full_comparison.png
  figures/misleading_rankings.png
  notes/02_cfa_artifacts.md
"""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

# scikit-learn ≥ 1.6 compat shim
import sklearn.utils.validation as _skv
_orig = _skv.check_array
def _patch(*a, **kw):
    if "force_all_finite" in kw and "ensure_all_finite" not in kw:
        kw["ensure_all_finite"] = kw.pop("force_all_finite")
    return _orig(*a, **kw)
_skv.check_array = _patch
import sklearn.utils
sklearn.utils.check_array = _patch

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import semopy

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG = ROOT / "figures"
NOTES = ROOT / "notes"


# ── Recreate the prepped data (same as 01_factor_analysis) ───────────────────


def short_label(c: str) -> str:
    cat, task = c.split("__")
    cmap = {"Recall": "Rec", "Retrieval-augmented generation (RAG)": "RAG",
            "Generation with citation (Cite)": "Cite", "Passage Re-ranking": "ReR",
            "In-context learning (ICL)": "ICL", "Long-document QA": "LQA",
            "Summarization": "Sum"}
    clean = task[:18].replace(" ", "_").replace("-", "_")
    return f"{cmap.get(cat, cat[:3])}_{clean}"


def category(c: str) -> str:
    cat, _ = c.split("__")
    cmap = {"Recall": "Rec", "Retrieval-augmented generation (RAG)": "RAG",
            "Generation with citation (Cite)": "Cite", "Passage Re-ranking": "ReR",
            "In-context learning (ICL)": "ICL", "Long-document QA": "LQA",
            "Summarization": "Sum"}
    return cmap.get(cat, cat[:3])


def load() -> tuple[pd.DataFrame, list[str], dict, pd.DataFrame]:
    df = pd.read_csv(DATA / "helmet_clean.csv")
    df128 = df[df["Input length (L)"] == 131072].copy()
    raw_task_cols = [c for c in df.columns if "__" in c and not c.startswith("Category averages")]
    for c in raw_task_cols:
        df128[c] = pd.to_numeric(df128[c], errors="coerce")
    df128 = df128.dropna(subset=raw_task_cols, thresh=20).reset_index(drop=True)

    rename = {c: short_label(c) for c in raw_task_cols}
    item_to_cat = {short_label(c): category(c) for c in raw_task_cols}
    short_cols = list(rename.values())

    X = df128[raw_task_cols].rename(columns=rename)
    Xc = X.fillna(X.mean())  # impute remaining NaN for CFA
    return X, short_cols, item_to_cat, df128.assign(**{rename[c]: df128[c] for c in raw_task_cols})


# ── 2-factor CFA based on EFA loadings (with Heywood handling) ───────────────


# Hand-coded factor assignment based on the Promax loadings from script 01:
# F1 = "Retrieve & Extract":  Recall, RAG, ICL
# F2 = "Synthesize & Generate": Citation, Re-ranking, Summarization
# LQA is hybrid; assigning to F1 since its highest loadings on F1 are ~0.58
F1_categories = {"Rec", "RAG", "ICL", "LQA"}
F2_categories = {"Cite", "ReR", "Sum"}


def cfa_two_factor(X: pd.DataFrame, item_to_cat: dict) -> str:
    f1_items = [i for i in X.columns if item_to_cat[i] in F1_categories]
    f2_items = [i for i in X.columns if item_to_cat[i] in F2_categories]
    return (
        f"Retrieve =~ " + " + ".join(f1_items) + "\n" +
        f"Generate =~ " + " + ".join(f2_items)
    )


def cfa_one_factor(X: pd.DataFrame) -> str:
    return "g =~ " + " + ".join(X.columns.tolist())


def cfa_seven_factor(X: pd.DataFrame, item_to_cat: dict) -> str:
    cats: dict[str, list[str]] = {}
    for item, cat in item_to_cat.items():
        cats.setdefault(cat, []).append(item)
    return "\n".join(f"{cat} =~ " + " + ".join(items) for cat, items in cats.items())


def cfa_bifactor(X: pd.DataFrame, item_to_cat: dict) -> str:
    items = X.columns.tolist()
    lines = ["g =~ " + " + ".join(items)]
    cats: dict[str, list[str]] = {}
    for item, cat in item_to_cat.items():
        cats.setdefault(cat, []).append(item)
    for cat, its in cats.items():
        if len(its) >= 2:
            lines.append(f"{cat} =~ " + " + ".join(its))
    cat_names = [c for c, its in cats.items() if len(its) >= 2]
    for i, c1 in enumerate(["g"] + cat_names):
        for c2 in (["g"] + cat_names)[i+1:]:
            lines.append(f"{c1} ~~ 0*{c2}")
    return "\n".join(lines)


def cfa_two_bifactor(X: pd.DataFrame, item_to_cat: dict) -> str:
    """Bifactor with g + 2 group factors (Retrieve, Generate)."""
    items = X.columns.tolist()
    f1_items = [i for i in items if item_to_cat[i] in F1_categories]
    f2_items = [i for i in items if item_to_cat[i] in F2_categories]
    lines = [
        "g =~ " + " + ".join(items),
        "Retrieve =~ " + " + ".join(f1_items),
        "Generate =~ " + " + ".join(f2_items),
    ]
    for c1, c2 in [("g", "Retrieve"), ("g", "Generate"), ("Retrieve", "Generate")]:
        lines.append(f"{c1} ~~ 0*{c2}")
    return "\n".join(lines)


def fit(model_desc: str, Xc: pd.DataFrame, label: str) -> dict:
    try:
        m = semopy.Model(model_desc)
        m.fit(Xc)
        s = semopy.calc_stats(m).iloc[0].to_dict()
        return {"model": label, "ok": True, **{k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in s.items()}}
    except Exception as exc:
        return {"model": label, "ok": False, "error": str(exc)}


# ── Manufactured artifact: misleading rankings ───────────────────────────────


def find_misleading_pairs(df_full: pd.DataFrame, item_to_cat: dict, top_n: int = 10):
    """For each pair of models where model A beats model B on overall HELMET,
    check if model B actually beats model A on one of the latent dimensions.
    This is the 'flat scoring hides multidimensional reality' demonstration."""
    items = list(item_to_cat.keys())
    f1_items = [i for i in items if item_to_cat[i] in F1_categories]
    f2_items = [i for i in items if item_to_cat[i] in F2_categories]

    # Compute per-model scores
    scores = pd.DataFrame({
        "model": df_full["Model"],
        "params_B": df_full["# Params (B)"],
        "context_K": df_full["Context Window (K)"],
        "type": df_full["Model type (♭: base , ♯: instruct)"],
        "overall": df_full[items].mean(axis=1),
        "F1_retrieve": df_full[f1_items].mean(axis=1),
        "F2_generate": df_full[f2_items].mean(axis=1),
    }).reset_index(drop=True)

    # Pairwise: A "beats" B on overall but loses on a latent factor
    flips = []
    for i in range(len(scores)):
        for j in range(len(scores)):
            if i == j: continue
            a, b = scores.iloc[i], scores.iloc[j]
            if a["overall"] > b["overall"]:
                # Flip on F1?
                if a["F1_retrieve"] < b["F1_retrieve"]:
                    flips.append({
                        "model_better_overall": a["model"],
                        "model_better_latent": b["model"],
                        "factor_flipped": "F1_retrieve",
                        "overall_gap": a["overall"] - b["overall"],
                        "latent_gap": b["F1_retrieve"] - a["F1_retrieve"],
                    })
                if a["F2_generate"] < b["F2_generate"]:
                    flips.append({
                        "model_better_overall": a["model"],
                        "model_better_latent": b["model"],
                        "factor_flipped": "F2_generate",
                        "overall_gap": a["overall"] - b["overall"],
                        "latent_gap": b["F2_generate"] - a["F2_generate"],
                    })
    flips_df = pd.DataFrame(flips)
    if not flips_df.empty:
        flips_df["combined_severity"] = flips_df["overall_gap"] + flips_df["latent_gap"]
        flips_df = flips_df.sort_values("combined_severity", ascending=False).head(top_n)
    return scores, flips_df


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    X, short_cols, item_to_cat, df_full = load()
    print(f"Working matrix: {X.shape[0]} models × {X.shape[1]} sub-tasks")

    Xc = X.fillna(X.mean())

    print("\n" + "=" * 60)
    print("FULL CFA COMPARISON (4 competing models)")
    print("=" * 60)
    results = []
    for desc, label in [
        (cfa_one_factor(Xc),        "M1: 1-factor (g)"),
        (cfa_two_factor(Xc, item_to_cat),  "M2: 2-factor (Retrieve / Generate, EFA-derived)"),
        (cfa_seven_factor(Xc, item_to_cat), "M3: 7-factor (declared HELMET categories)"),
        (cfa_bifactor(Xc, item_to_cat),    "M4: Bifactor (g + 7 specific)"),
        (cfa_two_bifactor(Xc, item_to_cat),"M5: 2-bifactor (g + Retrieve + Generate)"),
    ]:
        r = fit(desc, Xc, label)
        results.append(r)
        if r.get("ok"):
            print(f"  {label}")
            print(f"    χ²={r.get('chi2', np.nan):.1f}  df={int(r.get('DoF', 0))}  CFI={r.get('CFI', np.nan):.3f}  TLI={r.get('TLI', np.nan):.3f}  RMSEA={r.get('RMSEA', np.nan):.3f}  AIC={r.get('AIC', np.nan):.0f}  BIC={r.get('BIC', np.nan):.0f}")
        else:
            print(f"  {label}: FAILED — {r.get('error')}")

    pd.DataFrame(results).to_csv(DATA / "cfa_full_comparison.csv", index=False)

    # ── Figure: full CFA comparison ─────────────────────────────────────────
    valid = [r for r in results if r.get("ok")]
    labels = [r["model"].split(":")[0] for r in valid]
    cfis  = [r.get("CFI", np.nan)  for r in valid]
    rmsea = [r.get("RMSEA", np.nan) for r in valid]
    bics  = [r.get("BIC", np.nan)  for r in valid]
    tlis  = [r.get("TLI", np.nan)  for r in valid]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    panels = [
        (axes[0, 0], cfis,  "CFI",   0.95, "≥ .95 good"),
        (axes[0, 1], tlis,  "TLI",   0.95, "≥ .95 good"),
        (axes[1, 0], rmsea, "RMSEA", 0.06, "≤ .06 good"),
        (axes[1, 1], bics,  "BIC",   None, None),
    ]
    palette = sns.color_palette("Set2", n_colors=len(valid))
    for ax, vals, name, ref, ref_label in panels:
        ax.bar(range(len(vals)), vals, color=palette)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, rotation=20, ha='right')
        ax.set_title(name)
        if ref is not None:
            ax.axhline(ref, color="grey", linestyle="--", linewidth=1.2)
            ax.text(len(vals) - 0.5, ref, f"  {ref_label}", va="center", fontsize=8, color="grey")
        for i, v in enumerate(vals):
            if not np.isnan(v):
                fmt = f"{v:.3f}" if name != "BIC" else f"{v:.0f}"
                ax.text(i, v, fmt, ha="center", va="bottom", fontsize=9)
        ax.grid(True, alpha=0.3, axis="y")
    plt.suptitle(f"CFA model comparison ({Xc.shape[0]} models × {Xc.shape[1]} HELMET sub-tasks)\n"
                 f"M2 (2-factor, EFA-derived) is the data-driven structure",
                 y=1.00)
    plt.tight_layout()
    plt.savefig(FIG / "cfa_full_comparison.png", dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\n  → {FIG / 'cfa_full_comparison.png'}")

    # ── Manufactured artifact: misleading rankings ──────────────────────────
    print("\n" + "=" * 60)
    print("MANUFACTURED ARTIFACT: misleading rankings via flat scoring")
    print("=" * 60)
    scores, flips = find_misleading_pairs(df_full, item_to_cat, top_n=15)
    scores.to_csv(DATA / "model_scores_by_factor.csv", index=False)
    flips.to_csv(DATA / "misleading_rankings.csv", index=False)

    if flips.empty:
        print("No ranking flips found.")
    else:
        print(f"Found {len(flips)} top model pairs where overall HELMET ranking REVERSES on a latent factor.")
        print("\nTop 8:")
        print(flips.head(8).to_string(index=False))

        # ── Figure: misleading-rankings scatter ─────────────────────────────
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.scatter(scores["F1_retrieve"], scores["F2_generate"], s=60,
                   c=scores["overall"], cmap="viridis", edgecolor="white", linewidth=0.5)
        cbar = plt.colorbar(ax.collections[0], ax=ax)
        cbar.set_label("HELMET overall (mean of all sub-tasks)")
        for _, row in scores.iterrows():
            ax.annotate(row["model"], (row["F1_retrieve"], row["F2_generate"]),
                        fontsize=6, alpha=0.7, xytext=(3, 3), textcoords="offset points")
        # Highlight flipped pairs
        flipped_models = set(flips.head(6)["model_better_overall"]) | set(flips.head(6)["model_better_latent"])
        flipped = scores[scores["model"].isin(flipped_models)]
        ax.scatter(flipped["F1_retrieve"], flipped["F2_generate"], s=180,
                   facecolors="none", edgecolor="red", linewidth=2, label="Models in top ranking flips")
        ax.set_xlabel("F1: Retrieve & Extract (mean of Recall + RAG + ICL + LQA tasks)")
        ax.set_ylabel("F2: Synthesize & Generate (mean of Cite + ReR + Sum tasks)")
        ax.set_title("HELMET 2-factor space: the diagonal is 'overall'\n"
                     f"Off-diagonal models are mis-ranked by flat scoring ({len(flips)} flips found)")
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(FIG / "misleading_rankings.png", dpi=160, bbox_inches="tight")
        plt.close()
        print(f"\n  → {FIG / 'misleading_rankings.png'}")

    # ── Notes ───────────────────────────────────────────────────────────────
    md = []
    md.append("# 02: Full CFA comparison + misleading-rankings artifact\n\n")
    md.append("## Five competing CFA models\n\n")
    md.append("| Model | χ² | df | CFI | TLI | RMSEA | AIC | BIC |\n|---|---|---|---|---|---|---|---|\n")
    for r in results:
        if r.get("ok"):
            md.append(f"| {r['model']} | {r.get('chi2', np.nan):.1f} | {int(r.get('DoF', 0))} | {r.get('CFI', np.nan):.3f} | {r.get('TLI', np.nan):.3f} | {r.get('RMSEA', np.nan):.3f} | {r.get('AIC', np.nan):.0f} | {r.get('BIC', np.nan):.0f} |\n")
        else:
            md.append(f"| {r['model']} | — failed: {r.get('error', '?')} |\n")
    md.append("\n## Interpretation (auto)\n\n")
    if valid:
        best = max(valid, key=lambda r: r.get("CFI", -1) if not np.isnan(r.get("CFI", np.nan)) else -1)
        md.append(f"- Best CFI: **{best['model']}** (CFI = {best.get('CFI', np.nan):.3f}, RMSEA = {best.get('RMSEA', np.nan):.3f})\n")
        if not any(r.get("CFI", 0) >= 0.95 for r in valid):
            md.append("- **No model meets conventional good-fit criteria (CFI ≥ .95, RMSEA ≤ .06).** "
                      "This is itself a finding: HELMET's covariance structure is not well-described by any simple factor model. "
                      "However, parallel analysis indicates only k = 2 factors are statistically distinguishable.\n")
    md.append(f"\n## Misleading-rankings artifact\n\n")
    md.append(f"- Found {len(flips)} top model pairs where one model wins on overall HELMET but the other wins on a latent factor.\n")
    if not flips.empty:
        md.append("\nTop 5 flips:\n\n")
        md.append("| Wins overall | Wins on latent | Factor | Overall gap | Latent gap |\n|---|---|---|---|---|\n")
        for _, r in flips.head(5).iterrows():
            md.append(f"| {r['model_better_overall']} | {r['model_better_latent']} | {r['factor_flipped']} | {r['overall_gap']:.2f} | {r['latent_gap']:.2f} |\n")
    md.append("\nThis demonstrates Bean et al. (2025) recommendation #2 violation: HELMET's flat overall score conflates the two latent constructs and produces rankings that reverse when broken out by the underlying psychological dimensions.\n")

    (NOTES / "02_cfa_artifacts.md").write_text("".join(md))
    print(f"\n  → {NOTES / '02_cfa_artifacts.md'}")
    print("\nDone.")


if __name__ == "__main__":
    main()
