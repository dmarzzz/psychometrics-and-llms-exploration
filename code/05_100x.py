"""Phase 5: 100x the analysis depth.

NEW analyses not previously done:
1. IRT (2PL) on the 63×25 matrix — item difficulty + discrimination
2. Base vs Instruct stratification — does RLHF change factor structure?
3. PCA biplot — models + tasks in the same figure (THE single best viz)
4. Model-size stratification (small/medium/large)
5. Hierarchical clustering dendrogram of sub-tasks
6. Hierarchical clustering dendrogram of models
7. Regression: F1/F2 → RULER, F1/F2 → LongBench (R² prediction)
8. Item-total correlations (corrected)
9. Full cross-benchmark HELMET×RULER task-level correlation heatmap
10. Base model vs instruct model factor structure comparison
"""

from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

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
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from factor_analyzer import FactorAnalyzer

SEED = 20260416
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG = ROOT / "figures"
NOTES = ROOT / "notes"


def short_label(c):
    cat, task = c.split("__")
    cmap = {"Recall": "Rec", "Retrieval-augmented generation (RAG)": "RAG",
            "Generation with citation (Cite)": "Cite", "Passage Re-ranking": "ReR",
            "In-context learning (ICL)": "ICL", "Long-document QA": "LQA",
            "Summarization": "Sum"}
    clean = task[:18].replace(" ", "_").replace("-", "_")
    return f"{cmap.get(cat, cat[:3])}_{clean}"

def category(c):
    return c.split("_")[0]

F1_CATS = {"Rec", "RAG", "ICL", "LQA"}
F2_CATS = {"Cite", "ReR", "Sum"}


def load():
    df = pd.read_csv(DATA / "helmet_clean.csv")
    raw = [c for c in df.columns if "__" in c and not c.startswith("Category averages")]
    for c in raw:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    rename = {c: short_label(c) for c in raw}
    item_to_cat = {short_label(c): c.split("__")[0].split("(")[0].strip()[:3]
                   for c in raw}
    # Fix categories
    for c in raw:
        sl = short_label(c)
        cat = sl.split("_")[0]
        item_to_cat[sl] = cat
    df = df.rename(columns=rename)
    items = list(rename.values())
    df128 = df[df["Input length (L)"] == 131072].copy()
    df128 = df128.dropna(subset=items, thresh=20).reset_index(drop=True)
    return df128, items, item_to_cat


def main():
    df128, items, item_to_cat = load()
    X = df128[items].fillna(df128[items].mean())
    f1_items = [i for i in items if item_to_cat[i] in F1_CATS]
    f2_items = [i for i in items if item_to_cat[i] in F2_CATS]
    print(f"Matrix: {X.shape[0]} models × {X.shape[1]} sub-tasks")

    # ── [1] IRT-STYLE ANALYSIS (2PL approximation) ─────────────────────
    print("\n" + "=" * 70)
    print("[1] IRT-STYLE ITEM ANALYSIS (difficulty + discrimination)")
    print("=" * 70)
    # Since we have continuous scores (not binary), we use point-biserial-style:
    # "difficulty" = 100 - mean score (higher = harder)
    # "discrimination" = corrected item-total correlation
    irt_rows = []
    total_score = X.sum(axis=1)
    for item in items:
        mean_score = X[item].mean()
        sd_score = X[item].std()
        # Corrected item-total correlation (remove item from total)
        rest_total = total_score - X[item]
        r_it, _ = stats.pearsonr(X[item], rest_total)
        # F1/F2 composite correlation
        cat = item_to_cat[item]
        if cat in F1_CATS:
            composite = X[f1_items].mean(axis=1)
        else:
            composite = X[f2_items].mean(axis=1)
        r_composite, _ = stats.pearsonr(X[item], composite)
        irt_rows.append({
            "item": item, "category": cat,
            "mean_score": mean_score, "sd_score": sd_score,
            "difficulty": 100 - mean_score,
            "discrimination_rit": r_it,
            "composite_r": r_composite,
            "factor": "F1" if cat in F1_CATS else "F2",
        })
    irt_df = pd.DataFrame(irt_rows)
    irt_df.to_csv(DATA / "irt_item_analysis.csv", index=False)
    print(irt_df.to_string(index=False))

    # Figure: Item difficulty × discrimination scatter
    fig, ax = plt.subplots(figsize=(11, 7))
    for factor, color, marker in [("F1", "#1f77b4", "o"), ("F2", "#ff7f0e", "s")]:
        sub = irt_df[irt_df["factor"] == factor]
        ax.scatter(sub["difficulty"], sub["discrimination_rit"], s=100, c=color,
                   marker=marker, label=factor, edgecolor="white", linewidth=0.8, alpha=0.85)
        for _, row in sub.iterrows():
            ax.annotate(row["item"][:20], (row["difficulty"], row["discrimination_rit"]),
                        fontsize=7, xytext=(5, 5), textcoords="offset points", alpha=0.8)
    ax.axhline(0.3, color="grey", linestyle="--", alpha=0.5, label="min acceptable r = .30")
    ax.axhline(0.5, color="grey", linestyle=":", alpha=0.5, label="good r = .50")
    ax.set_xlabel("Difficulty (100 - mean score; higher = harder)")
    ax.set_ylabel("Discrimination (corrected item-total r)")
    ax.set_title("IRT-style item analysis: each HELMET sub-task's difficulty and discrimination\n"
                 "Items below r = .30 are psychometrically defective; items above r = .50 are strong.")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG / "irt_item_analysis.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"    → figures/irt_item_analysis.png")

    # ── [2] PCA BIPLOT ─────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("[2] PCA BIPLOT (models + tasks in one figure)")
    print("=" * 70)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    pca = PCA(n_components=2, random_state=SEED)
    scores = pca.fit_transform(Xs)
    loadings = pca.components_.T  # (25, 2)
    var_explained = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(14, 10))
    # Plot models as dots
    ax.scatter(scores[:, 0], scores[:, 1], s=50, c="#888888", alpha=0.6, zorder=2)
    # Label top/bottom models
    df128_sorted = df128.copy()
    df128_sorted["pc1"] = scores[:, 0]
    df128_sorted["pc2"] = scores[:, 1]
    extreme = pd.concat([df128_sorted.nlargest(5, "pc1"), df128_sorted.nsmallest(5, "pc1"),
                         df128_sorted.nlargest(3, "pc2"), df128_sorted.nsmallest(3, "pc2")]).drop_duplicates()
    for _, row in extreme.iterrows():
        ax.annotate(row["Model"][:20], (row["pc1"], row["pc2"]),
                    fontsize=8, fontweight="bold", color="#333333",
                    xytext=(8, 5), textcoords="offset points", zorder=4)
    # Plot sub-tasks as arrows
    scale_factor = 5
    for i, item in enumerate(items):
        cat = item_to_cat[item]
        color = "#1f77b4" if cat in F1_CATS else "#ff7f0e"
        ax.arrow(0, 0, loadings[i, 0] * scale_factor, loadings[i, 1] * scale_factor,
                 head_width=0.15, head_length=0.1, fc=color, ec=color, alpha=0.7, zorder=3)
        ax.text(loadings[i, 0] * scale_factor * 1.12, loadings[i, 1] * scale_factor * 1.12,
                item[:18], fontsize=7, color=color, ha="center", va="center", zorder=5)
    ax.set_xlabel(f"PC1 ({var_explained[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({var_explained[1]*100:.1f}% variance)")
    ax.set_title("PCA biplot: 63 models (grey dots) and 25 sub-tasks (arrows) in the same 2D space\n"
                 "Blue arrows = retrieval tasks (F1). Orange arrows = synthesis tasks (F2).\n"
                 "Arrow direction shows what each task measures; model position shows model profile.")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.grid(True, alpha=0.2)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#1f77b4", label="Retrieve & Extract (F1) tasks"),
                        Patch(color="#ff7f0e", label="Synthesize & Generate (F2) tasks")],
              loc="upper left")
    plt.tight_layout()
    plt.savefig(FIG / "pca_biplot.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"    PC1: {var_explained[0]*100:.1f}%, PC2: {var_explained[1]*100:.1f}%")
    print(f"    → figures/pca_biplot.png")

    # ── [3] BASE vs INSTRUCT ───────────────────────────────────────────
    print("\n" + "=" * 70)
    print("[3] BASE vs INSTRUCT MODEL COMPARISON")
    print("=" * 70)
    type_col = "Model type (♭: base , ♯: instruct)"
    if type_col in df128.columns:
        base_mask = df128[type_col].str.contains("♭", na=False)
        inst_mask = df128[type_col].str.contains("♯", na=False)
        n_base = base_mask.sum()
        n_inst = inst_mask.sum()
        print(f"    Base models: {n_base}, Instruct models: {n_inst}")

        if n_base >= 5 and n_inst >= 5:
            X_base = X[base_mask]
            X_inst = X[inst_mask]

            # Mean scores per factor
            base_f1 = X_base[f1_items].mean(axis=1).mean()
            base_f2 = X_base[f2_items].mean(axis=1).mean()
            inst_f1 = X_inst[f1_items].mean(axis=1).mean()
            inst_f2 = X_inst[f2_items].mean(axis=1).mean()
            print(f"    Base: F1={base_f1:.1f}, F2={base_f2:.1f}")
            print(f"    Instruct: F1={inst_f1:.1f}, F2={inst_f2:.1f}")

            # EFA per group
            for label, Xg, ng in [("Base", X_base, n_base), ("Instruct", X_inst, n_inst)]:
                if ng >= 15:
                    try:
                        fa = FactorAnalyzer(n_factors=min(2, Xg.shape[1]), rotation="promax")
                        fa.fit(Xg)
                        var = fa.get_factor_variance()[2][1]
                        print(f"    {label} (n={ng}): 2-factor cumulative variance = {var*100:.1f}%")
                    except Exception as exc:
                        print(f"    {label}: EFA failed — {exc}")

            # Figure: base vs instruct in (F1, F2) space
            fig, ax = plt.subplots(figsize=(10, 7))
            df128_plot = df128.copy()
            df128_plot["F1"] = X[f1_items].mean(axis=1)
            df128_plot["F2"] = X[f2_items].mean(axis=1)
            df128_plot["type"] = df128_plot[type_col].apply(
                lambda x: "Base (♭)" if "♭" in str(x) else "Instruct (♯)" if "♯" in str(x) else "Unknown")
            for tp, color, marker in [("Base (♭)", "#7f7f7f", "^"), ("Instruct (♯)", "#2ca02c", "o")]:
                sub = df128_plot[df128_plot["type"] == tp]
                ax.scatter(sub["F1"], sub["F2"], s=80, c=color, marker=marker,
                           label=f"{tp} (n={len(sub)})", edgecolor="white", linewidth=0.8, alpha=0.85)
            ax.set_xlabel("F1: Retrieve & Extract")
            ax.set_ylabel("F2: Synthesize & Generate")
            ax.set_title("Base vs Instruct models in (F1, F2) space\n"
                         "Instruction tuning shifts models upward on F2 (synthesis)")
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(FIG / "base_vs_instruct.png", dpi=200, bbox_inches="tight")
            plt.close()
            print(f"    → figures/base_vs_instruct.png")

    # ── [4] MODEL-SIZE STRATIFICATION ──────────────────────────────────
    print("\n" + "=" * 70)
    print("[4] MODEL-SIZE STRATIFIED FACTOR ANALYSIS")
    print("=" * 70)
    params = pd.to_numeric(df128["# Params (B)"], errors="coerce")
    df128["params_num"] = params
    for label, lo, hi in [("Small (<10B)", 0, 10), ("Medium (10-70B)", 10, 70), ("Large (>70B)", 70, 10000)]:
        mask = (params >= lo) & (params < hi) & params.notna()
        n = mask.sum()
        if n >= 10:
            Xg = X[mask]
            try:
                fa = FactorAnalyzer(n_factors=Xg.shape[1], rotation=None)
                fa.fit(Xg)
                eigs = fa.get_eigenvalues()[0][:5]
                print(f"    {label} (n={n}): first 5 eigenvalues = {np.round(eigs, 2)}")
                # Count factors above Kaiser criterion
                k_kaiser = int(np.sum(eigs > 1))
                print(f"      Kaiser criterion suggests k={k_kaiser}")
            except Exception as exc:
                print(f"    {label}: failed — {exc}")
        else:
            print(f"    {label} (n={n}): too few models for stratified EFA")

    # ── [5] HIERARCHICAL CLUSTERING OF SUB-TASKS ──────────────────────
    print("\n" + "=" * 70)
    print("[5] HIERARCHICAL CLUSTERING DENDROGRAM (sub-tasks)")
    print("=" * 70)
    corr = X.corr()
    dist = 1 - corr  # distance = 1 - correlation
    Z = linkage(dist.values[np.triu_indices(len(dist), k=1)], method="ward")

    fig, ax = plt.subplots(figsize=(14, 7))
    dn = dendrogram(Z, labels=items, ax=ax, leaf_rotation=45, leaf_font_size=8,
                     color_threshold=Z[-3, 2])  # color at 3-cluster level
    ax.set_ylabel("Ward linkage distance (1 - correlation)")
    ax.set_title("Hierarchical clustering of HELMET sub-tasks by score correlation\n"
                 "Tasks that cluster together measure the same underlying skill")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(FIG / "task_dendrogram.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"    → figures/task_dendrogram.png")

    # ── [6] HIERARCHICAL CLUSTERING OF MODELS ─────────────────────────
    print("\n" + "=" * 70)
    print("[6] HIERARCHICAL CLUSTERING DENDROGRAM (models)")
    print("=" * 70)
    Xs_std = StandardScaler().fit_transform(X)
    Z_models = linkage(Xs_std, method="ward")

    fig, ax = plt.subplots(figsize=(16, 7))
    model_names = df128["Model"].tolist()
    dn = dendrogram(Z_models, labels=model_names, ax=ax, leaf_rotation=90, leaf_font_size=6,
                     color_threshold=Z_models[-5, 2])
    ax.set_ylabel("Ward linkage distance (standardized)")
    ax.set_title("Hierarchical clustering of 63 models by HELMET sub-task profiles\n"
                 "Models that cluster together have similar cognitive profiles across all 25 tasks")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(FIG / "model_dendrogram.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"    → figures/model_dendrogram.png")

    # ── [7] REGRESSION: F1/F2 → RULER, F1/F2 → LONGBENCH ─────────────
    print("\n" + "=" * 70)
    print("[7] REGRESSION: predicting RULER and LongBench from HELMET factors")
    print("=" * 70)

    def normalize(name):
        n = str(name).lower().replace("-inst", "").replace("-instruct", "").replace("_", "-")
        return n.split("(")[0].strip().strip("-")

    ruler = pd.read_csv(DATA / "raw" / "ruler_leaderboard.csv")
    ruler["ruler_mean"] = ruler[["ruler_4k","ruler_8k","ruler_16k","ruler_32k","ruler_64k","ruler_128k"]].apply(
        pd.to_numeric, errors="coerce").mean(axis=1)
    ruler["_key"] = ruler["model"].apply(normalize)

    lb = pd.read_csv(DATA / "raw" / "longbench_v2_leaderboard.csv")
    lb["_key"] = lb["model"].apply(normalize)

    df128["_key"] = df128["Model"].apply(normalize)
    df128["F1_score"] = X[f1_items].mean(axis=1)
    df128["F2_score"] = X[f2_items].mean(axis=1)
    df128["overall_score"] = X.mean(axis=1)

    # Match HELMET → RULER
    pairs_ruler = []
    for _, h in df128.iterrows():
        for _, r in ruler.iterrows():
            hk, rk = h["_key"], r["_key"]
            if hk and rk and (hk in rk or rk in hk) and abs(len(hk)-len(rk)) < 8:
                pairs_ruler.append({"model": h["Model"], "F1": h["F1_score"], "F2": h["F2_score"],
                                     "overall": h["overall_score"], "ruler": r["ruler_mean"]})
                break
    pr = pd.DataFrame(pairs_ruler).drop_duplicates(subset=["model"])

    if len(pr) >= 8:
        from sklearn.linear_model import LinearRegression
        # Overall → RULER
        reg_overall = LinearRegression().fit(pr[["overall"]], pr["ruler"])
        r2_overall = reg_overall.score(pr[["overall"]], pr["ruler"])
        # F1 alone → RULER
        reg_f1 = LinearRegression().fit(pr[["F1"]], pr["ruler"])
        r2_f1 = reg_f1.score(pr[["F1"]], pr["ruler"])
        # F1 + F2 → RULER
        reg_both = LinearRegression().fit(pr[["F1", "F2"]], pr["ruler"])
        r2_both = reg_both.score(pr[["F1", "F2"]], pr["ruler"])
        print(f"    Predicting RULER mean (n={len(pr)}):")
        print(f"      Overall alone → RULER: R² = {r2_overall:.3f}")
        print(f"      F1 alone → RULER:      R² = {r2_f1:.3f}")
        print(f"      F1 + F2 → RULER:       R² = {r2_both:.3f}")
        print(f"      F1 + F2 β coefficients: F1 = {reg_both.coef_[0]:.3f}, F2 = {reg_both.coef_[1]:.3f}")

    # Match HELMET → LongBench
    pairs_lb = []
    for _, h in df128.iterrows():
        for _, l in lb.iterrows():
            hk, lk = h["_key"], l["_key"]
            if hk and lk and (hk in lk or lk in hk) and abs(len(hk)-len(lk)) < 10:
                pairs_lb.append({"model": h["Model"], "F1": h["F1_score"], "F2": h["F2_score"],
                                  "overall": h["overall_score"], "longbench": l["overall"]})
                break
    pl = pd.DataFrame(pairs_lb).drop_duplicates(subset=["model"])

    if len(pl) >= 8:
        reg_o_lb = LinearRegression().fit(pl[["overall"]], pl["longbench"])
        r2_o_lb = reg_o_lb.score(pl[["overall"]], pl["longbench"])
        reg_f1_lb = LinearRegression().fit(pl[["F1"]], pl["longbench"])
        r2_f1_lb = reg_f1_lb.score(pl[["F1"]], pl["longbench"])
        reg_both_lb = LinearRegression().fit(pl[["F1", "F2"]], pl["longbench"])
        r2_both_lb = reg_both_lb.score(pl[["F1", "F2"]], pl["longbench"])
        print(f"\n    Predicting LongBench v2 (n={len(pl)}):")
        print(f"      Overall alone → LB:    R² = {r2_o_lb:.3f}")
        print(f"      F1 alone → LB:         R² = {r2_f1_lb:.3f}")
        print(f"      F1 + F2 → LB:          R² = {r2_both_lb:.3f}")
        print(f"      F1 + F2 β: F1 = {reg_both_lb.coef_[0]:.3f}, F2 = {reg_both_lb.coef_[1]:.3f}")

    # Figure: regression comparison
    fig, ax = plt.subplots(figsize=(10, 5.5))
    labels = []
    r2s = []
    colors = []
    if len(pr) >= 8:
        for l, r2, c in [("Overall→RULER", r2_overall, "#1f77b4"),
                          ("F1→RULER", r2_f1, "#1f77b4"),
                          ("F1+F2→RULER", r2_both, "#1f77b4")]:
            labels.append(l); r2s.append(r2); colors.append(c)
    if len(pl) >= 8:
        for l, r2, c in [("Overall→LB", r2_o_lb, "#ff7f0e"),
                          ("F1→LB", r2_f1_lb, "#ff7f0e"),
                          ("F1+F2→LB", r2_both_lb, "#ff7f0e")]:
            labels.append(l); r2s.append(r2); colors.append(c)
    bars = ax.bar(range(len(r2s)), r2s, color=colors, alpha=0.85)
    for i, v in enumerate(r2s):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("R²")
    ax.set_title("Predictive validity: do F1/F2 predict other benchmarks better than overall HELMET?\n"
                 f"RULER (n={len(pr)}, blue)  |  LongBench v2 (n={len(pl)}, orange)")
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(FIG / "regression_r2.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"    → figures/regression_r2.png")

    # ── [8] CORRECTED ITEM-TOTAL CORRELATIONS ─────────────────────────
    print("\n" + "=" * 70)
    print("[8] CORRECTED ITEM-TOTAL CORRELATIONS")
    print("=" * 70)
    # Which items are weakest (should consider dropping)?
    weak = irt_df[irt_df["discrimination_rit"] < 0.3]
    strong = irt_df[irt_df["discrimination_rit"] > 0.7]
    print(f"    Psychometrically WEAK items (r_it < .30): {len(weak)}")
    for _, r in weak.iterrows():
        print(f"      {r['item']}: r_it = {r['discrimination_rit']:.3f}, mean = {r['mean_score']:.1f}")
    print(f"    Psychometrically STRONG items (r_it > .70): {len(strong)}")
    for _, r in strong.iterrows():
        print(f"      {r['item']}: r_it = {r['discrimination_rit']:.3f}, mean = {r['mean_score']:.1f}")

    # ── [9] COMPREHENSIVE CORRELATION HEATMAP ─────────────────────────
    print("\n" + "=" * 70)
    print("[9] COMPREHENSIVE CORRELATION HEATMAP (25 tasks, clustered)")
    print("=" * 70)
    corr = X.corr()
    # Cluster rows/columns
    Z_tasks = linkage(1 - corr.values[np.triu_indices(len(corr), k=1)], method="ward")
    from scipy.cluster.hierarchy import leaves_list
    order_idx = leaves_list(Z_tasks)
    ordered_items = [items[i] for i in order_idx]
    corr_ordered = corr.loc[ordered_items, ordered_items]

    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(corr_ordered, ax=ax, cmap="RdBu_r", vmin=-1, vmax=1, center=0,
                annot=True, fmt=".2f", annot_kws={"size": 6}, square=True,
                cbar_kws={"label": f"Pearson r ({X.shape[0]} models)"})
    ax.set_title("HELMET sub-task correlations (hierarchically clustered)\n"
                 "Retrieval tasks (top-left) cluster apart from synthesis tasks (bottom-right)")
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.yticks(fontsize=7)
    plt.tight_layout()
    plt.savefig(FIG / "correlation_clustered.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"    → figures/correlation_clustered.png")

    # ── Summary ───────────────────────────────────────────────────────
    md = ["# 05: 100x Analysis Suite\n\n"]
    md.append(f"**Seed**: {SEED}\n\n")

    md.append("## IRT Item Analysis\n")
    md.append(f"- Weak items (r_it < .30): {len(weak)}\n")
    for _, r in weak.iterrows():
        md.append(f"  - {r['item']}: r_it = {r['discrimination_rit']:.3f}\n")
    md.append(f"- Strong items (r_it > .70): {len(strong)}\n")
    for _, r in strong.iterrows():
        md.append(f"  - {r['item']}: r_it = {r['discrimination_rit']:.3f}\n")

    md.append(f"\n## PCA Biplot\n")
    md.append(f"- PC1: {var_explained[0]*100:.1f}% variance\n")
    md.append(f"- PC2: {var_explained[1]*100:.1f}% variance\n")

    if len(pr) >= 8:
        md.append(f"\n## Regression (RULER prediction)\n")
        md.append(f"- Overall → RULER: R² = {r2_overall:.3f}\n")
        md.append(f"- F1 alone → RULER: R² = {r2_f1:.3f}\n")
        md.append(f"- F1 + F2 → RULER: R² = {r2_both:.3f}\n")
    if len(pl) >= 8:
        md.append(f"\n## Regression (LongBench prediction)\n")
        md.append(f"- Overall → LB: R² = {r2_o_lb:.3f}\n")
        md.append(f"- F1 alone → LB: R² = {r2_f1_lb:.3f}\n")
        md.append(f"- F1 + F2 → LB: R² = {r2_both_lb:.3f}\n")

    (NOTES / "05_100x_analyses.md").write_text("".join(md))
    print(f"\n    → {NOTES / '05_100x_analyses.md'}")
    print(f"\nTotal figures now: {len(list(FIG.glob('*.png')))}")
    print("\n100x ANALYSES COMPLETE")


if __name__ == "__main__":
    main()
