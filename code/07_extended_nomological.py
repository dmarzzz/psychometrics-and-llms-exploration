"""Phase 7: Extended nomological network.

Adds MMLU-Pro, GPQA, MATH, and Arena Elo to the cross-benchmark correlation
network so the F2 (Synthesize & Generate) factor can be validated against
reasoning-heavy benchmarks — not just LongBench v2 (n=13).

Inputs:
  data/model_scores_by_factor.csv           63 x {F1, F2, overall}
  data/raw/external_benchmarks_20260417.csv 63 x {arena_elo, mmlu_pro, gpqa, math}

Outputs:
  data/extended_nomological.csv             Correlations table with 95% bootstrap CIs
  figures/extended_nomological_scatter.png  2x2 scatter: F2 vs each external benchmark
  figures/extended_nomological_heatmap.png  Correlation heatmap (F1, F2, overall) x (external)
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
FACTORS = ROOT / "data" / "model_scores_by_factor.csv"
EXTERNAL = ROOT / "data" / "raw" / "external_benchmarks_20260417.csv"
OUT_CSV = ROOT / "data" / "extended_nomological.csv"
FIG_SCATTER = ROOT / "figures" / "extended_nomological_scatter.png"
FIG_HEATMAP = ROOT / "figures" / "extended_nomological_heatmap.png"

RNG = np.random.default_rng(42)
N_BOOT = 10_000


def bootstrap_ci(x, y, method="pearson", n=N_BOOT, alpha=0.05):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    if len(x) < 4:
        return np.nan, np.nan, np.nan, len(x)
    if method == "pearson":
        r0 = stats.pearsonr(x, y).statistic
    else:
        r0 = stats.spearmanr(x, y).statistic
    rs = np.empty(n)
    idx = np.arange(len(x))
    for i in range(n):
        s = RNG.choice(idx, size=len(x), replace=True)
        xs, ys = x[s], y[s]
        if np.std(xs) == 0 or np.std(ys) == 0:
            rs[i] = 0.0
        else:
            if method == "pearson":
                rs[i] = stats.pearsonr(xs, ys).statistic
            else:
                rs[i] = stats.spearmanr(xs, ys).statistic
    lo, hi = np.nanpercentile(rs, [100*alpha/2, 100*(1-alpha/2)])
    return r0, lo, hi, int(mask.sum())


def main():
    factors = pd.read_csv(FACTORS)
    ext = pd.read_csv(EXTERNAL)
    # Align on model name
    merged = factors.merge(
        ext.rename(columns={"helmet_model_name": "model"}),
        on="model", how="left",
    )
    print(f"Merged: {len(merged)} models")
    for col in ["arena_elo", "mmlu_pro", "gpqa", "math"]:
        n = merged[col].notna().sum()
        print(f"  {col}: n={n}")

    factor_cols = ["F1_retrieve", "F2_generate", "overall"]
    ext_cols = ["arena_elo", "mmlu_pro", "gpqa", "math"]

    rows = []
    for fc in factor_cols:
        for ec in ext_cols:
            r_p, lo_p, hi_p, n = bootstrap_ci(merged[fc], merged[ec], "pearson")
            r_s, lo_s, hi_s, _ = bootstrap_ci(merged[fc], merged[ec], "spearman")
            rows.append({
                "factor": fc,
                "external": ec,
                "n": n,
                "pearson_r": r_p, "pearson_lo": lo_p, "pearson_hi": hi_p,
                "spearman_r": r_s, "spearman_lo": lo_s, "spearman_hi": hi_s,
            })
    tbl = pd.DataFrame(rows)
    tbl.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {OUT_CSV}")
    print(tbl.to_string(index=False,
          formatters={c: lambda v: f"{v:.3f}" if isinstance(v,float) else str(v)
                      for c in tbl.columns if tbl[c].dtype==float}))

    # Figure 1: 2x2 scatter of F2 vs each external benchmark
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    labels = {
        "arena_elo": "Arena Elo (LMArena)",
        "mmlu_pro": "MMLU-Pro",
        "gpqa": "GPQA",
        "math": "MATH (Level 5)",
    }
    for ax, ec in zip(axes.flat, ext_cols):
        d = merged[[ "F2_generate", ec ]].dropna()
        if len(d) < 3:
            ax.text(0.5, 0.5, f"n={len(d)}", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(labels[ec])
            continue
        ax.scatter(d[ec], d["F2_generate"], s=30, alpha=0.7, edgecolor="black", linewidth=0.4)
        r = stats.pearsonr(d[ec], d["F2_generate"]).statistic
        rs = stats.spearmanr(d[ec], d["F2_generate"]).statistic
        row = tbl[(tbl.factor=="F2_generate")&(tbl.external==ec)].iloc[0]
        ax.set_xlabel(labels[ec])
        ax.set_ylabel("F2 (Synthesize & Generate)")
        ax.set_title(
            f"{labels[ec]}: r={r:.2f} [{row.pearson_lo:.2f},{row.pearson_hi:.2f}], "
            f"ρ={rs:.2f}, n={len(d)}", fontsize=10
        )
        # Regression line
        m, b = np.polyfit(d[ec], d["F2_generate"], 1)
        xs = np.linspace(d[ec].min(), d[ec].max(), 20)
        ax.plot(xs, m*xs+b, "--", color="crimson", alpha=0.6, linewidth=1.2)
        ax.grid(alpha=0.3)
    fig.suptitle("Extended nomological network: F2 (Synthesize & Generate) vs external benchmarks",
                 fontsize=12, weight="bold")
    fig.tight_layout()
    fig.savefig(FIG_SCATTER, dpi=150, bbox_inches="tight")
    print(f"Wrote {FIG_SCATTER}")

    # Figure 2: Correlation heatmap — factor x external
    mat = np.full((len(factor_cols), len(ext_cols)), np.nan)
    ns = np.zeros_like(mat, dtype=int)
    for i, fc in enumerate(factor_cols):
        for j, ec in enumerate(ext_cols):
            row = tbl[(tbl.factor==fc)&(tbl.external==ec)].iloc[0]
            mat[i, j] = row.pearson_r
            ns[i, j] = row.n
    fig2, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(mat, vmin=-0.2, vmax=1.0, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(len(ext_cols)))
    ax.set_xticklabels([labels[c] for c in ext_cols], rotation=30, ha="right")
    ax.set_yticks(range(len(factor_cols)))
    ax.set_yticklabels(["F1 (Retrieve & Extract)", "F2 (Synthesize & Generate)", "HELMET overall"])
    for i in range(len(factor_cols)):
        for j in range(len(ext_cols)):
            ax.text(j, i, f"{mat[i,j]:.2f}\n(n={ns[i,j]})",
                    ha="center", va="center",
                    color="white" if abs(mat[i,j]) > 0.55 else "black",
                    fontsize=9)
    plt.colorbar(im, ax=ax, label="Pearson r")
    ax.set_title("HELMET factors vs external reasoning benchmarks (2026-04-17)")
    fig2.tight_layout()
    fig2.savefig(FIG_HEATMAP, dpi=150, bbox_inches="tight")
    print(f"Wrote {FIG_HEATMAP}")


if __name__ == "__main__":
    main()
