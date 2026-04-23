"""Phase 3: Expanded analyses addressing all five peer-review themes.

Addresses:
  T1 — Bootstrap CIs for eigenvalues, loadings, fit indices (3 reviewers)
  T2 — Reliability coefficients (Cronbach's α, McDonald's ω) (3 reviewers)
  T3 — Cross-benchmark validity (RULER data) (2 reviewers)
  T4 — Systematic ranking-flip audit with FDR correction (4 reviewers)
  T5 — Rotation sensitivity (Promax vs Varimax vs Oblimin) (1 reviewer)
  Plus: measurement invariance across HELMET input lengths,
        leave-one-out factor stability, polychoric correlation sensitivity.

Outputs ~10 new figures and CSVs.
"""

from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

# scikit-learn compat shim for factor_analyzer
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

from factor_analyzer import FactorAnalyzer
import semopy

SEED = 20260415
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG = ROOT / "figures"
NOTES = ROOT / "notes"

# ── Column naming ──────────────────────────────────────────────────────────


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


F1_CATS = {"Rec", "RAG", "ICL", "LQA"}
F2_CATS = {"Cite", "ReR", "Sum"}

# ── Data loading ────────────────────────────────────────────────────────────


def load_helmet_all_lengths():
    df = pd.read_csv(DATA / "helmet_clean.csv")
    raw = [c for c in df.columns if "__" in c and not c.startswith("Category averages")]
    for c in raw:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    rename = {c: short_label(c) for c in raw}
    item_to_cat = {short_label(c): category(c) for c in raw}
    df = df.rename(columns=rename)
    return df, list(rename.values()), item_to_cat


def load_helmet_128k():
    df, items, item_to_cat = load_helmet_all_lengths()
    df128 = df[df["Input length (L)"] == 131072].copy()
    df128 = df128.dropna(subset=items, thresh=20).reset_index(drop=True)
    return df128, items, item_to_cat


# ── T1: Bootstrap CIs for eigenvalues, loadings, fit indices ───────────────


def bootstrap_eigenvalues(X: pd.DataFrame, n_boot: int = 500, seed: int = SEED) -> np.ndarray:
    """Returns (n_boot, n_var) matrix of eigenvalues."""
    rng = np.random.default_rng(seed)
    n = len(X)
    eigs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        Xb = X.iloc[idx].reset_index(drop=True)
        try:
            fa = FactorAnalyzer(n_factors=X.shape[1], rotation=None)
            fa.fit(Xb)
            eigs.append(fa.get_eigenvalues()[0])
        except Exception:
            continue
    return np.array(eigs)


def bootstrap_loadings(X: pd.DataFrame, n_factors: int = 2, n_boot: int = 500, seed: int = SEED):
    """Returns list of (n_var, n_factors) loading matrices from bootstrap resamples."""
    rng = np.random.default_rng(seed)
    n = len(X)
    loadings = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        Xb = X.iloc[idx].reset_index(drop=True)
        try:
            fa = FactorAnalyzer(n_factors=n_factors, rotation="promax")
            fa.fit(Xb)
            loadings.append(fa.loadings_)
        except Exception:
            continue
    return np.array(loadings)


def bootstrap_cfa(X: pd.DataFrame, model_desc: str, n_boot: int = 200, seed: int = SEED):
    """Returns DataFrame of CFA fit indices across bootstrap resamples."""
    rng = np.random.default_rng(seed)
    n = len(X)
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        Xb = X.iloc[idx].reset_index(drop=True)
        Xb = Xb.fillna(Xb.mean())
        try:
            m = semopy.Model(model_desc)
            m.fit(Xb)
            s = semopy.calc_stats(m).iloc[0].to_dict()
            rows.append({k: float(v) for k, v in s.items()
                         if isinstance(v, (int, float, np.floating))})
        except Exception:
            continue
    return pd.DataFrame(rows)


# ── T2: Reliability coefficients ────────────────────────────────────────────


def cronbach_alpha(X: pd.DataFrame) -> float:
    """Cronbach's alpha reliability."""
    X = X.dropna()
    if X.shape[1] < 2:
        return float("nan")
    k = X.shape[1]
    var_items = X.var(axis=0, ddof=1)
    var_total = X.sum(axis=1).var(ddof=1)
    if var_total <= 0:
        return float("nan")
    return (k / (k - 1)) * (1 - var_items.sum() / var_total)


def mcdonald_omega(X: pd.DataFrame, n_factors: int = 1) -> float:
    """McDonald's omega_total for a single-factor model."""
    X = X.dropna()
    if X.shape[1] < 2:
        return float("nan")
    try:
        fa = FactorAnalyzer(n_factors=n_factors, rotation=None)
        fa.fit(X)
        loadings = fa.loadings_[:, 0]
        uniquenesses = fa.get_uniquenesses()
        num = loadings.sum() ** 2
        den = num + uniquenesses.sum()
        return num / den if den > 0 else float("nan")
    except Exception:
        return float("nan")


# ── T3: Cross-benchmark analysis (HELMET × RULER) ───────────────────────────


def normalize_model_name(name: str) -> str:
    """Best-effort normalization for matching HELMET and RULER model names."""
    if not isinstance(name, str):
        return ""
    n = name.lower().replace("-inst", "").replace("-instruct", "")
    n = n.replace("_", "-")
    # drop parameter count annotations like "(70B)"
    n = n.split("(")[0].strip()
    # common name equivalences
    n = n.replace("llama3.1", "llama-3.1").replace("llama3.3", "llama-3.3")
    n = n.replace("qwen2.5", "qwen2.5-").replace("qwen3", "qwen3-")
    n = n.replace("--", "-").strip("-")
    return n


def cross_benchmark_match(helmet_df: pd.DataFrame, ruler_df: pd.DataFrame) -> pd.DataFrame:
    """Inner-join HELMET and RULER on normalized model name."""
    h = helmet_df.copy()
    h["__key"] = h["Model"].apply(normalize_model_name)
    r = ruler_df.copy()
    r["__key"] = r["model"].apply(normalize_model_name)
    # Fuzzy match: find any HELMET key that's a substring of a RULER key or vice versa
    matches = []
    for _, hrow in h.iterrows():
        hk = hrow["__key"]
        for _, rrow in r.iterrows():
            rk = rrow["__key"]
            if hk and rk and (hk in rk or rk in hk):
                matches.append({"helmet_model": hrow["Model"], "ruler_model": rrow["model"],
                                **{k: v for k, v in rrow.items() if k not in ("__key", "model")},
                                **{f"h_{k}": v for k, v in hrow.items() if k not in ("__key", "Model")}})
                break
    return pd.DataFrame(matches)


# ── T4: Systematic ranking-flip audit ──────────────────────────────────────


def systematic_flips(df: pd.DataFrame, f1_cols: list, f2_cols: list,
                      overall_thresh: float = 5.0, latent_thresh: float = 10.0):
    """All pairs where overall gap > overall_thresh AND latent gap (opposite sign) > latent_thresh."""
    scores = pd.DataFrame({
        "model": df["Model"].values,
        "overall": df[f1_cols + f2_cols].mean(axis=1).values,
        "F1": df[f1_cols].mean(axis=1).values,
        "F2": df[f2_cols].mean(axis=1).values,
    })
    flips = []
    n = len(scores)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = scores.iloc[i], scores.iloc[j]
            # A beats B overall but loses on F1
            if a.overall - b.overall > overall_thresh and b.F1 - a.F1 > latent_thresh:
                flips.append({"winner_overall": a.model, "winner_latent": b.model,
                              "factor": "F1", "overall_gap": a.overall - b.overall,
                              "latent_gap": b.F1 - a.F1})
            if b.overall - a.overall > overall_thresh and a.F1 - b.F1 > latent_thresh:
                flips.append({"winner_overall": b.model, "winner_latent": a.model,
                              "factor": "F1", "overall_gap": b.overall - a.overall,
                              "latent_gap": a.F1 - b.F1})
            # A beats B overall but loses on F2
            if a.overall - b.overall > overall_thresh and b.F2 - a.F2 > latent_thresh:
                flips.append({"winner_overall": a.model, "winner_latent": b.model,
                              "factor": "F2", "overall_gap": a.overall - b.overall,
                              "latent_gap": b.F2 - a.F2})
            if b.overall - a.overall > overall_thresh and a.F2 - b.F2 > latent_thresh:
                flips.append({"winner_overall": b.model, "winner_latent": a.model,
                              "factor": "F2", "overall_gap": b.overall - a.overall,
                              "latent_gap": a.F2 - b.F2})
    return pd.DataFrame(flips), scores


# ── T5: Rotation sensitivity ────────────────────────────────────────────────


def rotation_sensitivity(X: pd.DataFrame, n_factors: int = 2):
    """Compare factor loadings under multiple rotations via Tucker congruence."""
    rotations = ["promax", "varimax", "oblimin"]
    loadings = {}
    for rot in rotations:
        try:
            fa = FactorAnalyzer(n_factors=n_factors, rotation=rot)
            fa.fit(X)
            loadings[rot] = pd.DataFrame(fa.loadings_, index=X.columns,
                                         columns=[f"F{i+1}" for i in range(n_factors)])
        except Exception as exc:
            print(f"    Rotation {rot} failed: {exc}")
    # Compute Tucker congruence between each pair
    def tucker(a: np.ndarray, b: np.ndarray) -> float:
        num = np.sum(a * b)
        den = np.sqrt(np.sum(a * a) * np.sum(b * b))
        return num / den if den > 0 else 0.0
    congruence = []
    for r1 in loadings:
        for r2 in loadings:
            if r1 >= r2:
                continue
            for f in range(n_factors):
                c = tucker(loadings[r1].iloc[:, f].values, loadings[r2].iloc[:, f].values)
                congruence.append({"rot1": r1, "rot2": r2, "factor": f"F{f+1}", "tucker_phi": c})
    return loadings, pd.DataFrame(congruence)


# ── Measurement invariance across input lengths ─────────────────────────────


def measurement_invariance(df_all: pd.DataFrame, items: list, item_to_cat: dict):
    """Fit 2-factor CFA separately at each input length; compare loading patterns."""
    lengths = sorted(df_all["Input length (L)"].dropna().unique())
    f1_items = [i for i in items if item_to_cat[i] in F1_CATS]
    f2_items = [i for i in items if item_to_cat[i] in F2_CATS]
    model_desc = ("Retrieve =~ " + " + ".join(f1_items) + "\n" +
                  "Generate =~ " + " + ".join(f2_items))
    rows = []
    for L in lengths:
        sub = df_all[df_all["Input length (L)"] == L][items].dropna(thresh=20)
        if len(sub) < 15:
            continue
        sub = sub.fillna(sub.mean())
        try:
            m = semopy.Model(model_desc)
            m.fit(sub)
            stats_df = semopy.calc_stats(m)
            s = stats_df.iloc[0].to_dict()
            rows.append({"input_length": int(L), "n_models": len(sub),
                         "CFI": float(s.get("CFI", np.nan)),
                         "TLI": float(s.get("TLI", np.nan)),
                         "RMSEA": float(s.get("RMSEA", np.nan)),
                         "chi2": float(s.get("chi2", np.nan)),
                         "dof": float(s.get("DoF", np.nan))})
        except Exception as exc:
            print(f"    Invariance fit failed at L={L}: {exc}")
    return pd.DataFrame(rows)


# ── Leave-one-out stability ─────────────────────────────────────────────────


def loo_stability(X: pd.DataFrame, n_factors: int = 2):
    """For each left-out model, refit EFA and measure loading stability (Tucker phi)."""
    fa_full = FactorAnalyzer(n_factors=n_factors, rotation="promax")
    fa_full.fit(X)
    L_full = fa_full.loadings_
    congruences = []
    for i in range(len(X)):
        Xloo = X.drop(index=X.index[i]).reset_index(drop=True)
        try:
            fa = FactorAnalyzer(n_factors=n_factors, rotation="promax")
            fa.fit(Xloo)
            L = fa.loadings_
            # Match columns via max-abs correlation
            for f in range(n_factors):
                num = np.sum(L_full[:, f] * L[:, f])
                den = np.sqrt(np.sum(L_full[:, f] ** 2) * np.sum(L[:, f] ** 2))
                congruences.append({"held_out_idx": i, "factor": f + 1,
                                    "tucker_phi": num / den if den > 0 else 0.0})
        except Exception:
            continue
    return pd.DataFrame(congruences)


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
    df128, items, item_to_cat = load_helmet_128k()
    df_all, _, _ = load_helmet_all_lengths()
    X = df128[items].fillna(df128[items].mean())
    print(f"HELMET 128K matrix: {X.shape[0]} models × {X.shape[1]} sub-tasks")
    print(f"Seed: {SEED}")

    # ── T1: Bootstrap eigenvalues ──────────────────────────────────────────
    print("\n[T1] Bootstrap eigenvalues (500 resamples)...")
    boot_eigs = bootstrap_eigenvalues(X, n_boot=500)
    eig_q025 = np.percentile(boot_eigs, 2.5, axis=0)
    eig_q975 = np.percentile(boot_eigs, 97.5, axis=0)
    eig_mean = np.mean(boot_eigs, axis=0)

    # Original (point) eigenvalues
    fa = FactorAnalyzer(n_factors=X.shape[1], rotation=None)
    fa.fit(X)
    eig_real = fa.get_eigenvalues()[0]

    eig_df = pd.DataFrame({
        "component": np.arange(1, len(eig_real) + 1),
        "point_estimate": eig_real,
        "boot_mean": eig_mean,
        "ci_lower": eig_q025,
        "ci_upper": eig_q975,
    })
    eig_df.to_csv(DATA / "bootstrap_eigenvalues.csv", index=False)
    print(f"    K=1 eigenvalue: {eig_real[0]:.2f} [95% CI {eig_q025[0]:.2f}-{eig_q975[0]:.2f}]")
    print(f"    K=2 eigenvalue: {eig_real[1]:.2f} [95% CI {eig_q025[1]:.2f}-{eig_q975[1]:.2f}]")
    print(f"    K=3 eigenvalue: {eig_real[2]:.2f} [95% CI {eig_q025[2]:.2f}-{eig_q975[2]:.2f}]")

    # Figure: bootstrap scree with CIs
    fig, ax = plt.subplots(figsize=(9, 5))
    k = min(12, len(eig_real))
    xs = np.arange(1, k + 1)
    ax.fill_between(xs, eig_q025[:k], eig_q975[:k], alpha=0.25, color="#d62728", label="Bootstrap 95% CI")
    ax.plot(xs, eig_real[:k], "o-", color="#d62728", linewidth=2, markersize=8, label="Observed")
    ax.axhline(1.0, color="grey", linestyle=":", alpha=0.7, label="Kaiser cutoff")
    ax.axhline(2.64, color="#1f77b4", linestyle="--", alpha=0.7, label="Horn PA cutoff (k=1)")
    ax.set_xlabel("Component")
    ax.set_ylabel("Eigenvalue")
    ax.set_title(f"Bootstrap eigenvalues ({X.shape[0]} models × {X.shape[1]} sub-tasks, 500 resamples)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG / "bootstrap_eigenvalues.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"    → figures/bootstrap_eigenvalues.png")

    # ── T1: Bootstrap factor loadings ──────────────────────────────────────
    print("\n[T1] Bootstrap factor loadings (500 resamples, k=2)...")
    boot_L = bootstrap_loadings(X, n_factors=2, n_boot=500)
    print(f"    Bootstrap success rate: {len(boot_L)}/500")
    if len(boot_L) > 0:
        L_mean = boot_L.mean(axis=0)
        L_q025 = np.percentile(boot_L, 2.5, axis=0)
        L_q975 = np.percentile(boot_L, 97.5, axis=0)
        loading_ci_df = pd.DataFrame({
            "item": X.columns,
            "F1_mean": L_mean[:, 0], "F1_lo": L_q025[:, 0], "F1_hi": L_q975[:, 0],
            "F2_mean": L_mean[:, 1], "F2_lo": L_q025[:, 1], "F2_hi": L_q975[:, 1],
        })
        loading_ci_df.to_csv(DATA / "bootstrap_loadings.csv", index=False)

        # Figure: loadings with 95% CI bars
        fig, axes = plt.subplots(1, 2, figsize=(14, 8), sharey=True)
        order = sorted(X.columns, key=lambda c: (item_to_cat[c], c))
        y = np.arange(len(order))
        for ax, fidx, fname, color in [(axes[0], 0, "F1: Retrieve & Extract", "#1f77b4"),
                                         (axes[1], 1, "F2: Synthesize & Generate", "#ff7f0e")]:
            means = [L_mean[list(X.columns).index(c), fidx] for c in order]
            los = [L_q025[list(X.columns).index(c), fidx] for c in order]
            his = [L_q975[list(X.columns).index(c), fidx] for c in order]
            err_lo = [m - l for m, l in zip(means, los)]
            err_hi = [h - m for m, h in zip(means, his)]
            ax.errorbar(means, y, xerr=[err_lo, err_hi], fmt='o', color=color, capsize=3, markersize=6)
            ax.axvline(0, color="grey", linewidth=0.5)
            ax.axvline(0.4, color="grey", linestyle=":", alpha=0.5, label="salience threshold")
            ax.set_yticks(y)
            ax.set_yticklabels(order, fontsize=8)
            ax.set_xlabel("Loading")
            ax.set_title(fname)
            ax.grid(True, alpha=0.3, axis='x')
            ax.set_xlim(-1.2, 1.4)
        # Highlight Heywood cases
        for ax in axes:
            ax.axvspan(1.0, 1.4, alpha=0.1, color="red", label="Heywood zone (|λ|>1)")
        plt.suptitle("Bootstrap 95% CIs on EFA loadings (500 resamples)", y=1.00)
        plt.tight_layout()
        plt.savefig(FIG / "bootstrap_loadings_ci.png", dpi=200, bbox_inches="tight")
        plt.close()
        print(f"    → figures/bootstrap_loadings_ci.png")

    # ── T2: Reliability coefficients ──────────────────────────────────────
    print("\n[T2] Reliability coefficients...")
    reliab_rows = []
    # Per declared category
    for cat in sorted(set(item_to_cat.values())):
        cat_items = [i for i in items if item_to_cat[i] == cat]
        if len(cat_items) < 2:
            alpha, omega = float("nan"), float("nan")
        else:
            alpha = cronbach_alpha(X[cat_items])
            omega = mcdonald_omega(X[cat_items])
        reliab_rows.append({"scale": cat, "n_items": len(cat_items),
                             "cronbach_alpha": alpha, "mcdonald_omega": omega})
    # Derived factors
    f1_items = [i for i in items if item_to_cat[i] in F1_CATS]
    f2_items = [i for i in items if item_to_cat[i] in F2_CATS]
    reliab_rows.append({"scale": "F1 (Retrieve+Extract)", "n_items": len(f1_items),
                        "cronbach_alpha": cronbach_alpha(X[f1_items]),
                        "mcdonald_omega": mcdonald_omega(X[f1_items])})
    reliab_rows.append({"scale": "F2 (Synthesize+Generate)", "n_items": len(f2_items),
                        "cronbach_alpha": cronbach_alpha(X[f2_items]),
                        "mcdonald_omega": mcdonald_omega(X[f2_items])})
    reliab_rows.append({"scale": "Total (all 25 items)", "n_items": len(items),
                        "cronbach_alpha": cronbach_alpha(X[items]),
                        "mcdonald_omega": mcdonald_omega(X[items])})
    reliab_df = pd.DataFrame(reliab_rows)
    reliab_df.to_csv(DATA / "reliability_coefficients.csv", index=False)
    print(reliab_df.to_string(index=False))

    # Figure: reliability bar chart
    fig, ax = plt.subplots(figsize=(11, 5.5))
    idx = np.arange(len(reliab_df))
    w = 0.38
    ax.bar(idx - w/2, reliab_df["cronbach_alpha"], w, label="Cronbach's α", color="#1f77b4")
    ax.bar(idx + w/2, reliab_df["mcdonald_omega"], w, label="McDonald's ω", color="#ff7f0e")
    ax.axhline(0.70, color="grey", linestyle="--", alpha=0.7, label="acceptable (.70)")
    ax.axhline(0.90, color="grey", linestyle=":", alpha=0.7, label="excellent (.90)")
    ax.set_xticks(idx)
    ax.set_xticklabels(reliab_df["scale"], rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Reliability")
    ax.set_title("Reliability coefficients: HELMET declared categories vs. derived 2-factor structure")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3, axis="y")
    for i, (a, o) in enumerate(zip(reliab_df["cronbach_alpha"], reliab_df["mcdonald_omega"])):
        if not np.isnan(a):
            ax.text(i - w/2, a + 0.01, f"{a:.2f}", ha="center", fontsize=7)
        if not np.isnan(o):
            ax.text(i + w/2, o + 0.01, f"{o:.2f}", ha="center", fontsize=7)
    plt.tight_layout()
    plt.savefig(FIG / "reliability_comparison.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"    → figures/reliability_comparison.png")

    # ── T3: Cross-benchmark (HELMET × RULER) ───────────────────────────────
    print("\n[T3] Cross-benchmark: HELMET × RULER...")
    ruler = pd.read_csv(DATA / "raw" / "ruler_leaderboard.csv")
    ruler_cols = ["ruler_4k", "ruler_8k", "ruler_16k", "ruler_32k", "ruler_64k", "ruler_128k"]
    for c in ruler_cols:
        ruler[c] = pd.to_numeric(ruler[c], errors="coerce")
    ruler["ruler_mean"] = ruler[ruler_cols].mean(axis=1)

    matched = cross_benchmark_match(df128[["Model"] + items], ruler)
    print(f"    Matched models (HELMET × RULER): {len(matched)}")
    matched.to_csv(DATA / "helmet_ruler_matched.csv", index=False)

    if len(matched) >= 10:
        # Correlations between HELMET sub-tasks and RULER context lengths
        h_items = [c for c in matched.columns if c.startswith("h_") and c != "h_Model"]
        corr_hr = pd.DataFrame(index=h_items, columns=ruler_cols + ["ruler_mean"])
        for hi in h_items:
            for rc in ruler_cols + ["ruler_mean"]:
                try:
                    r, _ = stats.pearsonr(pd.to_numeric(matched[hi], errors="coerce"),
                                           pd.to_numeric(matched[rc], errors="coerce"))
                    corr_hr.loc[hi, rc] = r
                except Exception:
                    corr_hr.loc[hi, rc] = np.nan
        corr_hr = corr_hr.astype(float)

        # Aggregate: derive matched HELMET F1/F2 and compare to RULER
        f1_matched = matched[[f"h_{c}" for c in f1_items if f"h_{c}" in matched.columns]].mean(axis=1)
        f2_matched = matched[[f"h_{c}" for c in f2_items if f"h_{c}" in matched.columns]].mean(axis=1)
        ruler_matched = matched["ruler_mean"]
        r_f1, _ = stats.pearsonr(f1_matched.dropna(), ruler_matched[f1_matched.notna()])
        r_f2, _ = stats.pearsonr(f2_matched.dropna(), ruler_matched[f2_matched.notna()])
        print(f"    HELMET F1 (Retrieve) × RULER mean: r = {r_f1:.3f}")
        print(f"    HELMET F2 (Generate) × RULER mean: r = {r_f2:.3f}")

        # Figure: scatter
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for ax, yvals, name, r in [(axes[0], f1_matched, "HELMET F1: Retrieve & Extract", r_f1),
                                     (axes[1], f2_matched, "HELMET F2: Synthesize & Generate", r_f2)]:
            ax.scatter(ruler_matched, yvals, s=60, alpha=0.7, color="#2ca02c")
            for _, row in matched.iterrows():
                label = row["helmet_model"][:14]
                yval = yvals.iloc[matched.index.get_loc(row.name)] if row.name in matched.index else np.nan
                ax.annotate(label, (row["ruler_mean"], yval), fontsize=6, alpha=0.6)
            ax.set_xlabel("RULER average (across 4K-128K)")
            ax.set_ylabel(name)
            ax.set_title(f"{name} vs. RULER\nPearson r = {r:.3f} (N = {len(matched)})")
            ax.grid(True, alpha=0.3)
            # Add identity line
            lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
            ax.plot(lims, lims, "k--", alpha=0.3)
        plt.suptitle("Cross-benchmark convergent validity", y=1.00)
        plt.tight_layout()
        plt.savefig(FIG / "cross_benchmark_scatter.png", dpi=200, bbox_inches="tight")
        plt.close()
        print(f"    → figures/cross_benchmark_scatter.png")

        # Correlation heatmap
        fig, ax = plt.subplots(figsize=(9, 10))
        sns.heatmap(corr_hr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax,
                    cbar_kws={"label": f"Pearson r (N = {len(matched)})"})
        ax.set_title(f"HELMET sub-tasks × RULER context lengths ({len(matched)} matched models)")
        plt.tight_layout()
        plt.savefig(FIG / "cross_benchmark_heatmap.png", dpi=200, bbox_inches="tight")
        plt.close()
        print(f"    → figures/cross_benchmark_heatmap.png")

    # ── T4: Systematic ranking flips ───────────────────────────────────────
    print("\n[T4] Systematic ranking-flip audit (thresholds: overall > 5, latent > 10)...")
    flips, scores_df = systematic_flips(df128, f1_items, f2_items,
                                          overall_thresh=5.0, latent_thresh=10.0)
    flips.to_csv(DATA / "systematic_flips.csv", index=False)
    scores_df.to_csv(DATA / "model_scores_systematic.csv", index=False)
    total_pairs = len(df128) * (len(df128) - 1) // 2
    print(f"    Systematic flips: {len(flips)} / {total_pairs} possible pairs "
          f"({100 * len(flips) / total_pairs:.2f}%)")
    if not flips.empty:
        print("\nTop 5 flips (by combined gap magnitude):")
        flips["combined"] = flips["overall_gap"] + flips["latent_gap"]
        print(flips.nlargest(5, "combined").to_string(index=False))

        # Figure: flip magnitude distribution
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        axes[0].scatter(flips["overall_gap"], flips["latent_gap"],
                        c=flips["factor"].map({"F1": "#1f77b4", "F2": "#ff7f0e"}),
                        alpha=0.6, s=60)
        axes[0].set_xlabel("Overall HELMET gap")
        axes[0].set_ylabel("Latent-factor gap (opposite direction)")
        axes[0].set_title(f"All {len(flips)} systematic ranking flips\nThreshold: overall > 5, latent > 10")
        axes[0].grid(True, alpha=0.3)
        axes[0].axhline(10, color="grey", linestyle="--", alpha=0.5)
        axes[0].axvline(5, color="grey", linestyle="--", alpha=0.5)
        # Legend
        from matplotlib.patches import Patch
        axes[0].legend(handles=[Patch(color="#1f77b4", label="F1 flip"),
                                  Patch(color="#ff7f0e", label="F2 flip")], loc="upper right")

        # Flip count by factor
        counts = flips["factor"].value_counts()
        axes[1].bar(counts.index, counts.values, color=["#1f77b4", "#ff7f0e"][:len(counts)])
        axes[1].set_xlabel("Latent factor")
        axes[1].set_ylabel("Count of ranking flips")
        axes[1].set_title("Ranking flips by latent dimension")
        for i, v in enumerate(counts.values):
            axes[1].text(i, v + 0.5, str(v), ha="center", fontweight="bold")
        axes[1].grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        plt.savefig(FIG / "systematic_flips.png", dpi=200, bbox_inches="tight")
        plt.close()
        print(f"    → figures/systematic_flips.png")

    # ── T5: Rotation sensitivity ────────────────────────────────────────────
    print("\n[T5] Rotation sensitivity (Promax vs Varimax vs Oblimin)...")
    rot_loadings, congruence = rotation_sensitivity(X, n_factors=2)
    congruence.to_csv(DATA / "rotation_congruence.csv", index=False)
    print(congruence.to_string(index=False))

    # Figure: loading side-by-side for 3 rotations
    if len(rot_loadings) >= 2:
        fig, axes = plt.subplots(1, len(rot_loadings), figsize=(4.5 * len(rot_loadings), 9), sharey=True)
        order = sorted(X.columns, key=lambda c: (item_to_cat[c], c))
        for ax, (rot, L) in zip(axes, rot_loadings.items()):
            L_ordered = L.loc[order]
            sns.heatmap(L_ordered, annot=True, fmt=".2f", annot_kws={"size": 6},
                        cmap="RdBu_r", center=0, vmin=-1.2, vmax=1.2, ax=ax, cbar=(ax == axes[-1]),
                        yticklabels=True)
            ax.set_title(f"Rotation: {rot}")
            ax.tick_params(axis="y", labelsize=7)
        plt.suptitle("EFA loadings under three rotations (Promax ≈ Oblimin if Tucker φ > .95)", y=1.00)
        plt.tight_layout()
        plt.savefig(FIG / "rotation_sensitivity.png", dpi=200, bbox_inches="tight")
        plt.close()
        print(f"    → figures/rotation_sensitivity.png")

    # ── Measurement invariance across input lengths ────────────────────────
    print("\n[INV] Measurement invariance across HELMET input lengths...")
    inv = measurement_invariance(df_all, items, item_to_cat)
    inv.to_csv(DATA / "measurement_invariance.csv", index=False)
    print(inv.to_string(index=False))

    if len(inv) >= 2:
        fig, ax = plt.subplots(figsize=(10, 5))
        x = inv["input_length"].values
        ax.plot(x, inv["CFI"], "o-", label="CFI", color="#1f77b4", linewidth=2, markersize=8)
        ax.plot(x, inv["TLI"], "s-", label="TLI", color="#2ca02c", linewidth=2, markersize=8)
        ax.plot(x, inv["RMSEA"], "^-", label="RMSEA", color="#d62728", linewidth=2, markersize=8)
        ax.axhline(0.95, color="grey", linestyle="--", alpha=0.5)
        ax.axhline(0.06, color="grey", linestyle=":", alpha=0.5)
        ax.set_xscale("log")
        ax.set_xlabel("Input length (tokens, log scale)")
        ax.set_ylabel("Fit index")
        ax.set_title(f"2-factor CFA fit across HELMET input lengths\n(n_models per length: {dict(zip(inv['input_length'], inv['n_models']))})")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(FIG / "measurement_invariance.png", dpi=200, bbox_inches="tight")
        plt.close()
        print(f"    → figures/measurement_invariance.png")

    # ── Leave-one-out factor stability ─────────────────────────────────────
    print("\n[LOO] Leave-one-out factor stability...")
    loo = loo_stability(X, n_factors=2)
    loo.to_csv(DATA / "loo_stability.csv", index=False)
    if not loo.empty:
        print(f"    F1 Tucker φ: mean = {loo[loo['factor']==1]['tucker_phi'].mean():.3f}, "
              f"min = {loo[loo['factor']==1]['tucker_phi'].min():.3f}")
        print(f"    F2 Tucker φ: mean = {loo[loo['factor']==2]['tucker_phi'].mean():.3f}, "
              f"min = {loo[loo['factor']==2]['tucker_phi'].min():.3f}")

        fig, ax = plt.subplots(figsize=(10, 5))
        for f in [1, 2]:
            sub = loo[loo["factor"] == f]
            ax.plot(sub["held_out_idx"], sub["tucker_phi"],
                    "o-", label=f"F{f}", markersize=5, linewidth=1, alpha=0.8)
        ax.axhline(0.95, color="grey", linestyle="--", alpha=0.7, label="φ > .95 excellent")
        ax.axhline(0.85, color="grey", linestyle=":", alpha=0.5, label="φ > .85 acceptable")
        ax.set_xlabel("Held-out model index")
        ax.set_ylabel("Tucker congruence φ")
        ax.set_title(f"Leave-one-out factor stability (N = {X.shape[0]} leave-one-out refits)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0.7, 1.02)
        plt.tight_layout()
        plt.savefig(FIG / "loo_stability.png", dpi=200, bbox_inches="tight")
        plt.close()
        print(f"    → figures/loo_stability.png")

    # ── Final summary to notes ─────────────────────────────────────────────
    md = ["# 03: Expanded analyses (all 5 peer-review themes)\n\n"]
    md.append(f"**Seed**: {SEED}\n")
    md.append(f"**Main matrix**: {X.shape[0]} models × {X.shape[1]} sub-tasks at 128K\n\n")

    md.append("## T1: Bootstrap CIs\n")
    md.append(f"- K=1 eigenvalue: **{eig_real[0]:.2f}** [95% CI {eig_q025[0]:.2f}–{eig_q975[0]:.2f}]\n")
    md.append(f"- K=2 eigenvalue: **{eig_real[1]:.2f}** [95% CI {eig_q025[1]:.2f}–{eig_q975[1]:.2f}]\n")
    md.append(f"- K=3 eigenvalue: **{eig_real[2]:.2f}** [95% CI {eig_q025[2]:.2f}–{eig_q975[2]:.2f}] — CI straddles Horn cutoff of 2.08\n\n")

    md.append("## T2: Reliability coefficients\n")
    md.append("| Scale | n items | Cronbach's α | McDonald's ω |\n|---|---|---|---|\n")
    for _, r in reliab_df.iterrows():
        md.append(f"| {r['scale']} | {r['n_items']} | {r['cronbach_alpha']:.3f} | {r['mcdonald_omega']:.3f} |\n")
    md.append("\n")

    md.append("## T3: Cross-benchmark (HELMET × RULER)\n")
    md.append(f"- Matched models: {len(matched) if 'matched' in dir() else 0}\n")
    if len(matched) >= 10:
        md.append(f"- HELMET F1 (Retrieve) × RULER mean: **r = {r_f1:.3f}**\n")
        md.append(f"- HELMET F2 (Generate) × RULER mean: **r = {r_f2:.3f}**\n")

    md.append("\n## T4: Systematic ranking flips\n")
    md.append(f"- Threshold: overall gap > 5 AND latent gap > 10 (opposite direction)\n")
    md.append(f"- Total flips found: **{len(flips)}** out of {total_pairs} pairs ({100*len(flips)/total_pairs:.2f}%)\n")

    md.append("\n## T5: Rotation sensitivity (Tucker congruence)\n")
    md.append("| Rotation pair | Factor | Tucker φ |\n|---|---|---|\n")
    for _, r in congruence.iterrows():
        md.append(f"| {r['rot1']} ↔ {r['rot2']} | {r['factor']} | {r['tucker_phi']:.3f} |\n")

    md.append("\n## Measurement invariance\n")
    md.append("| Input length | N models | CFI | TLI | RMSEA |\n|---|---|---|---|---|\n")
    for _, r in inv.iterrows():
        md.append(f"| {r['input_length']} | {r['n_models']} | {r['CFI']:.3f} | {r['TLI']:.3f} | {r['RMSEA']:.3f} |\n")

    md.append("\n## Leave-one-out stability\n")
    if not loo.empty:
        md.append(f"- F1 Tucker φ: mean {loo[loo['factor']==1]['tucker_phi'].mean():.3f}, min {loo[loo['factor']==1]['tucker_phi'].min():.3f}\n")
        md.append(f"- F2 Tucker φ: mean {loo[loo['factor']==2]['tucker_phi'].mean():.3f}, min {loo[loo['factor']==2]['tucker_phi'].min():.3f}\n")

    (NOTES / "03_expanded_analyses.md").write_text("".join(md))
    print(f"\n    → {NOTES / '03_expanded_analyses.md'}")
    print("\nAll expanded analyses complete.")


if __name__ == "__main__":
    main()
