"""
evaluation.py
--------------
Evaluation utilities: metrics computation, classification reports,
comparison tables, and ROC-curve plotting.
"""

import os
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from tabulate import tabulate

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Single-model evaluation
# ---------------------------------------------------------------------------
def evaluate_model(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute all metrics for one model. Return a results dict."""
    cm = confusion_matrix(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    roc = roc_auc_score(y_true, y_prob) if y_prob is not None else None

    result = {
        "Model": model_name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-score": round(f1, 4),
        "ROC-AUC": round(roc, 4) if roc is not None else "N/A",
        "_cm": cm,
        "_y_prob": y_prob,
    }
    return result


def print_model_report(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    """Print confusion matrix and classification report for one model."""
    print(f"\n--- {model_name} ---")
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, zero_division=0))


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------
def build_comparison_table(results: list[dict]) -> pd.DataFrame:
    """Build a DataFrame comparing all models."""
    cols = ["Model", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    rows = [{k: r[k] for k in cols} for r in results]
    df = pd.DataFrame(rows)
    return df


def print_comparison_table(df: pd.DataFrame, title: str = "Model Comparison") -> None:
    """Pretty-print a comparison table."""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")
    print(tabulate(df, headers="keys", tablefmt="fancy_grid", showindex=False))


# ---------------------------------------------------------------------------
# Side-by-side baseline vs graph-enhanced
# ---------------------------------------------------------------------------
def side_by_side_comparison(
    baseline_df: pd.DataFrame,
    graph_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge baseline and graph-enhanced results for side-by-side view."""
    merged = baseline_df.merge(
        graph_df,
        on="Model",
        suffixes=(" (Baseline)", " (Graph-Enhanced)"),
    )

    # Compute F1 improvement
    f1_base = merged["F1-score (Baseline)"].astype(float)
    f1_graph = merged["F1-score (Graph-Enhanced)"].astype(float)
    merged["F1 Improvement"] = (f1_graph - f1_base).round(4)

    return merged


def print_side_by_side(merged: pd.DataFrame) -> None:
    """Print the side-by-side comparison."""
    print(f"\n{'='*90}")
    print("  BASELINE vs GRAPH-ENHANCED — Side-by-Side Comparison")
    print(f"{'='*90}")
    print(tabulate(merged, headers="keys", tablefmt="fancy_grid", showindex=False))


# ---------------------------------------------------------------------------
# ROC Curves
# ---------------------------------------------------------------------------
def plot_roc_curves(
    results: list[dict],
    y_true: np.ndarray,
    title: str = "ROC Curves",
    filename: str = "roc_curves.png",
) -> None:
    """Plot ROC curves for all models that have probability estimates."""
    fig, ax = plt.subplots(figsize=(9, 7))

    for r in results:
        y_prob = r.get("_y_prob")
        if y_prob is None:
            continue
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc_val = r["ROC-AUC"]
        ax.plot(fpr, tpr, linewidth=2, label=f"{r['Model']} (AUC={auc_val})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    out_path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  [SAVED] {out_path}")


def plot_roc_comparison(
    baseline_results: list[dict],
    graph_results: list[dict],
    y_true_base: np.ndarray,
    y_true_graph: np.ndarray,
) -> None:
    """Plot baseline and graph-enhanced ROC curves side-by-side."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    for ax, results, y_true, title in [
        (axes[0], baseline_results, y_true_base, "Baseline Models"),
        (axes[1], graph_results, y_true_graph, "Graph-Enhanced Models"),
    ]:
        for r in results:
            y_prob = r.get("_y_prob")
            if y_prob is None:
                continue
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            auc_val = r["ROC-AUC"]
            ax.plot(fpr, tpr, linewidth=2, label=f"{r['Model']} (AUC={auc_val})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
        ax.set_xlabel("False Positive Rate", fontsize=11)
        ax.set_ylabel("True Positive Rate", fontsize=11)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(alpha=0.3)

    fig.suptitle(
        "ROC Curve Comparison: Baseline vs Graph-Enhanced",
        fontsize=15,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_path = os.path.join(OUTPUT_DIR, "roc_comparison.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  [SAVED] {out_path}")


# ---------------------------------------------------------------------------
# Final summary
# ---------------------------------------------------------------------------
def print_final_summary(
    baseline_df: pd.DataFrame,
    graph_df: pd.DataFrame,
    merged: pd.DataFrame,
) -> None:
    """Print the final summary: best model and whether graph features helped."""
    print(f"\n{'='*70}")
    print("  FINAL SUMMARY")
    print(f"{'='*70}")

    # Best baseline
    best_base_idx = baseline_df["F1-score"].astype(float).idxmax()
    best_base = baseline_df.loc[best_base_idx]
    print(
        f"\n  Best Baseline Model        : {best_base['Model']}  "
        f"(F1={best_base['F1-score']})"
    )

    # Best graph-enhanced
    best_graph_idx = graph_df["F1-score"].astype(float).idxmax()
    best_graph = graph_df.loc[best_graph_idx]
    print(
        f"  Best Graph-Enhanced Model  : {best_graph['Model']}  "
        f"(F1={best_graph['F1-score']})"
    )

    # Overall best
    all_results = pd.concat(
        [
            baseline_df.assign(Type="Baseline"),
            graph_df.assign(Type="Graph-Enhanced"),
        ],
        ignore_index=True,
    )
    best_overall_idx = all_results["F1-score"].astype(float).idxmax()
    best_overall = all_results.loc[best_overall_idx]
    print(
        f"  Overall Best Model         : {best_overall['Model']} "
        f"({best_overall['Type']})  (F1={best_overall['F1-score']})"
    )

    # Graph improvement verdict
    avg_improvement = merged["F1 Improvement"].astype(float).mean()
    if avg_improvement > 0.005:
        verdict = (
            f"Graph features IMPROVED performance on average "
            f"(mean F1 improvement: +{avg_improvement:.4f})."
        )
    elif avg_improvement < -0.005:
        verdict = (
            f"Graph features DECREASED performance on average "
            f"(mean F1 change: {avg_improvement:.4f}). "
            f"Tabular features alone may be sufficient for this dataset."
        )
    else:
        verdict = (
            f"Graph features had NEGLIGIBLE impact on average "
            f"(mean F1 change: {avg_improvement:.4f})."
        )

    print(f"\n  Verdict: {verdict}")
    print(f"{'='*70}\n")
