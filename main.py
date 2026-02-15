#!/usr/bin/env python3
"""
main.py
--------
End-to-end orchestration of the Banking Fraud Detection pipeline.

Usage:
    python main.py                        # Neo4j mode (requires running Neo4j + GDS)
    python main.py --no-neo4j             # Simulated graph features (no Neo4j needed)
    python main.py --data path/to/csv     # Custom CSV path
    python main.py --balance undersample  # Use undersampling instead

Environment variables (for Neo4j mode):
    NEO4J_URI       default: bolt://localhost:7687
    NEO4J_USER      default: neo4j
    NEO4J_PASSWORD  default: password
"""

import argparse
import sys
import warnings

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving plots

warnings.filterwarnings("ignore")

from evaluation import (
    build_comparison_table,
    plot_roc_comparison,
    plot_roc_curves,
    print_comparison_table,
    print_final_summary,
    print_side_by_side,
    side_by_side_comparison,
)
from preprocessing import run_preprocessing
from baseline_models import train_and_evaluate
from graph_features import extract_graph_features, simulate_graph_features
from graph_models import train_graph_enhanced_models


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Banking Fraud Detection — Baseline vs Graph-Enhanced Models"
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to BankSim CSV file (default: auto-download)",
    )
    parser.add_argument(
        "--balance",
        type=str,
        choices=["oversample", "undersample"],
        default="oversample",
        help="Class balancing strategy (default: oversample)",
    )
    parser.add_argument(
        "--no-neo4j",
        action="store_true",
        default=False,
        help="Use simulated graph features instead of Neo4j",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("\n" + "=" * 70)
    print("   BANKING FRAUD DETECTION PIPELINE")
    print("   Baseline (Tabular) vs Graph-Enhanced Models")
    print("=" * 70)

    # ---------------------------------------------------------------
    # Step 1: Preprocessing
    # ---------------------------------------------------------------
    prep = run_preprocessing(
        filepath=args.data,
        balance_strategy=args.balance,
    )

    # ---------------------------------------------------------------
    # Step 2: Baseline model training
    # ---------------------------------------------------------------
    baseline_results = train_and_evaluate(
        prep["X_train"],
        prep["X_test"],
        prep["y_train"],
        prep["y_test"],
        tag="Baseline",
    )

    baseline_df = build_comparison_table(baseline_results)
    print_comparison_table(baseline_df, title="Baseline Model Results")

    plot_roc_curves(
        baseline_results,
        prep["y_test"].values,
        title="Baseline Models — ROC Curves",
        filename="roc_baseline.png",
    )

    # ---------------------------------------------------------------
    # Step 3: Graph feature extraction
    # ---------------------------------------------------------------
    if args.no_neo4j:
        df_graph = simulate_graph_features(prep["df_raw"])
    else:
        try:
            df_graph = extract_graph_features(prep["df_raw"])
        except Exception as e:
            print(f"\n  [WARN] Neo4j connection failed: {e}")
            print("  [WARN] Falling back to simulated graph features.\n")
            df_graph = simulate_graph_features(prep["df_raw"])

    # ---------------------------------------------------------------
    # Step 4: Graph-enhanced model training
    # ---------------------------------------------------------------
    graph_results, y_test_graph = train_graph_enhanced_models(
        df_graph,
        encoders=prep["encoders"],
        balance_strategy=args.balance,
    )

    graph_df = build_comparison_table(graph_results)
    print_comparison_table(graph_df, title="Graph-Enhanced Model Results")

    plot_roc_curves(
        graph_results,
        y_test_graph.values,
        title="Graph-Enhanced Models — ROC Curves",
        filename="roc_graph_enhanced.png",
    )

    # ---------------------------------------------------------------
    # Step 5: Comparison
    # ---------------------------------------------------------------
    merged = side_by_side_comparison(baseline_df, graph_df)
    print_side_by_side(merged)

    plot_roc_comparison(
        baseline_results,
        graph_results,
        prep["y_test"].values,
        y_test_graph.values,
    )

    # ---------------------------------------------------------------
    # Step 6: Final summary
    # ---------------------------------------------------------------
    print_final_summary(baseline_df, graph_df, merged)

    print("Pipeline complete. Check the output/ folder for plots.\n")


if __name__ == "__main__":
    main()
