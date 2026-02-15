"""
graph_models.py
----------------
Train and evaluate ML models using graph-enhanced features
(original tabular features + graph centrality features).
"""

import warnings

import pandas as pd
from sklearn.preprocessing import StandardScaler

from baseline_models import train_and_evaluate
from evaluation import evaluate_model, print_model_report
from preprocessing import (
    CATEGORICAL_COLS,
    ID_COLS,
    LABEL_COL,
    NUMERIC_COLS,
    RANDOM_STATE,
    balance_data,
    stratified_split,
)

warnings.filterwarnings("ignore")

# Graph feature columns expected after merge
GRAPH_FEATURE_COLS = [
    "customer_degree",
    "customer_pagerank",
    "customer_betweenness",
    "merchant_degree",
    "merchant_pagerank",
    "merchant_betweenness",
]


# ---------------------------------------------------------------------------
# Prepare graph-enhanced feature matrix
# ---------------------------------------------------------------------------
def prepare_graph_features(
    df_with_graph: pd.DataFrame,
    encoders: dict,
    balance_strategy: str = "oversample",
) -> dict:
    """Encode, scale, balance, and split the graph-enhanced dataset.

    Parameters
    ----------
    df_with_graph : DataFrame with original + graph features.
    encoders      : LabelEncoders fitted during baseline preprocessing.
    balance_strategy : 'oversample' or 'undersample'.

    Returns
    -------
    dict with X_train, X_test, y_train, y_test, feature_names.
    """
    from sklearn.preprocessing import LabelEncoder

    df = df_with_graph.copy()

    # Re-encode categorical columns (use same mapping)
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            if col in encoders:
                le = encoders[col]
                # Handle unseen labels gracefully
                known = set(le.classes_)
                df[col] = df[col].astype(str).apply(
                    lambda x: le.transform([x])[0] if x in known else -1
                )
            else:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))

    # Scale numeric + graph features together
    scale_cols = [c for c in NUMERIC_COLS if c in df.columns] + [
        c for c in GRAPH_FEATURE_COLS if c in df.columns
    ]
    scaler = StandardScaler()
    df[scale_cols] = scaler.fit_transform(df[scale_cols])

    # Build feature matrix
    feature_cols = [
        c for c in df.columns if c not in ID_COLS + [LABEL_COL]
    ]
    X = df[feature_cols]
    y = df[LABEL_COL]

    # Balance
    X_bal, y_bal = balance_data(X, y, strategy=balance_strategy)

    # Stratified split
    X_train, X_test, y_train, y_test = stratified_split(X_bal, y_bal)

    print(f"\n  Graph-enhanced feature set: {list(feature_cols)}")
    print(f"  Training set : {X_train.shape[0]:,} samples, {X_train.shape[1]} features")
    print(f"  Test set     : {X_test.shape[0]:,} samples")

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": list(feature_cols),
    }


# ---------------------------------------------------------------------------
# Train graph-enhanced models
# ---------------------------------------------------------------------------
def train_graph_enhanced_models(
    df_with_graph: pd.DataFrame,
    encoders: dict,
    balance_strategy: str = "oversample",
) -> tuple[list[dict], pd.Series]:
    """End-to-end: prepare features → train → evaluate.

    Returns
    -------
    results   : list of evaluation dicts.
    y_test    : test labels (for ROC plots).
    """
    data = prepare_graph_features(df_with_graph, encoders, balance_strategy)

    results = train_and_evaluate(
        data["X_train"],
        data["X_test"],
        data["y_train"],
        data["y_test"],
        tag="Graph-Enhanced",
    )

    return results, data["y_test"]
