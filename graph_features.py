"""
graph_features.py
------------------
Neo4j graph construction and graph-feature extraction using the
Neo4j Graph Data Science (GDS) library.

Nodes  : Customer, Merchant
Edges  : TRANSACTION (Customer)-[:TRANSACTION]->(Merchant)

Features extracted:
    - Degree centrality (customer & merchant)
    - PageRank
    - Betweenness centrality
"""

import os
import warnings

import numpy as np
import pandas as pd
from neo4j import GraphDatabase

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Neo4j connection settings (override via env vars)
# ---------------------------------------------------------------------------
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")


# ---------------------------------------------------------------------------
# Driver helper
# ---------------------------------------------------------------------------
class Neo4jConnection:
    """Thin wrapper around the Neo4j Python driver."""

    def __init__(
        self,
        uri: str = NEO4J_URI,
        user: str = NEO4J_USER,
        password: str = NEO4J_PASSWORD,
    ):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        print(f"  [NEO4J] Connected to {uri}")

    def close(self):
        self.driver.close()

    def run_query(self, query: str, parameters: dict | None = None) -> list[dict]:
        with self.driver.session() as session:
            result = session.run(query, parameters or {})
            return [record.data() for record in result]

    def run_write(self, query: str, parameters: dict | None = None) -> None:
        with self.driver.session() as session:
            session.run(query, parameters or {})


# ---------------------------------------------------------------------------
# 1. Clear existing data
# ---------------------------------------------------------------------------
def clear_graph(conn: Neo4jConnection) -> None:
    """Remove all nodes and relationships."""
    print("  [NEO4J] Clearing existing graph data …")
    conn.run_write("MATCH (n) DETACH DELETE n")


# ---------------------------------------------------------------------------
# 2. Create constraints / indexes
# ---------------------------------------------------------------------------
def create_indexes(conn: Neo4jConnection) -> None:
    """Create uniqueness constraints and indexes for performance."""
    print("  [NEO4J] Creating indexes …")
    queries = [
        "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Customer) REQUIRE c.id IS UNIQUE",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (m:Merchant) REQUIRE m.id IS UNIQUE",
        "CREATE INDEX IF NOT EXISTS FOR (c:Customer) ON (c.id)",
        "CREATE INDEX IF NOT EXISTS FOR (m:Merchant) ON (m.id)",
    ]
    for q in queries:
        try:
            conn.run_write(q)
        except Exception:
            pass  # constraint may already exist


# ---------------------------------------------------------------------------
# 3. Load data into Neo4j
# ---------------------------------------------------------------------------
def load_data_into_neo4j(
    conn: Neo4jConnection,
    df: pd.DataFrame,
    batch_size: int = 5000,
) -> None:
    """Load BankSim data as Customer/Merchant nodes and TRANSACTION edges."""
    print(f"  [NEO4J] Loading {len(df):,} transactions into graph …")

    # Build unique customer and merchant lists
    customers = df["customer"].unique().tolist()
    merchants = df["merchant"].unique().tolist()

    # Create Customer nodes
    print(f"    Creating {len(customers):,} Customer nodes …")
    for i in range(0, len(customers), batch_size):
        batch = customers[i : i + batch_size]
        conn.run_write(
            "UNWIND $batch AS cid MERGE (c:Customer {id: cid})",
            {"batch": batch},
        )

    # Create Merchant nodes
    print(f"    Creating {len(merchants):,} Merchant nodes …")
    for i in range(0, len(merchants), batch_size):
        batch = merchants[i : i + batch_size]
        conn.run_write(
            "UNWIND $batch AS mid MERGE (m:Merchant {id: mid})",
            {"batch": batch},
        )

    # Create TRANSACTION relationships
    print(f"    Creating TRANSACTION relationships …")
    records = df[["customer", "merchant", "amount", "fraud", "step"]].to_dict(
        orient="records"
    )
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        conn.run_write(
            """
            UNWIND $batch AS row
            MATCH (c:Customer {id: row.customer})
            MATCH (m:Merchant {id: row.merchant})
            CREATE (c)-[:TRANSACTION {
                amount: row.amount,
                fraud: row.fraud,
                step: row.step
            }]->(m)
            """,
            {"batch": batch},
        )

    print("  [NEO4J] Graph loading complete.")


# ---------------------------------------------------------------------------
# 4. Create GDS graph projection
# ---------------------------------------------------------------------------
def create_gds_projection(conn: Neo4jConnection, graph_name: str = "fraud_graph") -> None:
    """Create a GDS graph projection for centrality algorithms."""
    print(f"  [NEO4J] Creating GDS projection '{graph_name}' …")

    # Drop existing projection if present
    try:
        conn.run_write(f"CALL gds.graph.drop('{graph_name}', false)")
    except Exception:
        pass

    conn.run_write(
        """
        CALL gds.graph.project(
            $name,
            ['Customer', 'Merchant'],
            {
                TRANSACTION: {
                    type: 'TRANSACTION',
                    orientation: 'UNDIRECTED',
                    properties: ['amount']
                }
            }
        )
        """,
        {"name": graph_name},
    )
    print(f"  [NEO4J] Projection '{graph_name}' created.")


# ---------------------------------------------------------------------------
# 5. Compute graph features
# ---------------------------------------------------------------------------
def compute_degree_centrality(
    conn: Neo4jConnection, graph_name: str = "fraud_graph"
) -> None:
    """Compute degree centrality and write back to nodes."""
    print("  [NEO4J] Computing degree centrality …")
    conn.run_write(
        """
        CALL gds.degree.write($name, {writeProperty: 'degree_centrality'})
        """,
        {"name": graph_name},
    )


def compute_pagerank(
    conn: Neo4jConnection, graph_name: str = "fraud_graph"
) -> None:
    """Compute PageRank and write back to nodes."""
    print("  [NEO4J] Computing PageRank …")
    conn.run_write(
        """
        CALL gds.pageRank.write($name, {
            writeProperty: 'pagerank',
            maxIterations: 20,
            dampingFactor: 0.85
        })
        """,
        {"name": graph_name},
    )


def compute_betweenness_centrality(
    conn: Neo4jConnection, graph_name: str = "fraud_graph"
) -> None:
    """Compute betweenness centrality and write back to nodes."""
    print("  [NEO4J] Computing betweenness centrality …")
    conn.run_write(
        """
        CALL gds.betweenness.write($name, {writeProperty: 'betweenness'})
        """,
        {"name": graph_name},
    )


# ---------------------------------------------------------------------------
# 6. Export graph features to DataFrames
# ---------------------------------------------------------------------------
def export_customer_features(conn: Neo4jConnection) -> pd.DataFrame:
    """Export Customer graph features."""
    print("  [NEO4J] Exporting Customer features …")
    records = conn.run_query(
        """
        MATCH (c:Customer)
        RETURN c.id AS customer,
               c.degree_centrality AS customer_degree,
               c.pagerank AS customer_pagerank,
               c.betweenness AS customer_betweenness
        """
    )
    return pd.DataFrame(records)


def export_merchant_features(conn: Neo4jConnection) -> pd.DataFrame:
    """Export Merchant graph features."""
    print("  [NEO4J] Exporting Merchant features …")
    records = conn.run_query(
        """
        MATCH (m:Merchant)
        RETURN m.id AS merchant,
               m.degree_centrality AS merchant_degree,
               m.pagerank AS merchant_pagerank,
               m.betweenness AS merchant_betweenness
        """
    )
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# 7. Full graph-feature pipeline
# ---------------------------------------------------------------------------
def extract_graph_features(
    df_raw: pd.DataFrame,
    conn: Neo4jConnection | None = None,
) -> pd.DataFrame:
    """Full pipeline: load graph → compute features → merge back.

    Returns the original DataFrame augmented with graph-based features.
    """
    print(f"\n{'='*60}")
    print("  GRAPH FEATURE EXTRACTION (Neo4j + GDS)")
    print(f"{'='*60}")

    own_conn = False
    if conn is None:
        conn = Neo4jConnection()
        own_conn = True

    try:
        clear_graph(conn)
        create_indexes(conn)
        load_data_into_neo4j(conn, df_raw)
        create_gds_projection(conn)

        compute_degree_centrality(conn)
        compute_pagerank(conn)
        compute_betweenness_centrality(conn)

        cust_feats = export_customer_features(conn)
        merch_feats = export_merchant_features(conn)

    finally:
        if own_conn:
            conn.close()

    # Merge graph features with original data
    df_merged = df_raw.copy()
    df_merged = df_merged.merge(cust_feats, on="customer", how="left")
    df_merged = df_merged.merge(merch_feats, on="merchant", how="left")

    # Fill any NaN graph features with 0
    graph_cols = [
        "customer_degree",
        "customer_pagerank",
        "customer_betweenness",
        "merchant_degree",
        "merchant_pagerank",
        "merchant_betweenness",
    ]
    for col in graph_cols:
        if col in df_merged.columns:
            df_merged[col] = df_merged[col].fillna(0.0)

    print(f"\n  Graph features merged. New shape: {df_merged.shape}")
    print(f"  Graph feature columns: {graph_cols}")

    return df_merged


# ---------------------------------------------------------------------------
# 8. Simulated graph features (fallback when Neo4j is unavailable)
# ---------------------------------------------------------------------------
def simulate_graph_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Generate approximate graph features WITHOUT Neo4j.

    Computes degree-like, PageRank-like, and betweenness-like proxies
    from the transaction data using pure pandas aggregations.

    This is a deterministic heuristic fallback so the pipeline
    can run end-to-end without a Neo4j instance.
    """
    print(f"\n{'='*60}")
    print("  GRAPH FEATURE EXTRACTION (Simulated — no Neo4j)")
    print(f"{'='*60}")

    df = df_raw.copy()

    # --- Customer-level features ---
    cust_group = df.groupby("customer")

    # Degree: number of unique merchants a customer transacts with
    cust_degree = cust_group["merchant"].nunique().rename("customer_degree")

    # PageRank proxy: proportion of total transaction volume
    total_amount = df["amount"].sum()
    cust_pagerank = (
        (cust_group["amount"].sum() / total_amount).rename("customer_pagerank")
    )

    # Betweenness proxy: how many distinct (customer ↔ merchant) paths
    # pass through this customer — approximated by unique merchant count
    # weighted by inverse frequency of each merchant
    merchant_freq = df["merchant"].value_counts()
    df["_merch_inv_freq"] = df["merchant"].map(1.0 / merchant_freq)
    cust_betweenness = (
        cust_group["_merch_inv_freq"].sum().rename("customer_betweenness")
    )

    cust_feats = pd.concat([cust_degree, cust_pagerank, cust_betweenness], axis=1).reset_index()

    # --- Merchant-level features ---
    merch_group = df.groupby("merchant")
    merch_degree = merch_group["customer"].nunique().rename("merchant_degree")
    merch_pagerank = (
        (merch_group["amount"].sum() / total_amount).rename("merchant_pagerank")
    )

    customer_freq = df["customer"].value_counts()
    df["_cust_inv_freq"] = df["customer"].map(1.0 / customer_freq)
    merch_betweenness = (
        merch_group["_cust_inv_freq"].sum().rename("merchant_betweenness")
    )

    merch_feats = pd.concat([merch_degree, merch_pagerank, merch_betweenness], axis=1).reset_index()

    # Clean up temp columns
    df.drop(columns=["_merch_inv_freq", "_cust_inv_freq"], inplace=True, errors="ignore")

    # --- Merge ---
    df = df.merge(cust_feats, on="customer", how="left")
    df = df.merge(merch_feats, on="merchant", how="left")

    graph_cols = [
        "customer_degree",
        "customer_pagerank",
        "customer_betweenness",
        "merchant_degree",
        "merchant_pagerank",
        "merchant_betweenness",
    ]
    for col in graph_cols:
        df[col] = df[col].fillna(0.0)

    print(f"  Simulated graph features merged. New shape: {df.shape}")
    print(f"  Graph feature columns: {graph_cols}")

    return df
