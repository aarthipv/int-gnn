"""
Feature engineering, normalization, and graph construction.
Implements Section 3.1.2 and 3.2 of Sellami et al. (2024).
"""

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

import config


def preprocess_features(df, feature_set="B"):
    """
    Select features and apply MinMax normalization.
    Paper Section 3.1.2: "standardized dollar values by dividing by 1,000,000"
    then MinMax scaling on primaryValue, distance, and GDP columns.

    Returns:
        df: Processed DataFrame with normalized columns
        feature_cols: List of feature column names
        scalers: Dict of (min, max) for each normalized column (for inverse transform)
    """
    df = df.copy()

    # Step 1: Divide trade values by 1,000,000 (paper: "standardized dollar values")
    df["primaryValue"] = df["primaryValue"] / 1_000_000

    # Select feature columns based on set
    if feature_set == "A":
        feature_cols = config.FEATURE_SET_A
    else:
        feature_cols = config.FEATURE_SET_B

    # Columns to normalize with MinMax scaling (Section 3.1.2e)
    normalize_cols = [c for c in df.columns if c in [
        "primaryValue", "dist", "gdp_o", "gdp_d",
        "gdpcap_o", "gdpcap_d", "pop_o", "pop_d",
        "cmdCode", "refYear",
    ]]

    scalers = {}
    for col in normalize_cols:
        col_min = df[col].min()
        col_max = df[col].max()
        if col_max - col_min > 0:
            df[col] = (df[col] - col_min) / (col_max - col_min)
        else:
            df[col] = 0.0
        scalers[col] = (col_min, col_max)

    return df, feature_cols, scalers


def inverse_transform(values, scaler):
    """Inverse MinMax transform: val * (max - min) + min."""
    col_min, col_max = scaler
    return values * (col_max - col_min) + col_min


def build_graph(df, feature_cols):
    """
    Construct a PyG Data object from trade data.

    Graph structure (Section 3.2):
        - Nodes = countries (unique union of reporters and partners)
        - Node features = country-level: gdp, gdpcap, pop (averaged per country)
        - Edges = trade relationships
        - Edge features = subset of feature_cols relevant to edges
        - Edge target = primaryValue (trade value)

    Returns:
        data: torch_geometric.data.Data object
        country_map: Dict mapping country code -> node index
    """
    # Build country node mapping
    all_countries = sorted(set(df["reporterCode"].unique()) | set(df["partnerCode"].unique()))
    country_map = {code: idx for idx, code in enumerate(all_countries)}
    num_nodes = len(all_countries)

    # Compute node features: average country-level attributes
    node_feat_cols = ["gdp", "gdpcap", "pop"]
    node_features = np.zeros((num_nodes, len(node_feat_cols)))

    for suffix, code_col in [("_o", "reporterCode"), ("_d", "partnerCode")]:
        for country_code, idx in country_map.items():
            mask = df[code_col] == country_code
            if mask.any():
                for i, feat in enumerate(node_feat_cols):
                    col_name = feat + suffix
                    if col_name in df.columns:
                        vals = df.loc[mask, col_name].values
                        # Running average with existing
                        if node_features[idx, i] > 0:
                            node_features[idx, i] = (node_features[idx, i] + vals.mean()) / 2
                        else:
                            node_features[idx, i] = vals.mean()

    # Normalize node features to [0, 1]
    for i in range(node_features.shape[1]):
        col_min = node_features[:, i].min()
        col_max = node_features[:, i].max()
        if col_max - col_min > 0:
            node_features[:, i] = (node_features[:, i] - col_min) / (col_max - col_min)

    # Build edge index and edge features
    src_indices = df["reporterCode"].map(country_map).values
    dst_indices = df["partnerCode"].map(country_map).values
    edge_index = torch.tensor(np.stack([src_indices, dst_indices]), dtype=torch.long)

    # K-NN sparse message-passing graph to prevent over-smoothing.
    # With 203 nodes and ~40K unique pairs, the graph is nearly complete.
    # Using k-nearest neighbors by geographic distance preserves meaningful
    # structure while keeping the graph sparse enough for GNN to learn.
    k_neighbors = 15
    avg_dist = df.groupby(["reporterCode", "partnerCode"])["dist"].mean()

    msg_src_list, msg_dst_list = [], []
    for country_code in all_countries:
        idx = country_map[country_code]
        # Get distances from this country as reporter
        if country_code in avg_dist.index.get_level_values(0):
            dists = avg_dist.loc[country_code]
            nearest = dists.nsmallest(min(k_neighbors, len(dists))).index
            for partner_code in nearest:
                if partner_code in country_map:
                    msg_src_list.append(idx)
                    msg_dst_list.append(country_map[partner_code])
        # Also as partner (ensure bidirectional connectivity)
        if country_code in avg_dist.index.get_level_values(1):
            dists_in = avg_dist.xs(country_code, level=1)
            nearest_in = dists_in.nsmallest(min(k_neighbors, len(dists_in))).index
            for reporter_code in nearest_in:
                if reporter_code in country_map:
                    msg_src_list.append(country_map[reporter_code])
                    msg_dst_list.append(idx)

    # Deduplicate
    msg_pairs_set = list(set(zip(msg_src_list, msg_dst_list)))
    msg_src_arr = np.array([p[0] for p in msg_pairs_set])
    msg_dst_arr = np.array([p[1] for p in msg_pairs_set])
    msg_edge_index = torch.tensor(np.stack([msg_src_arr, msg_dst_arr]), dtype=torch.long)

    # Edge features: columns from feature_cols that are edge-level
    edge_feature_cols = [c for c in feature_cols if c in df.columns]
    edge_attr = torch.tensor(df[edge_feature_cols].values, dtype=torch.float32)

    # Edge targets
    y = torch.tensor(df["primaryValue"].values, dtype=torch.float32)

    # Node features tensor
    x = torch.tensor(node_features, dtype=torch.float32)

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
    )
    data.num_nodes = num_nodes
    data.msg_edge_index = msg_edge_index  # sparse graph for GNN message passing

    return data, country_map


def split_edges(data, df_original_years, mode="standard", test_ratio=0.2, seed=42):
    """
    Split edges into train/test sets.

    Args:
        data: PyG Data object
        df_original_years: numpy array of original (un-normalized) refYear values
        mode: "standard" for random 80/20 split, "temporal" for 2017-2021/2022 split
        test_ratio: Fraction for test set (standard mode only)
        seed: Random seed

    Returns:
        train_mask: Boolean tensor for training edges
        test_mask: Boolean tensor for test edges
    """
    num_edges = data.edge_index.shape[1]

    if mode == "temporal":
        # Train on 2017-2021, test on 2022 (Section 3.1.2f)
        years = np.asarray(df_original_years)
        test_mask = torch.tensor(years == 2022, dtype=torch.bool)
        train_mask = ~test_mask
    else:
        # Standard 80/20 random split
        rng = np.random.RandomState(seed)
        perm = rng.permutation(num_edges)
        test_size = int(num_edges * test_ratio)
        test_indices = perm[:test_size]
        train_mask = torch.ones(num_edges, dtype=torch.bool)
        train_mask[test_indices] = False
        test_mask = ~train_mask

    print(f"  Split ({mode}): {train_mask.sum().item():,} train / {test_mask.sum().item():,} test edges")
    return train_mask, test_mask


def prepare_rf_features(df, feature_cols):
    """
    Prepare tabular features and targets for Random Forest.

    Returns:
        X: numpy array of features
        y: numpy array of targets
    """
    X = df[feature_cols].values
    y = df["primaryValue"].values
    return X, y
