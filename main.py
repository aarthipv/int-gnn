"""
Main entry point for the GNN International Trade Flow Prediction pipeline.
Implements the full experimental setup from Sellami et al. (2024).

Usage:
    python main.py [--sample_size N] [--feature_set A|B] [--split_mode standard|temporal]
                   [--model rf|gcn|gat|all] [--epochs N] [--data_path PATH]
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src.data_loader import load_or_generate_data
from src.preprocessing import (
    preprocess_features,
    build_graph,
    split_edges,
    prepare_rf_features,
)
from src.models import GCNRegression, GATRegression, RandomForestModel
from src.train import train_gnn, predict_gnn, train_rf, predict_rf
from src.evaluate import (
    compute_metrics,
    compute_gnn_feature_importance,
    print_results_table,
)
from src.utils import plot_loss_curve, plot_feature_importance, plot_predictions_scatter


def parse_args():
    parser = argparse.ArgumentParser(
        description="GNN-based International Trade Flow Prediction"
    )
    parser.add_argument("--sample_size", type=int, default=config.DEFAULT_SAMPLE_SIZE,
                        help="Number of synthetic trade records to generate")
    parser.add_argument("--feature_set", choices=["A", "B"], default="B",
                        help="Feature set: A (GDP) or B (GDPcap+Pop)")
    parser.add_argument("--split_mode", choices=["standard", "temporal"], default="standard",
                        help="Train/test split strategy")
    parser.add_argument("--model", choices=["rf", "gcn", "gat", "all"], default="all",
                        help="Which model(s) to train")
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS,
                        help="Number of training epochs for GNN models")
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE,
                        help="Mini-batch size for GNN training")
    parser.add_argument("--data_path", type=str, default=None,
                        help="Path to real trade data CSV (optional)")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Device: 'cpu' or 'cuda' or 'mps'")
    return parser.parse_args()


def run_rf_experiment(df, feature_cols, train_mask_np, test_mask_np):
    """Train and evaluate Random Forest."""
    print("\n--- Random Forest ---")
    X, y = prepare_rf_features(df, feature_cols)
    X_train, y_train = X[train_mask_np], y[train_mask_np]
    X_test, y_test = X[test_mask_np], y[test_mask_np]

    rf = RandomForestModel()
    train_rf(rf, X_train, y_train)

    y_pred = predict_rf(rf, X_test)
    metrics = compute_metrics(y_test, y_pred)

    # Feature importance
    importances = dict(zip(feature_cols, rf.feature_importances_))
    plot_feature_importance(importances, "RF")
    plot_predictions_scatter(y_test, y_pred, "RF")

    return metrics, importances


def run_gnn_experiment(model_class, model_name, data, train_mask, test_mask,
                       feature_cols, args):
    """Train and evaluate a GNN model (GCN or GAT)."""
    print(f"\n--- {model_name} ---")

    node_feat_dim = data.x.shape[1]
    edge_feat_dim = data.edge_attr.shape[1]

    if model_name == "GAT":
        model = model_class(node_feat_dim, config.HIDDEN_DIM, edge_feat_dim,
                            num_heads=config.NUM_HEADS)
    else:
        model = model_class(node_feat_dim, config.HIDDEN_DIM, edge_feat_dim)

    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Train
    loss_history = train_gnn(
        model, data, train_mask,
        num_epochs=args.epochs,
        lr=config.LEARNING_RATE,
        batch_size=args.batch_size,
        device=args.device,
    )
    plot_loss_curve(loss_history, model_name)

    # Evaluate
    y_pred, y_true = predict_gnn(model, data, test_mask,
                                  batch_size=args.batch_size,
                                  device=args.device)
    metrics = compute_metrics(y_true, y_pred)
    plot_predictions_scatter(y_true, y_pred, model_name)

    # Feature importance (permutation-based)
    importances = compute_gnn_feature_importance(
        model, data, test_mask, feature_cols, device=args.device
    )
    plot_feature_importance(importances, model_name)

    return metrics, importances


def main():
    args = parse_args()
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("  GNN International Trade Flow Prediction")
    print("  Based on Sellami et al. (2024)")
    print("=" * 70)
    print(f"  Feature set:  {'B (CmdCode+Year+Dist+GDPcap+Pop)' if args.feature_set == 'B' else 'A (CmdCode+Year+Dist+GDP)'}")
    print(f"  Split mode:   {args.split_mode}")
    print(f"  Model(s):     {args.model}")
    print(f"  Sample size:  {args.sample_size:,}")
    print(f"  Epochs:       {args.epochs}")
    print(f"  Device:       {args.device}")
    print()

    # Auto-detect MPS on Apple Silicon
    if args.device == "cpu" and torch.backends.mps.is_available():
        print("  (MPS backend available — use --device mps to enable)")

    # Step 1: Load data
    print("Step 1: Loading data...")
    df = load_or_generate_data(data_path=args.data_path, sample_size=args.sample_size)

    # Step 2: Preprocess
    print("\nStep 2: Preprocessing...")
    # Preserve original years before normalization (needed for temporal split)
    original_years = df["refYear"].values.copy()
    df_processed, feature_cols, scalers = preprocess_features(df, args.feature_set)
    print(f"  Feature columns: {feature_cols}")

    # Step 3: Build graph
    print("\nStep 3: Building graph...")
    t0 = time.time()
    graph_data, country_map = build_graph(df_processed, feature_cols)
    print(f"  Nodes: {graph_data.num_nodes:,}")
    print(f"  Edges: {graph_data.edge_index.shape[1]:,}")
    print(f"  Node features: {graph_data.x.shape}")
    print(f"  Edge features: {graph_data.edge_attr.shape}")
    print(f"  Graph built in {time.time()-t0:.1f}s")

    # Step 4: Split
    print("\nStep 4: Splitting edges...")
    train_mask, test_mask = split_edges(graph_data, original_years, mode=args.split_mode)
    train_mask_np = train_mask.numpy()
    test_mask_np = test_mask.numpy()

    # Step 5: Train and evaluate models
    print("\nStep 5: Training and evaluation...")
    results = {}
    models_to_run = ["rf", "gcn", "gat"] if args.model == "all" else [args.model]

    for model_name in models_to_run:
        t0 = time.time()

        if model_name == "rf":
            metrics, importances = run_rf_experiment(
                df_processed, feature_cols, train_mask_np, test_mask_np
            )
        elif model_name == "gcn":
            metrics, importances = run_gnn_experiment(
                GCNRegression, "GCN", graph_data, train_mask, test_mask,
                feature_cols, args
            )
        elif model_name == "gat":
            metrics, importances = run_gnn_experiment(
                GATRegression, "GAT", graph_data, train_mask, test_mask,
                feature_cols, args
            )

        results[model_name.upper()] = metrics
        elapsed = time.time() - t0
        print(f"  {model_name.upper()} completed in {elapsed:.1f}s")

    # Step 6: Print comparison table
    split_label = "Standard 80/20" if args.split_mode == "standard" else "Temporal (2017-2021 / 2022)"
    feat_label = " + ".join(feature_cols)
    print_results_table(results, title=f"Model Comparison — {split_label}\nFeatures: {feat_label}")

    print(f"\nPlots saved to {config.OUTPUT_DIR}/")
    print("Done.")


if __name__ == "__main__":
    main()
