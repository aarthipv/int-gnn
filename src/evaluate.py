"""
Evaluation metrics for trade flow prediction.
Implements the metrics from Section 4.2: MSE, MAE, R², MAPE, MPE.
"""

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def compute_metrics(y_true, y_pred, scaler=None):
    """
    Compute all evaluation metrics from the paper (Section 4.2).

    Args:
        y_true: Ground truth trade values (may be MinMax-normalized)
        y_pred: Predicted trade values (may be MinMax-normalized)
        scaler: Optional (min, max) tuple for primaryValue.
                If provided, inverse-transforms values to mUSD scale before metrics.

    Returns:
        Dict with MSE, MAE, R², MAPE, MPE
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()

    # Inverse-transform to mUSD scale if scaler provided (paper reports on mUSD)
    if scaler is not None:
        col_min, col_max = scaler
        y_true = y_true * (col_max - col_min) + col_min
        y_pred = y_pred * (col_max - col_min) + col_min

    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    # MAPE and MPE — avoid division by zero
    nonzero_mask = np.abs(y_true) > 1e-10
    if nonzero_mask.sum() > 0:
        yt = y_true[nonzero_mask]
        yp = y_pred[nonzero_mask]
        mape = np.mean(np.abs((yt - yp) / yt)) * 100
        mpe = np.mean((yt - yp) / yt) * 100
    else:
        mape = float("nan")
        mpe = float("nan")

    return {
        "MSE": mse,
        "MAE": mae,
        "R²": r2,
        "MAPE": mape,
        "MPE": mpe,
    }


def compute_gnn_feature_importance(model, data, mask, feature_names, device="cpu"):
    """
    Compute feature importance for GNN models using permutation importance
    on edge features.

    For each edge feature, shuffle it and measure the increase in MSE.

    Args:
        model: Trained GNN model
        data: PyG Data object
        mask: Boolean tensor for evaluation edges
        feature_names: List of feature names corresponding to edge_attr columns
        device: Device string

    Returns:
        Dict mapping feature_name -> importance score (normalized)
    """
    import torch

    model.eval()
    model = model.to(device)
    data_dev = data.to(device)

    edge_index_full = getattr(data_dev, 'msg_edge_index', data_dev.edge_index)
    pred_edge_index = data_dev.edge_index[:, mask]
    pred_edge_attr = data_dev.edge_attr[mask].clone()
    pred_y = data_dev.y[mask]

    # Baseline predictions
    with torch.no_grad():
        base_pred = model(data_dev.x, edge_index_full, pred_edge_attr,
                          pred_edge_index=pred_edge_index)
    base_mse = ((base_pred - pred_y) ** 2).mean().item()

    importances = {}
    for i, feat_name in enumerate(feature_names):
        # Permute feature i
        shuffled_attr = pred_edge_attr.clone()
        perm = torch.randperm(shuffled_attr.shape[0], device=device)
        shuffled_attr[:, i] = shuffled_attr[perm, i]

        with torch.no_grad():
            perm_pred = model(data_dev.x, edge_index_full, shuffled_attr,
                              pred_edge_index=pred_edge_index)
        perm_mse = ((perm_pred - pred_y) ** 2).mean().item()

        # Importance = increase in MSE when feature is shuffled
        importances[feat_name] = max(perm_mse - base_mse, 0)

    # Normalize to sum to 1
    total = sum(importances.values())
    if total > 0:
        importances = {k: v / total for k, v in importances.items()}

    return importances


def print_results_table(results, title="Results"):
    """
    Print a formatted comparison table matching Tables 4/5 of the paper.

    Args:
        results: Dict of {model_name: metrics_dict}
    """
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")

    models = list(results.keys())
    metrics = list(next(iter(results.values())).keys())

    # Header
    header = f"{'Metric':<10}"
    for m in models:
        header += f"{m:>15}"
    print(header)
    print("-" * 70)

    # Rows
    for metric in metrics:
        row = f"{metric:<10}"
        for m in models:
            val = results[m][metric]
            if abs(val) < 1:
                row += f"{val:>15.2f}"
            else:
                row += f"{val:>15.0f}"
        print(row)

    print("=" * 70)
