"""
Visualization utilities for loss curves and feature importance plots.
Reproduces Figures 4-8 of Sellami et al. (2024).
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config


def plot_loss_curve(loss_history, model_name, save_dir=config.OUTPUT_DIR):
    """
    Plot training loss convergence (Figures 4 and 5).

    Args:
        loss_history: List of per-epoch loss values
        model_name: "GCN" or "GAT"
        save_dir: Directory to save the plot
    """
    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(loss_history) + 1), loss_history, linewidth=1.5)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("MSE Loss", fontsize=12)
    plt.title(f"Loss Function Convergence During {model_name} Training", fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    path = os.path.join(save_dir, f"loss_{model_name.lower()}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved loss plot: {path}")


def plot_feature_importance(importances, model_name, save_dir=config.OUTPUT_DIR):
    """
    Plot horizontal bar chart of feature importances (Figures 6-8).

    Args:
        importances: Dict mapping feature_name -> importance score
        model_name: "RF", "GCN", or "GAT"
        save_dir: Directory to save the plot
    """
    os.makedirs(save_dir, exist_ok=True)

    # Sort by importance
    sorted_feats = sorted(importances.items(), key=lambda x: x[1])
    names = [f[0] for f in sorted_feats]
    values = [f[1] for f in sorted_feats]

    plt.figure(figsize=(8, 5))
    bars = plt.barh(names, values, color="steelblue")

    # Add value labels on bars
    for bar, val in zip(bars, values):
        plt.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                 f"{val:.4f}", va="center", fontsize=9)

    plt.xlabel("Feature Importance", fontsize=12)
    plt.title(f"{model_name} Model Feature Importance", fontsize=14)
    plt.tight_layout()

    path = os.path.join(save_dir, f"feature_importance_{model_name.lower()}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved feature importance plot: {path}")


def plot_predictions_scatter(y_true, y_pred, model_name, save_dir=config.OUTPUT_DIR):
    """Plot predicted vs actual trade values scatter plot."""
    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(8, 8))
    plt.scatter(y_true, y_pred, alpha=0.1, s=1)
    lims = [
        min(y_true.min(), y_pred.min()),
        max(np.percentile(y_true, 99), np.percentile(y_pred, 99)),
    ]
    plt.plot(lims, lims, "r--", linewidth=1, label="Perfect prediction")
    plt.xlabel("Actual Trade Value", fontsize=12)
    plt.ylabel("Predicted Trade Value", fontsize=12)
    plt.title(f"{model_name} — Predicted vs Actual", fontsize=14)
    plt.legend()
    plt.tight_layout()

    path = os.path.join(save_dir, f"scatter_{model_name.lower()}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved scatter plot: {path}")
