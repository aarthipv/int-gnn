"""
Training loops for GNN models and Random Forest.
Implements the training procedures from Section 3.3 and Algorithms 1-2.
"""

import time
import numpy as np
import torch
import torch.nn as nn

import config


def train_gnn(model, data, train_mask, num_epochs=config.NUM_EPOCHS,
              lr=config.LEARNING_RATE, batch_size=config.BATCH_SIZE,
              device="cpu"):
    """
    Train a GNN model (GCN or GAT) for edge regression.

    Uses mini-batch training over edges with MSE loss and Adam optimizer
    as specified in Table 3.

    Args:
        model: GCNRegression or GATRegression instance
        data: PyG Data object
        train_mask: Boolean tensor selecting training edges
        num_epochs: Number of training epochs
        lr: Learning rate
        batch_size: Edges per mini-batch
        device: 'cpu' or 'cuda'

    Returns:
        loss_history: List of per-epoch average losses
    """
    model = model.to(device)
    data = data.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    # Sparse message-passing graph (prevents over-smoothing)
    edge_index_full = getattr(data, 'msg_edge_index', data.edge_index)

    # Training edges
    train_indices = torch.where(train_mask.to(device))[0]
    train_edge_index = data.edge_index[:, train_mask]
    train_edge_attr = data.edge_attr[train_mask]
    train_y = data.y[train_mask].to(device)

    num_train = train_indices.shape[0]
    loss_history = []

    model.train()
    for epoch in range(num_epochs):
        # Shuffle training edges each epoch
        perm = torch.randperm(num_train, device=device)
        epoch_loss = 0.0
        num_batches = 0

        for start in range(0, num_train, batch_size):
            end = min(start + batch_size, num_train)
            batch_idx = perm[start:end]

            # Batch edges and features
            batch_edge_index = train_edge_index[:, batch_idx]
            batch_edge_attr = train_edge_attr[batch_idx]
            batch_y = train_y[batch_idx]

            optimizer.zero_grad()

            # Forward: use full graph for message passing, predict on batch edges
            pred = model(data.x, edge_index_full, batch_edge_attr,
                         pred_edge_index=batch_edge_index)

            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        avg_loss = epoch_loss / max(num_batches, 1)
        loss_history.append(avg_loss)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"    Epoch {epoch+1:3d}/{num_epochs} — Loss: {avg_loss:.6f}")

    return loss_history


@torch.no_grad()
def predict_gnn(model, data, mask, batch_size=config.BATCH_SIZE, device="cpu"):
    """
    Generate predictions for edges selected by mask.

    Returns:
        predictions: numpy array of predicted trade values
        targets: numpy array of actual trade values
    """
    model = model.to(device)
    model.eval()
    data = data.to(device)

    edge_index_full = getattr(data, 'msg_edge_index', data.edge_index)
    pred_edge_index = data.edge_index[:, mask]
    pred_edge_attr = data.edge_attr[mask]
    pred_y = data.y[mask]

    num_edges = pred_edge_index.shape[1]
    all_preds = []

    for start in range(0, num_edges, batch_size):
        end = min(start + batch_size, num_edges)
        batch_edge_index = pred_edge_index[:, start:end]
        batch_edge_attr = pred_edge_attr[start:end]

        pred = model(data.x, edge_index_full, batch_edge_attr,
                     pred_edge_index=batch_edge_index)
        all_preds.append(pred.cpu().numpy())

    predictions = np.concatenate(all_preds)
    targets = pred_y.cpu().numpy()
    return predictions, targets


def train_rf(rf_model, X_train, y_train):
    """Train the Random Forest model."""
    print("    Training Random Forest...")
    start = time.time()
    rf_model.fit(X_train, y_train)
    elapsed = time.time() - start
    print(f"    RF training completed in {elapsed:.1f}s")
    return rf_model


def predict_rf(rf_model, X):
    """Generate RF predictions."""
    return rf_model.predict(X)
