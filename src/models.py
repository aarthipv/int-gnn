"""
Model definitions: GCN, GAT (PyG), and Random Forest wrapper.
Implements Algorithms 1 and 2 and the RF baseline from Section 3.3.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv
from sklearn.ensemble import RandomForestRegressor

import config


class EdgePredictor(nn.Module):
    """
    MLP that predicts edge (trade) values from concatenated
    source node embedding, destination node embedding, and edge features.
    """

    def __init__(self, node_embed_dim, edge_feat_dim):
        super().__init__()
        input_dim = 2 * node_embed_dim + edge_feat_dim
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, config.HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(config.HIDDEN_DIM, config.HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(config.HIDDEN_DIM, 1),
        )

    def forward(self, z_src, z_dst, edge_attr):
        """
        Args:
            z_src: (E, D) source node embeddings for each edge
            z_dst: (E, D) destination node embeddings for each edge
            edge_attr: (E, F) edge features
        Returns:
            (E,) predicted trade values
        """
        h = torch.cat([z_src, z_dst, edge_attr], dim=-1)
        return self.mlp(h).squeeze(-1)


class GCNRegression(nn.Module):
    """
    GCN-based trade value regression model (Algorithm 1).

    Two GCNConv layers produce node embeddings, then an EdgePredictor
    MLP maps (src_embed, dst_embed, edge_features) -> trade value.
    """

    def __init__(self, in_feats, hidden_dim, edge_feat_dim):
        super().__init__()
        self.conv1 = GCNConv(in_feats, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.edge_predictor = EdgePredictor(hidden_dim, edge_feat_dim)

    def encode(self, x, edge_index):
        """Run GCN message passing to get node embeddings."""
        h = F.relu(self.conv1(x, edge_index))
        h = self.conv2(h, edge_index)
        return h

    def forward(self, x, edge_index, edge_attr, pred_edge_index=None):
        """
        Args:
            x: (N, F_node) node features
            edge_index: (2, E_full) full graph edges for message passing
            edge_attr: (E_pred, F_edge) edge features for prediction edges
            pred_edge_index: (2, E_pred) edges to predict on (if None, use edge_index)
        """
        if pred_edge_index is None:
            pred_edge_index = edge_index

        z = self.encode(x, edge_index)
        z_src = z[pred_edge_index[0]]
        z_dst = z[pred_edge_index[1]]
        return self.edge_predictor(z_src, z_dst, edge_attr)


class GATRegression(nn.Module):
    """
    GAT-based trade value regression model (Algorithm 2).

    Two GATConv layers with multi-head attention produce node embeddings,
    then an EdgePredictor MLP maps to trade values.
    """

    def __init__(self, in_feats, hidden_dim, edge_feat_dim, num_heads=config.NUM_HEADS):
        super().__init__()
        self.conv1 = GATConv(in_feats, hidden_dim, heads=num_heads, concat=True)
        # Second layer: heads=1 to collapse back to hidden_dim
        self.conv2 = GATConv(hidden_dim * num_heads, hidden_dim, heads=1, concat=False)
        self.edge_predictor = EdgePredictor(hidden_dim, edge_feat_dim)

    def encode(self, x, edge_index):
        """Run GAT message passing to get node embeddings."""
        h = F.elu(self.conv1(x, edge_index))
        h = self.conv2(h, edge_index)
        return h

    def forward(self, x, edge_index, edge_attr, pred_edge_index=None):
        """
        Args:
            x: (N, F_node) node features
            edge_index: (2, E_full) full graph edges for message passing
            edge_attr: (E_pred, F_edge) edge features for prediction edges
            pred_edge_index: (2, E_pred) edges to predict on (if None, use edge_index)
        """
        if pred_edge_index is None:
            pred_edge_index = edge_index

        z = self.encode(x, edge_index)
        z_src = z[pred_edge_index[0]]
        z_dst = z[pred_edge_index[1]]
        return self.edge_predictor(z_src, z_dst, edge_attr)


class RandomForestModel:
    """
    Wrapper around sklearn RandomForestRegressor with the paper's hyperparameters.
    RF baseline from Section 3.3.
    """

    def __init__(self):
        self.model = RandomForestRegressor(
            n_estimators=config.RF_N_ESTIMATORS,
            criterion=config.RF_CRITERION,
            max_depth=config.RF_MAX_DEPTH,
            random_state=42,
            n_jobs=-1,
        )

    def fit(self, X, y):
        # Poisson criterion requires non-negative targets
        y_clipped = y.clip(min=1e-10)
        self.model.fit(X, y_clipped)

    def predict(self, X):
        return self.model.predict(X)

    @property
    def feature_importances_(self):
        return self.model.feature_importances_
