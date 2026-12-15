"""Residual gated graph convolution network for molecular solubility regression."""

import torch
import torch.nn.functional as F
from torch_geometric.nn import Linear, ResGatedGraphConv, global_add_pool


class ResGatedGraphConvRegression(torch.nn.Module):
    def __init__(self, num_node_features, num_edge_features=1, dim=32,
                 num_layers=3, dropout=0.15):
        super().__init__()
        self.dropout = dropout
        self.conv1 = ResGatedGraphConv(num_node_features, dim, edge_dim=num_edge_features)
        self.convs = torch.nn.ModuleList([
            ResGatedGraphConv(dim, dim, edge_dim=num_edge_features)
            for _ in range(num_layers - 1)
        ])
        self.lin1 = Linear(dim, dim)
        self.lin2 = Linear(dim, 1)

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        if batch is None:
            batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        x = F.relu(self.conv1(x.float(), edge_index.long(), edge_attr))
        for conv in self.convs:
            x = F.relu(conv(x, edge_index, edge_attr))
        x = F.relu(self.lin1(global_add_pool(x, batch)))
        return self.lin2(F.dropout(x, p=self.dropout, training=self.training))
