from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import N_NODE_FEATURES, HIDDEN_DIM, GCN_LAYERS, DROPOUT, MLP_DIM


class GraphConv(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x, adj):
        # x: [B,N,F], adj: [N,N]
        h = torch.einsum('nm,bmf->bnf', adj, x)
        h = self.lin(h)
        h = self.norm(h)
        return F.gelu(h)


class ResidualGraphBlock(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.g1 = GraphConv(dim, dim)
        self.g2 = GraphConv(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, adj):
        h = self.drop(self.g1(x, adj))
        h = self.drop(self.g2(h, adj))
        return x + h


class BrainLatSSGNetV3(nn.Module):
    def __init__(self, adjacency, n_classes=3):
        super().__init__()
        self.register_buffer('adj', torch.tensor(adjacency, dtype=torch.float32))
        self.input_proj = nn.Sequential(
            nn.Linear(N_NODE_FEATURES, HIDDEN_DIM),
            nn.LayerNorm(HIDDEN_DIM),
            nn.GELU(),
            nn.Dropout(DROPOUT * 0.5),
        )
        self.blocks = nn.ModuleList([
            ResidualGraphBlock(HIDDEN_DIM, DROPOUT) for _ in range(GCN_LAYERS)
        ])
        self.attn = nn.Sequential(
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM // 2),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM // 2, 1),
        )
        # Attention pool + mean pool + max pool.
        self.classifier = nn.Sequential(
            nn.Linear(HIDDEN_DIM * 3, MLP_DIM),
            nn.LayerNorm(MLP_DIM),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(MLP_DIM, n_classes),
        )

    def forward(self, x, return_attention=False):
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h, self.adj)

        score = self.attn(h).squeeze(-1)
        att = torch.softmax(score, dim=1)
        att_pool = (h * att.unsqueeze(-1)).sum(dim=1)
        mean_pool = h.mean(dim=1)
        max_pool = h.max(dim=1).values
        z = torch.cat([att_pool, mean_pool, max_pool], dim=1)
        logit = self.classifier(z).squeeze(-1)
        if return_attention:
            return logit, att
        return logit
