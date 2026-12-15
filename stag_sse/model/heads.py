"""Pretraining and detection heads."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import STAGSSE


class SSLHead(nn.Module):
    """InfoNCE at masked centre positions; negatives are drawn uniformly from centre positions only."""

    def __init__(self, hidden: int, quant_dim: int, proj_dim: int = 256, n_negatives: int = 50,
                 temp: float = 0.1):
        super().__init__()
        self.pred_proj = nn.Linear(hidden, proj_dim)
        self.target_proj = nn.Linear(quant_dim, proj_dim)
        self.n_negatives = n_negatives
        self.temp = temp

    def forward(self, tokens, quant, mask):
        """tokens (M, H), quant (M, Q), mask (M,) bool, all flattened over center positions."""
        c = F.normalize(self.pred_proj(tokens), dim=-1)
        q = F.normalize(self.target_proj(quant), dim=-1)
        idx = mask.reshape(-1)
        if idx.sum() == 0:
            return c.new_zeros(())
        c_m, q_pos = c[idx], q[idx]
        neg = q[torch.randint(0, c.shape[0], (c_m.shape[0], self.n_negatives), device=c.device)]
        logits = torch.cat([(c_m * q_pos).sum(-1, keepdim=True),
                            torch.einsum("mp,mnp->mn", c_m, neg)], dim=1) / self.temp
        return F.cross_entropy(logits, torch.zeros(c_m.shape[0], dtype=torch.long, device=c.device))


class DetectionHead(nn.Module):
    """Attention pooling over the center tokens -> P(SSE) and ordered relative boundaries."""

    def __init__(self, hidden: int, dropout: float = 0.3):
        super().__init__()
        self.attn_score = nn.Linear(hidden, 1)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.fc_cls = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
                                    nn.Linear(hidden // 2, 1))
        self.fc_reg = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
                                    nn.Linear(hidden // 2, 2))

    def forward(self, tokens):                        # tokens: (B, T', H) of the center node
        w = torch.softmax(self.attn_score(tokens), dim=1)
        pooled = self.drop(self.norm((w * tokens).sum(dim=1)))
        prob = torch.sigmoid(self.fc_cls(pooled)).squeeze(-1)
        reg = torch.sigmoid(self.fc_reg(pooled))
        s, e = reg[:, 0], reg[:, 1]
        return prob, torch.stack([torch.minimum(s, e), torch.maximum(s, e)], dim=1)


class SSEDetector(nn.Module):
    """Backbone + detection head; only the center node (index 0) is read out."""

    def __init__(self, backbone: STAGSSE, dropout: float = 0.3):
        super().__init__()
        self.backbone = backbone
        self.head = DetectionHead(backbone.cfg.hidden, dropout)

    def forward(self, disp, vel, adj, meta):
        return self.head(self.backbone(disp, vel, adj, meta)[:, 0])
