"""Grouped cosine vector quantizer with hard Gumbel-softmax; discrete pretraining targets.

Logits use a learnable scale (init 15) divided by a scheduled temperature (Gumbel tau = 1); a diversity
loss keeps codes in use. Pretraining detaches the targets, so the quantizer learns from the diversity loss only.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupedVectorQuantizer(nn.Module):
    def __init__(self, in_dim: int, groups: int = 4, codes: int = 256, code_dim: int = 64,
                 temp_start: float = 1.5, temp_end: float = 0.7):
        super().__init__()
        self.groups, self.codes, self.code_dim = groups, codes, code_dim
        self.temp_start, self.temp_end = temp_start, temp_end
        self.temp = temp_start
        self.proj = nn.Linear(in_dim, groups * code_dim)
        self.codebook = nn.Parameter(torch.randn(groups, codes, code_dim) * 0.1)
        self.out_dim = groups * code_dim
        self.logit_scale = nn.Parameter(torch.log(torch.tensor(15.0)))

    def set_temperature(self, frac: float) -> None:
        """Linear temperature schedule; ``frac`` is the fraction of training completed."""
        self.temp = self.temp_start + (self.temp_end - self.temp_start) * frac

    def forward(self, x):
        """x: (..., in_dim) -> quantized (..., G*D), diversity loss, codebook perplexity."""
        shape = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1])
        n = x.shape[0]
        proj = F.normalize(self.proj(x).float().view(n, self.groups, self.code_dim), dim=-1)
        cb = F.normalize(self.codebook, dim=-1)
        logits = torch.einsum("ngd,gvd->ngv", proj, cb) * self.logit_scale.exp().clamp(max=100.0)
        logits = logits / max(self.temp, 1e-4)
        if self.training:
            probs = F.gumbel_softmax(logits, tau=1.0, hard=True, dim=-1)
        else:
            probs = torch.zeros_like(logits).scatter_(-1, logits.argmax(dim=-1, keepdim=True), 1.0)
        quant = torch.einsum("ngv,gvd->ngd", probs, cb).reshape(*shape, self.out_dim)

        avg = F.softmax(logits, dim=-1).mean(dim=0)
        entropy = -(avg * (avg + 1e-9).log()).sum(dim=-1)
        diversity = (1.0 - entropy / torch.log(torch.tensor(float(self.codes), device=x.device))).mean()
        with torch.no_grad():
            perplexity = torch.exp(entropy).mean()
        return quant, diversity, perplexity
