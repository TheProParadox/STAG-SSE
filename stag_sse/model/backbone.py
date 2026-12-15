"""STAG-SSE backbone: dual conv encoder -> fusion -> depthwise-conv position -> FiLM -> L x (temporal + graph attention).

Input (B, N, T, C) displacement and velocity streams; output tokens (B, N, T', H).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.utils.checkpoint


@dataclass
class ModelConfig:
    window_days: int = 90
    n_components: int = 2
    n_nodes: int = 13
    meta_dim: int = 4
    conv_channels: list[int] = field(default_factory=lambda: [64, 128, 256])
    conv_kernels: list[int] = field(default_factory=lambda: [5, 3, 3])
    conv_strides: list[int] = field(default_factory=lambda: [2, 1, 1])
    hidden: int = 256
    n_layers: int = 4
    n_heads: int = 8
    ffn_mult: int = 4
    dropout: float = 0.1
    layerscale_init: float = 1e-2
    edge_bias_init: float = 1.0
    grad_checkpoint: bool = False

    def feature_len(self) -> int:
        """Latent sequence length T' after the strided convolutions."""
        t = self.window_days
        for s in self.conv_strides:
            t = (t + s - 1) // s
        return t

    def to_dict(self) -> dict:
        return asdict(self)


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


class ConvEncoder(nn.Module):
    """Strided Conv1d -> GroupNorm -> GELU stack: (B, C, T) -> (B, T', channels[-1])."""

    def __init__(self, in_ch: int, channels: list[int], kernels: list[int], strides: list[int]):
        super().__init__()
        layers, c_prev = [], in_ch
        for c, k, s in zip(channels, kernels, strides):
            layers += [nn.Conv1d(c_prev, c, k, stride=s, padding=k // 2), nn.GroupNorm(1, c), nn.GELU()]
            c_prev = c
        self.net = nn.Sequential(*layers)
        self.out_ch = channels[-1]

    def forward(self, x):
        return self.net(x).transpose(1, 2).contiguous()


class FiLM(nn.Module):
    """Feature-wise linear modulation by station metadata, with a zero-initialized tanh gate."""

    def __init__(self, meta_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(meta_dim, hidden), nn.GELU(), nn.Linear(hidden, 2 * hidden))
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x, meta):                       # x: (B, T, H); meta: (B, meta_dim)
        gamma, beta = self.net(meta).chunk(2, dim=-1)
        g = torch.tanh(self.gate)
        return x * (1 + g * gamma.unsqueeze(1)) + g * beta.unsqueeze(1)


class TemporalBlock(nn.Module):
    """Pre-norm self-attention over time within each node, with LayerScale residuals."""

    def __init__(self, hidden: int, heads: int, ffn_mult: int, dropout: float, ls_init: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.attn = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(nn.Linear(hidden, ffn_mult * hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(ffn_mult * hidden, hidden))
        self.ls1 = nn.Parameter(ls_init * torch.ones(hidden))
        self.ls2 = nn.Parameter(ls_init * torch.ones(hidden))

    def forward(self, x):                             # x: (B*N, T', H)
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.ls1 * a
        return x + self.ls2 * self.ffn(self.norm2(x))


class GraphAttention(nn.Module):
    """Attention across nodes per time step: logits q.k / sqrt(d) + edge_bias * log A, non-edges masked."""

    def __init__(self, hidden: int, heads: int, dropout: float, ls_init: float, edge_bias_init: float):
        super().__init__()
        if hidden % heads:
            raise ValueError("hidden must be divisible by n_heads")
        self.h = heads
        self.dh = hidden // heads
        self.norm = nn.LayerNorm(hidden)
        self.q = nn.Linear(hidden, hidden)
        self.k = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, hidden)
        self.o = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(dropout)
        self.edge_bias = nn.Parameter(torch.tensor(float(edge_bias_init)))
        self.ls = nn.Parameter(ls_init * torch.ones(hidden))

    def forward(self, x, adj):                        # x: (B, N, T', H); adj: (B, N, N)
        b, n, t, hdim = x.shape
        h = self.norm(x).permute(0, 2, 1, 3)          # (B, T', N, H)

        def heads(proj):
            return proj(h).view(b, t, n, self.h, self.dh).permute(0, 1, 3, 2, 4)  # (B, T', heads, N, dh)

        q, k, v = heads(self.q), heads(self.k), heads(self.v)
        scores = (q @ k.transpose(-1, -2)) / (self.dh ** 0.5)
        bias = self.edge_bias * torch.log(adj.clamp(min=1e-6))
        bias = bias.masked_fill(adj <= 0, -1e4)
        scores = scores + bias[:, None, None].to(scores.dtype)
        attn = self.drop(torch.softmax(scores, dim=-1))
        out = (attn @ v).permute(0, 1, 3, 2, 4).reshape(b, t, n, hdim)
        return x + self.ls * self.o(out).permute(0, 2, 1, 3)


class STBlock(nn.Module):
    """Temporal attention followed by graph attention."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.temporal = TemporalBlock(cfg.hidden, cfg.n_heads, cfg.ffn_mult, cfg.dropout, cfg.layerscale_init)
        self.graph = GraphAttention(cfg.hidden, cfg.n_heads, cfg.dropout, cfg.layerscale_init,
                                    cfg.edge_bias_init)

    def forward(self, h, adj):
        b, n, t, d = h.shape
        h = self.temporal(h.reshape(b * n, t, d)).reshape(b, n, t, d)
        return self.graph(h, adj)


class STAGSSE(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        c = cfg.n_components
        self.disp_enc = ConvEncoder(c, cfg.conv_channels, cfg.conv_kernels, cfg.conv_strides)
        self.vel_enc = ConvEncoder(c, cfg.conv_channels, cfg.conv_kernels, cfg.conv_strides)
        hc = self.disp_enc.out_ch
        self.raw_feat_dim = 2 * hc
        self.to_hidden_disp = nn.Linear(hc, cfg.hidden)
        self.to_hidden_vel = nn.Linear(hc, cfg.hidden)
        self.fuse = nn.Linear(2 * cfg.hidden, cfg.hidden)
        self.pos = nn.Conv1d(cfg.hidden, cfg.hidden, 5, padding=2, groups=cfg.hidden)
        self.film = FiLM(cfg.meta_dim, cfg.hidden)
        self.blocks = nn.ModuleList([STBlock(cfg) for _ in range(cfg.n_layers)])
        self.out_norm = nn.LayerNorm(cfg.hidden)
        self.mask_embed = nn.Parameter(torch.zeros(cfg.hidden))

    def encode_nodes(self, disp, vel):
        """(B, N, T, C) streams -> node tokens (B, N, T', H) and raw conv features (B, N, T', 2*Hc)."""
        b, n, t, c = disp.shape
        fd = self.disp_enc(disp.reshape(b * n, t, c).transpose(1, 2))
        fv = self.vel_enc(vel.reshape(b * n, t, c).transpose(1, 2))
        raw = torch.cat([fv, fd], dim=-1)
        tokens = self.fuse(torch.cat([self.to_hidden_disp(fd), self.to_hidden_vel(fv)], dim=-1))
        tp = tokens.shape[1]
        return tokens.view(b, n, tp, -1), raw.view(b, n, tp, -1)

    def forward(self, disp, vel, adj, meta, mask=None, return_raw=False):
        """Tokens (B, N, T', H); ``mask`` (B, N, T') swaps in the mask embedding, ``return_raw`` adds conv features."""
        b, n = disp.shape[:2]
        h, raw = self.encode_nodes(disp, vel)
        tp = h.shape[2]
        if mask is not None:
            h = torch.where(mask.unsqueeze(-1), self.mask_embed.view(1, 1, 1, -1), h)
        hf = h.reshape(b * n, tp, -1)
        hf = hf + self.pos(hf.transpose(1, 2)).transpose(1, 2)
        meta_nodes = meta.unsqueeze(1).expand(b, n, meta.shape[-1]).reshape(b * n, -1)
        h = self.film(hf, meta_nodes).view(b, n, tp, -1)
        for blk in self.blocks:
            if self.cfg.grad_checkpoint and self.training:
                h = torch.utils.checkpoint.checkpoint(blk, h, adj, use_reentrant=False)
            else:
                h = blk(h, adj)
        h = self.out_norm(h)
        return (h, raw) if return_raw else h
