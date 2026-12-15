"""Shape and gradient tests for the network on a tiny configuration."""
import torch

from stag_sse.model import STAGSSE, GroupedVectorQuantizer, ModelConfig, SSEDetector, SSLHead
from stag_sse.model.losses import boundary_loss, focal_loss, soft_iou
from stag_sse.train.pretrain import build_mask


def tiny_config(**kw):
    return ModelConfig(window_days=16, n_nodes=3, conv_channels=[8, 16, 16], hidden=16,
                       n_layers=1, n_heads=2, **kw)


def inputs(b=4, cfg=None):
    cfg = cfg or tiny_config()
    disp = torch.randn(b, cfg.n_nodes, cfg.window_days, 2)
    adj = torch.eye(cfg.n_nodes).expand(b, -1, -1).clone()
    adj[:, 0, 1] = adj[:, 1, 0] = 0.5
    return disp, torch.randn_like(disp), adj, torch.randn(b, 4)


def test_feature_length_matches_backbone_output():
    cfg = tiny_config()
    tokens, raw = STAGSSE(cfg)(*inputs(cfg=cfg), return_raw=True)
    assert tokens.shape == (4, cfg.n_nodes, cfg.feature_len(), cfg.hidden)
    assert raw.shape[:3] == tokens.shape[:3]


def test_detector_outputs_probabilities_and_ordered_boundaries():
    det = SSEDetector(STAGSSE(tiny_config())).eval()
    prob, reg = det(*inputs())
    assert prob.shape == (4,) and torch.all((prob >= 0) & (prob <= 1))
    assert reg.shape == (4, 2) and torch.all(reg[:, 0] <= reg[:, 1])


def test_finetune_losses_backpropagate():
    det = SSEDetector(STAGSSE(tiny_config()))
    prob, reg = det(*inputs())
    y = torch.tensor([1.0, 0.0, 1.0, 0.0])
    bnd = torch.tensor([[0.2, 0.6], [-1, -1], [0.0, 1.0], [-1, -1]])
    loss = focal_loss(prob, y, 4.0) + 0.4 * boundary_loss(reg, bnd, y.bool())
    loss.backward()
    assert torch.isfinite(loss)
    assert soft_iou(torch.tensor([[0.0, 0.5]]), torch.tensor([[0.0, 0.5]])).item() > 0.99


def test_pretraining_step_runs():
    cfg = tiny_config()
    backbone = STAGSSE(cfg)
    quant = GroupedVectorQuantizer(backbone.raw_feat_dim, groups=2, codes=8, code_dim=4)
    ssl = SSLHead(cfg.hidden, quant.out_dim, proj_dim=8, n_negatives=5)
    disp, vel, adj, meta = inputs(cfg=cfg)
    mask = build_mask(4, cfg.n_nodes, cfg.feature_len(), 0.5, 2, 0.0, "cpu")
    assert mask[:, 1:].sum() == 0 and mask[:, 0].any()
    tokens, raw = backbone(disp, vel, adj, meta, mask=mask, return_raw=True)
    q, div, _ = quant(raw[:, 0].reshape(-1, raw.shape[-1]))
    loss = ssl(tokens[:, 0].reshape(-1, cfg.hidden), q.detach(), mask[:, 0].reshape(-1)) + div
    loss.backward()
    assert torch.isfinite(loss)
