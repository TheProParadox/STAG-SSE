"""Self-supervised pretraining: masked centre spans (and whole centres) predicted from context.

Masking ramps up over ``curriculum_ramp`` of the epochs; the plateau epoch with the lowest training
InfoNCE (train + valid windows) is saved.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import Config
from ..data.dataset import GraphDataset
from ..model import STAGSSE, GroupedVectorQuantizer, SSLHead, count_params
from ..logging_utils import get_logger
from .common import (autocast, grad_scaler, model_config, resolve_device, seed_everything,
                     training_inputs, unwrap, wrap_parallel, write_json)

log = get_logger("train.pretrain")


def build_mask(b: int, n: int, t_len: int, time_frac: float, span: int, full_center_prob: float,
               device) -> torch.Tensor:
    """(B, N, T') bool mask; True only on node 0."""
    mask = torch.zeros(b, n, t_len, dtype=torch.bool, device=device)
    center = mask[:, 0]
    n_spans = max(1, int(time_frac * t_len / span))
    starts = torch.randint(0, max(1, t_len - span), (b, n_spans), device=device)
    pos = (starts.unsqueeze(-1) + torch.arange(span, device=device)).clamp(max=t_len - 1).reshape(b, -1)
    center.scatter_(1, pos, True)
    if full_center_prob > 0:
        center[torch.rand(b, device=device) < full_center_prob] = True
    return mask


def run_pretrain(cfg: Config) -> None:
    p = cfg.pretrain
    seed_everything(cfg.seed)
    out = cfg.run_dir
    out.mkdir(parents=True, exist_ok=True)
    device, n_gpu = resolve_device()
    use_amp = device.type == "cuda"

    parts = [training_inputs(cfg, s) for s in ("train", "valid")]
    data = {k: np.concatenate([d[k] for d in parts]) for k in ("disp", "vel", "adj", "meta")}
    del parts
    _, n_nodes, window_days, _ = data["disp"].shape
    mcfg = model_config(cfg, window_days, n_nodes, p.dropout, p.grad_checkpoint)

    loader = DataLoader(GraphDataset(data, with_targets=False), batch_size=p.batch_size * n_gpu,
                        shuffle=True, drop_last=True, num_workers=8, pin_memory=True,
                        persistent_workers=True, prefetch_factor=4)
    backbone = STAGSSE(mcfg).to(device)
    quant = GroupedVectorQuantizer(backbone.raw_feat_dim, p.quantizer_groups, p.quantizer_codes,
                                   p.quantizer_code_dim, p.gumbel_temp_start, p.gumbel_temp_end).to(device)
    ssl = SSLHead(mcfg.hidden, quant.out_dim, n_negatives=p.n_negatives, temp=p.infonce_temp).to(device)
    model = wrap_parallel(backbone, n_gpu)
    log.info("device %s x%d | AMP %s | %s unlabeled graphs | N=%d nodes | T=%d -> T'=%d | "
             "batch %d | %d steps/epoch | backbone %.2fM parameters", device.type, n_gpu, use_amp,
             f"{len(loader.dataset):,}", n_nodes, window_days, mcfg.feature_len(), p.batch_size * n_gpu,
             len(loader), count_params(backbone) / 1e6)

    params = list(backbone.parameters()) + list(quant.parameters()) + list(ssl.parameters())
    opt = torch.optim.AdamW(params, lr=p.lr, weight_decay=p.weight_decay)
    scaler = grad_scaler(use_amp)
    total = p.epochs * len(loader)
    warmup = int(p.warmup_frac * total)

    def lr_factor(step: int) -> float:
        """Linear warmup, then cosine decay to zero."""
        if step < warmup:
            return step / max(1, warmup)
        return 0.5 * (1 + np.cos(np.pi * (step - warmup) / max(1, total - warmup)))

    t_len, step, best = mcfg.feature_len(), 0, float("inf")
    for ep in range(p.epochs):
        for module in (model, quant, ssl):
            module.train()
        frac = ep / max(1, p.epochs - 1)
        ramp = min(1.0, frac / max(1e-6, p.curriculum_ramp))
        time_frac = p.mask_time_start + (p.mask_time_end - p.mask_time_start) * ramp
        center_prob = p.mask_center_start + (p.mask_center_end - p.mask_center_start) * ramp
        quant.set_temperature(frac)
        sums = {"ctr": 0.0, "div": 0.0, "ppl": 0.0}
        t0 = time.time()
        for it, (disp, vel, adj, meta) in enumerate(loader, start=1):
            for g in opt.param_groups:
                g["lr"] = p.lr * lr_factor(step)
            disp, vel, adj, meta = (x.to(device, non_blocking=True) for x in (disp, vel, adj, meta))
            mask = build_mask(disp.shape[0], disp.shape[1], t_len, time_frac, p.mask_span, center_prob, device)
            with autocast(use_amp):
                tokens, raw = model(disp, vel, adj, meta, mask=mask, return_raw=True)
                q, div, ppl = quant(raw[:, 0].reshape(-1, raw.shape[-1]))
                ctr = ssl(tokens[:, 0].reshape(-1, tokens.shape[-1]), q.detach(), mask[:, 0].reshape(-1))
                loss = ctr + p.diversity_weight * div
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, p.grad_clip)
            scaler.step(opt)
            scaler.update()
            step += 1
            for key, value in (("ctr", ctr), ("div", div), ("ppl", ppl)):
                sums[key] += value.item()
            if it % max(1, len(loader) // 10) == 0:
                log.info("epoch %d/%d step %d/%d | ctr %.4f | div %.4f | lr %.2e", ep + 1, p.epochs, it,
                         len(loader), sums["ctr"] / it, sums["div"] / it, opt.param_groups[0]["lr"])
        nb = len(loader)
        ctr_ep = sums["ctr"] / nb
        on_plateau = ramp >= 1.0
        improved = on_plateau and ctr_ep < best
        log.info("epoch %d/%d done | ctr %.4f | div %.4f | perplexity %.1f | mask_time %.2f | "
                 "mask_center %.2f | plateau %s | %.0fs%s", ep + 1, p.epochs, ctr_ep, sums["div"] / nb,
                 sums["ppl"] / nb, time_frac, center_prob, on_plateau, time.time() - t0,
                 " | saved best backbone" if improved else "")
        if improved:
            best = ctr_ep
            torch.save(unwrap(model).state_dict(), out / "pretrained_backbone.pth")

    torch.save(unwrap(model).state_dict(), out / "pretrained_backbone_last.pth")
    if best == float("inf"):
        log.warning("no plateau epoch was reached; using the last epoch as the pretrained backbone")
        torch.save(unwrap(model).state_dict(), out / "pretrained_backbone.pth")
    write_json(out / "pretrain_config.json", {"ModelConfig": mcfg.to_dict(), "best_ctr": best})
    log.info("pretraining finished | best plateau contrastive loss %.4f | %s", best, out / "pretrained_backbone.pth")
