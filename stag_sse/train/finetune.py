"""Detection fine-tuning: focal loss + ``lambda_reg`` x boundary loss, encoder frozen at first.

Kept checkpoint: best validation (max window F1 over thresholds + mIoU); stops after ``early_stop_patience``.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from sklearn.metrics import precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from ..config import Config
from ..data.dataset import GraphDataset
from ..model import STAGSSE, SSEDetector, count_params
from ..model.losses import boundary_loss, focal_loss, soft_iou
from ..logging_utils import get_logger
from .common import (autocast, grad_scaler, model_config, resolve_device, seed_everything,
                     training_inputs, unwrap, wrap_parallel, write_json)

log = get_logger("train.finetune")


def balanced_loader(ds: GraphDataset, labels: np.ndarray, batch_size: int) -> DataLoader:
    """Each class contributes half of the expected sampling mass."""
    pos = labels.sum()
    w = np.where(labels == 1, 0.5 / max(pos, 1), 0.5 / max(len(labels) - pos, 1))
    sampler = WeightedRandomSampler(w, num_samples=len(labels), replacement=True)
    return DataLoader(ds, batch_size=batch_size, sampler=sampler, drop_last=True, num_workers=4,
                      pin_memory=True, persistent_workers=True, prefetch_factor=4)


@torch.no_grad()
def validate(model, loader, device, use_amp: bool) -> dict:
    model.eval()
    probs, labels, ious = [], [], []
    for disp, vel, adj, meta, y, bnd, pos in loader:
        with autocast(use_amp):
            p, reg = model(disp.to(device), vel.to(device), adj.to(device), meta.to(device))
        probs.append(p.float().cpu().numpy())
        labels.append(y.numpy())
        if pos.any():
            ious.append(soft_iou(reg.float().cpu()[pos], bnd[pos]).numpy())
    probs, labels = np.concatenate(probs), np.concatenate(labels)
    prec, rec, _ = precision_recall_curve(labels, probs)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    return {"auc": float(roc_auc_score(labels, probs)), "f1": float(f1.max()),
            "miou": float(np.concatenate(ious).mean()) if ious else 0.0}


def run_finetune(cfg: Config, from_scratch: bool = False) -> None:
    f = cfg.finetune
    seed_everything(cfg.seed)
    out = cfg.run_dir
    out.mkdir(parents=True, exist_ok=True)
    device, n_gpu = resolve_device()
    use_amp = device.type == "cuda"

    tr = training_inputs(cfg, "train")
    va = training_inputs(cfg, "valid")
    _, n_nodes, window_days, _ = tr["disp"].shape
    mcfg = model_config(cfg, window_days, n_nodes, f.backbone_dropout, f.grad_checkpoint)
    bs = f.batch_size * n_gpu
    train_dl = balanced_loader(GraphDataset(tr, True), tr["label"], bs) if f.balanced_sampling else \
        DataLoader(GraphDataset(tr, True), batch_size=bs, shuffle=True, num_workers=4, pin_memory=True)
    val_dl = DataLoader(GraphDataset(va, True), batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
    log.info("device %s x%d | AMP %s | train %s graphs (%s positive) | valid %s graphs | batch %d | "
             "balanced sampling %s", device.type, n_gpu, use_amp, f"{len(tr['label']):,}",
             f"{int(tr['label'].sum()):,}", f"{len(va['label']):,}", bs, f.balanced_sampling)

    backbone = STAGSSE(mcfg)
    if from_scratch:
        log.info("initialising the backbone randomly (no self-supervised pretraining)")
    else:
        ckpt = out / "pretrained_backbone.pth"
        if not ckpt.exists():
            raise FileNotFoundError(f"{ckpt} missing: run the 'pretrain' stage or pass --from-scratch")
        backbone.load_state_dict(torch.load(ckpt, map_location="cpu"))
        log.info("loaded pretrained backbone %s", ckpt)
    core = SSEDetector(backbone, f.head_dropout).to(device)
    model = wrap_parallel(core, n_gpu)
    log.info("detector has %.2fM parameters", count_params(core) / 1e6)

    opt = torch.optim.AdamW([
        {"params": core.head.parameters(), "lr": f.lr},
        {"params": core.backbone.parameters(), "lr": f.lr if from_scratch else f.encoder_lr},
    ], weight_decay=f.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=f.plateau_factor,
                                                       patience=f.plateau_patience)
    scaler = grad_scaler(use_amp)

    best_score, best, patience = -1.0, {}, 0
    for ep in range(f.epochs):
        frozen = (not from_scratch) and ep < f.freeze_encoder_epochs
        for prm in core.backbone.parameters():
            prm.requires_grad = not frozen
        model.train()
        t0, total = time.time(), 0.0
        for disp, vel, adj, meta, y, bnd, pos in train_dl:
            disp, vel, adj, meta, y, bnd, pos = (x.to(device, non_blocking=True)
                                                 for x in (disp, vel, adj, meta, y, bnd, pos))
            with autocast(use_amp):
                prob, reg = model(disp, vel, adj, meta)
            prob, reg = prob.float(), reg.float()
            loss = (focal_loss(prob, y, f.pos_weight, f.focal_alpha, f.focal_gamma)
                    + f.lambda_reg * boundary_loss(reg, bnd, pos, f.iou_weight))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), f.grad_clip)
            scaler.step(opt)
            scaler.update()
            total += loss.item()

        stats = validate(model, val_dl, device, use_amp)
        score = stats["f1"] + stats["miou"]
        sched.step(score)
        improved = score > best_score
        log.info("epoch %d/%d | loss %.4f | val AUC %.4f | val F1 %.4f | val mIoU %.4f | score %.4f | "
                 "encoder %s | lr %.1e/%.1e | %.0fs%s", ep + 1, f.epochs, total / len(train_dl),
                 stats["auc"], stats["f1"], stats["miou"], score, "frozen" if frozen else "trainable",
                 opt.param_groups[0]["lr"], opt.param_groups[1]["lr"], time.time() - t0,
                 " | saved best model" if improved else "")
        if improved:
            best_score, best, patience = score, {**stats, "epoch": ep + 1}, 0
            torch.save(unwrap(model).state_dict(), out / "best_model.pth")
            write_json(out / "best_config.json", {"ModelConfig": mcfg.to_dict(), "head_dropout": f.head_dropout,
                                                  "from_scratch": from_scratch, "best_val": best})
        else:
            patience += 1
            if patience >= f.early_stop_patience:
                log.info("early stopping: no improvement for %d epochs", patience)
                break

    log.info("fine-tuning finished | best epoch %s | val F1 %.4f | val mIoU %.4f | %s", best.get("epoch"),
             best.get("f1", float("nan")), best.get("miou", float("nan")), out / "best_model.pth")
