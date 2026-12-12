from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.datasets.cifar_gpu import GPUCIFARData
from src.losses.distill import SelfDistillLoss
from src.models.resnet_cifar import ResNet18CIFAR
from src.optim.sam import SAM, disable_bn_running_stats
from src.utils.seed import set_seed


def build_model_from_config(cfg: Dict[str, Any], num_classes: int) -> ResNet18CIFAR:
    """根据配置字典实例化 CIFAR ResNet-18 模型。"""
    model_cfg = cfg.get("model", {})
    attn_type = model_cfg.get("attn_type", None)
    use_self_distill = bool(model_cfg.get("use_self_distill", False))
    return ResNet18CIFAR(
        num_classes=num_classes,
        attn_type=attn_type,
        use_self_distill=use_self_distill,
    )


def _compute_lr(epoch: int, total_epochs: int, base_lr: float) -> float:
    """余弦退火 + 线性预热学习率（E>=20 用 2 个 epoch，否则 1 个）。"""
    warmup_epochs = 2 if total_epochs >= 20 else 1
    if epoch < warmup_epochs:
        return base_lr * float(epoch + 1) / float(warmup_epochs)
    denom = max(1, total_epochs - warmup_epochs)
    progress = float(epoch - warmup_epochs) / float(denom)
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * progress))


def _set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for pg in optimizer.param_groups:
        pg["lr"] = lr


@torch.no_grad()
def evaluate(
    model: nn.Module,
    data: GPUCIFARData,
    eval_batch_size: int = 256,
    amp_dtype: torch.dtype = torch.bfloat16,
    use_amp: bool = True,
    return_logits: bool = False,
) -> Tuple[float, float, float, Optional[np.ndarray]]:
    """在测试集上评测（使用 float32 logits 计算与累计测试损失）。"""
    model.eval()
    device = data.device
    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    correct_top1 = torch.zeros((), device=device, dtype=torch.int64)
    correct_top5 = torch.zeros((), device=device, dtype=torch.int64)
    logits_list: List[torch.Tensor] = []

    for xb, yb in data.iter_test(batch_size=eval_batch_size, dtype=amp_dtype if use_amp else torch.float32):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model(xb, return_aux=False)
        logits_f32 = out.float()
        total_loss += F.cross_entropy(logits_f32, yb, reduction="sum")

        # Top-1 & Top-5
        _, pred5 = logits_f32.topk(5, dim=1, largest=True, sorted=True)
        correct_mat = pred5.eq(yb.view(-1, 1).expand_as(pred5))
        correct_top1 += correct_mat[:, :1].sum()
        correct_top5 += correct_mat.sum()

        if return_logits:
            logits_list.append(logits_f32.half().cpu())

    n_test = data.num_test
    avg_loss = float(total_loss.item()) / float(n_test)
    top1 = 100.0 * float(correct_top1.item()) / float(n_test)
    top5 = 100.0 * float(correct_top5.item()) / float(n_test)
    logits_np = torch.cat(logits_list, dim=0).numpy() if return_logits else None
    return avg_loss, top1, top5, logits_np


def train_experiment(
    cfg: Dict[str, Any],
    output_dir: str | Path,
    data_root: str | Path = "./data",
    resume: bool = True,
    max_iters_per_epoch: Optional[int] = None,
    shared_data: Optional[GPUCIFARData] = None,
) -> Dict[str, Any]:
    """执行单个实验配置的完整训练、评测与产物落盘。"""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_name: str = cfg.get("run_name", out_dir.name)
    seed: int = int(cfg.get("seed", 1))
    set_seed(seed)

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_cfg = cfg.get("train", {})
    total_epochs: int = int(train_cfg.get("epochs", 30))
    batch_size: int = int(train_cfg.get("batch_size", 128))
    eval_batch_size: int = int(train_cfg.get("eval_batch_size", 256))
    base_lr: float = float(train_cfg.get("lr", 0.1))
    momentum: float = float(train_cfg.get("momentum", 0.9))
    weight_decay: float = float(train_cfg.get("weight_decay", 5e-4))
    nesterov: bool = bool(train_cfg.get("nesterov", True))
    label_smoothing: float = float(train_cfg.get("label_smoothing", 0.1))

    precision: str = str(train_cfg.get("precision", "bf16")).lower()
    channels_last: bool = bool(train_cfg.get("channels_last", True))

    use_amp = precision in ("bf16", "fp16") and device.type == "cuda"
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    use_scaler = precision == "fp16" and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    scaler2 = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model_cfg = cfg.get("model", {})
    use_self_distill: bool = bool(model_cfg.get("use_self_distill", False))
    distill_temp: float = float(model_cfg.get("distill_temp", 4.0))
    distill_lambda: float = float(model_cfg.get("distill_lambda", 0.5))

    optim_cfg = cfg.get("optim", {})
    use_sam: bool = bool(optim_cfg.get("use_sam", False))
    sam_rho: float = float(optim_cfg.get("sam_rho", 0.05))

    dataset_name: str = str(cfg.get("dataset", "cifar100")).lower()

    # 若已完成且无需重跑，直接返回
    final_path = out_dir / "final.json"
    logits_path = out_dir / "test_logits.npy"
    last_ckpt_path = out_dir / "last.pt"
    metrics_path = out_dir / "metrics.json"

    if resume and final_path.exists() and logits_path.exists() and last_ckpt_path.exists():
        with final_path.open("r", encoding="utf-8") as f:
            existing_final = json.load(f)
        if not existing_final.get("failed", False) and int(existing_final.get("epochs_completed", 0)) >= total_epochs:
            return existing_final

    # 加载 GPU 常驻数据
    if shared_data is not None and shared_data.dataset_name == dataset_name:
        data = shared_data
    else:
        data = GPUCIFARData(
            dataset_name=dataset_name,
            data_root=data_root,
            device=device,
            channels_last=channels_last,
        )

    model = build_model_from_config(cfg, num_classes=data.num_classes).to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)

    criterion = SelfDistillLoss(
        label_smoothing=label_smoothing,
        temperature=distill_temp,
        distill_lambda=distill_lambda if use_self_distill else 0.0,
    ).to(device)

    if use_sam:
        optimizer: torch.optim.Optimizer = SAM(
            model.parameters(),
            torch.optim.SGD,
            rho=sam_rho,
            lr=base_lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
        )
    else:
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=base_lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
        )

    start_epoch = 0
    metrics_history: List[Dict[str, Any]] = []
    elapsed_prev = 0.0

    if resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if use_scaler and "scaler_state_dict" in ckpt and ckpt["scaler_state_dict"] is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        metrics_history = list(ckpt.get("metrics_history", []))
        elapsed_prev = float(ckpt.get("elapsed_sec", 0.0))

    t_start_session = time.perf_counter()
    failed = False
    fail_reason = ""

    for epoch in range(start_epoch, total_epochs):
        t_ep0 = time.perf_counter()
        lr = _compute_lr(epoch, total_epochs, base_lr)
        _set_optimizer_lr(optimizer, lr)

        model.train()
        ce_sum = torch.zeros((), device=device, dtype=torch.float32)
        distill_sum = torch.zeros((), device=device, dtype=torch.float32)
        total_sum = torch.zeros((), device=device, dtype=torch.float32)
        correct_sum = torch.zeros((), device=device, dtype=torch.int64)
        sample_count = 0

        for step_idx, (xb, yb) in enumerate(
            data.iter_train(batch_size=batch_size, dtype=amp_dtype if use_amp else torch.float32, drop_last=False)
        ):
            if max_iters_per_epoch is not None and step_idx >= max_iters_per_epoch:
                break

            bsz = int(yb.shape[0])
            sample_count += bsz

            if use_sam:
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out = model(xb, return_aux=use_self_distill)
                    if use_self_distill:
                        h4, h2, h3 = out
                        loss, ce_l, dist_l = criterion(h4, yb, h2, h3)
                    else:
                        h4 = out
                        loss, ce_l, dist_l = criterion(h4, yb)

                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    optimizer.first_step(zero_grad=True)
                    with disable_bn_running_stats(model):
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                            out2 = model(xb, return_aux=use_self_distill)
                            if use_self_distill:
                                h4_2, h2_2, h3_2 = out2
                                loss2, _, _ = criterion(h4_2, yb, h2_2, h3_2)
                            else:
                                loss2, _, _ = criterion(out2, yb)
                        scaler2.scale(loss2).backward()
                    scaler2.unscale_(optimizer)
                    optimizer.second_step(zero_grad=True)
                    scaler.update()
                    scaler2.update()
                else:
                    loss.backward()
                    optimizer.first_step(zero_grad=True)
                    with disable_bn_running_stats(model):
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                            out2 = model(xb, return_aux=use_self_distill)
                            if use_self_distill:
                                h4_2, h2_2, h3_2 = out2
                                loss2, _, _ = criterion(h4_2, yb, h2_2, h3_2)
                            else:
                                loss2, _, _ = criterion(out2, yb)
                        loss2.backward()
                    optimizer.second_step(zero_grad=True)
            else:
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out = model(xb, return_aux=use_self_distill)
                    if use_self_distill:
                        h4, h2, h3 = out
                        loss, ce_l, dist_l = criterion(h4, yb, h2, h3)
                    else:
                        h4 = out
                        loss, ce_l, dist_l = criterion(h4, yb)
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            # 在 GPU 上累计，不在循环内调用 .item()
            with torch.no_grad():
                ce_sum += ce_l.detach() * bsz
                distill_sum += dist_l.detach() * bsz
                total_sum += loss.detach() * bsz
                preds = h4.detach().argmax(dim=1)
                correct_sum += preds.eq(yb).sum()

        # epoch 末同步一次
        if device.type == "cuda":
            torch.cuda.synchronize()

        train_ce = float(ce_sum.item()) / float(max(1, sample_count))
        train_distill = float(distill_sum.item()) / float(max(1, sample_count))
        train_total = float(total_sum.item()) / float(max(1, sample_count))
        train_top1 = 100.0 * float(correct_sum.item()) / float(max(1, sample_count))

        if not (math.isfinite(train_total) and math.isfinite(train_ce)):
            failed = True
            fail_reason = f"NaN/Inf loss at epoch {epoch + 1}: total={train_total}, ce={train_ce}"
            break

        is_last = (epoch == total_epochs - 1)
        test_loss, test_top1, test_top5, test_logits = evaluate(
            model,
            data,
            eval_batch_size=eval_batch_size,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
            return_logits=is_last,
        )
        epoch_time = time.perf_counter() - t_ep0

        ep_record = {
            "epoch": epoch + 1,
            "lr": lr,
            "train_ce_loss": train_ce,
            "train_distill_loss": train_distill,
            "train_total_loss": train_total,
            "train_top1": train_top1,
            "test_top1": test_top1,
            "test_top5": test_top5,
            "test_loss": test_loss,
            "epoch_time_sec": epoch_time,
        }
        metrics_history.append(ep_record)

        # 保存断点（原子替换）
        tmp_ckpt = out_dir / "last.pt.tmp"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict() if use_scaler else None,
                "metrics_history": metrics_history,
                "elapsed_sec": elapsed_prev + (time.perf_counter() - t_start_session),
                "config": cfg,
            },
            tmp_ckpt,
        )
        tmp_ckpt.replace(last_ckpt_path)

        with metrics_path.open("w", encoding="utf-8") as f:
            json.dump(metrics_history, f, indent=2, ensure_ascii=False)

        if is_last and test_logits is not None:
            np.save(logits_path, test_logits)

    total_elapsed = elapsed_prev + (time.perf_counter() - t_start_session)
    last_metrics = metrics_history[-1] if metrics_history else {}
    final_summary: Dict[str, Any] = {
        "run_name": run_name,
        "dataset": dataset_name,
        "seed": seed,
        "epochs_target": total_epochs,
        "epochs_completed": len(metrics_history),
        "failed": failed,
        "fail_reason": fail_reason,
        "total_time_sec": total_elapsed,
        "final_test_top1": last_metrics.get("test_top1", None),
        "final_test_top5": last_metrics.get("test_top5", None),
        "final_test_loss": last_metrics.get("test_loss", None),
        "final_train_top1": last_metrics.get("train_top1", None),
        "config": cfg,
    }
    with final_path.open("w", encoding="utf-8") as f:
        json.dump(final_summary, f, indent=2, ensure_ascii=False)

    return final_summary
