from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import binomtest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.cifar_gpu import GPUCIFARData
from src.engine.trainer import build_model_from_config


def _load_model_from_run(run_dir: Path, num_classes: int, device: torch.device) -> Tuple[nn.Module, Dict[str, Any]]:
    ckpt = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = build_model_from_config(cfg, num_classes=num_classes).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg


@torch.no_grad()
def _eval_robustness(
    model: nn.Module,
    data: GPUCIFARData,
    batch_size: int = 256,
    seed: int = 42,
) -> Dict[str, float]:
    """评估模型在三种扰动下的 Top-1 准确率（固定随机种子）。"""
    device = data.device
    gen = torch.Generator(device=device).manual_seed(seed)

    def _run_mode(mode: str) -> float:
        correct = 0
        total = data.num_test
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            raw = data.test_x[start:end].float() / 255.0  # [0, 1]
            if mode == "brightness_1.2":
                raw = torch.clamp(raw * 1.2, 0.0, 1.0)
            xb = (raw - data.mean_f32) / data.std_f32
            if mode == "gaussian_0.15":
                noise = torch.randn(xb.shape, generator=gen, device=device, dtype=xb.dtype) * 0.15
                xb = xb + noise
            elif mode == "blur_3x3":
                xb = F.avg_pool2d(xb, kernel_size=3, stride=1, padding=1)
            logits = model(xb, return_aux=False)
            preds = logits.argmax(dim=1)
            correct += int(preds.eq(data.test_y[start:end]).sum().item())
        return 100.0 * float(correct) / float(total)

    return {
        "clean_top1": _run_mode("clean"),
        "gaussian_0.15_top1": _run_mode("gaussian_0.15"),
        "blur_3x3_top1": _run_mode("blur_3x3"),
        "brightness_1.2_top1": _run_mode("brightness_1.2"),
    }


def _compute_gradcam_batch(
    model: nn.Module,
    target_layer: nn.Module,
    xb_norm: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray]:
    """对输入批次计算目标层的 Grad-CAM 热图（目标类取模型预测类）。"""
    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    def fwd_hook(_m: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        activations.append(out)

    def bwd_hook(_m: nn.Module, _gin: Any, gout: Tuple[torch.Tensor, ...]) -> None:
        gradients.append(gout[0])

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(xb_norm, return_aux=False)
        preds = logits.argmax(dim=1)
        selected = logits.gather(1, preds.unsqueeze(1)).sum()
        selected.backward()

        act = activations[0].detach()  # (B, C, H, W)
        grad = gradients[0].detach()   # (B, C, H, W)
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(32, 32), mode="bilinear", align_corners=False)
        cam = cam.squeeze(1)  # (B, 32, 32)
        cam_min = cam.amin(dim=(1, 2), keepdim=True)
        cam_max = cam.amax(dim=(1, 2), keepdim=True)
        cam_norm = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        return cam_norm.cpu().numpy(), preds.cpu().numpy()
    finally:
        h1.remove()
        h2.remove()


def _generate_gradcam_figure(
    baseline_dir: Path,
    full_dir: Path,
    data: GPUCIFARData,
    out_fig_path: Path,
) -> None:
    """在测试集固定索引 0..7 上生成 原图 / 基线 Grad-CAM / 完整方法 Grad-CAM 对比图。"""
    device = data.device
    indices = list(range(8))
    raw_u8 = data.test_x[indices]  # (8, 3, 32, 32)
    raw_img = raw_u8.permute(0, 2, 3, 1).cpu().numpy().astype(np.float32) / 255.0
    gt_labels = data.test_y[indices].cpu().numpy()
    xb_norm = ((raw_u8.float() / 255.0) - data.mean_f32) / data.std_f32

    base_model, _ = _load_model_from_run(baseline_dir, data.num_classes, device)
    full_model, _ = _load_model_from_run(full_dir, data.num_classes, device)

    cam_base, pred_base = _compute_gradcam_batch(base_model, base_model.layer4[-1], xb_norm)
    cam_full, pred_full = _compute_gradcam_batch(full_model, full_model.layer4[-1], xb_norm)

    fig, axes = plt.subplots(3, 8, figsize=(14.5, 6.0), dpi=200)
    row_titles = ["Original", "Baseline", "Full (Ours)"]
    cmap = plt.get_cmap("jet")

    for c in range(8):
        img = raw_img[c]
        gt = int(gt_labels[c])

        axes[0, c].imshow(img)
        axes[0, c].set_title(f"#{c} (GT:{gt})", fontsize=12, fontweight="bold")
        axes[0, c].set_xticks([])
        axes[0, c].set_yticks([])

        for r_idx, (cam_arr, pred_arr) in enumerate([(cam_base, pred_base), (cam_full, pred_full)], start=1):
            heat = cmap(cam_arr[c])[..., :3]
            overlay = np.clip(0.55 * img + 0.45 * heat, 0.0, 1.0)
            ok = int(pred_arr[c]) == gt
            tag = "OK" if ok else "Err"
            axes[r_idx, c].imshow(overlay)
            axes[r_idx, c].set_xlabel(
                f"P:{int(pred_arr[c])} ({tag})",
                fontsize=11,
                fontweight="bold",
                color=("green" if ok else "red"),
            )
            axes[r_idx, c].set_xticks([])
            axes[r_idx, c].set_yticks([])

    for r_idx, rtitle in enumerate(row_titles):
        axes[r_idx, 0].set_ylabel(rtitle, fontsize=13, fontweight="bold")

    plt.tight_layout(w_pad=0.6, h_pad=0.9)
    out_fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig_path, bbox_inches="tight")
    plt.close(fig)


def run_postprocess(outputs_dir: Path, data_root: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cache: Dict[str, GPUCIFARData] = {}

    run_dirs = sorted([p for p in outputs_dir.iterdir() if p.is_dir() and (p / "final.json").exists()])
    for run_dir in run_dirs:
        with (run_dir / "final.json").open("r", encoding="utf-8") as f:
            fin = json.load(f)
        if fin.get("failed", False):
            continue
        logits_path = run_dir / "test_logits.npy"
        ckpt_path = run_dir / "last.pt"
        if not logits_path.exists() or not ckpt_path.exists():
            continue

        dataset_name = str(fin.get("dataset", "cifar100")).lower()
        if dataset_name not in data_cache:
            data_cache[dataset_name] = GPUCIFARData(
                dataset_name=dataset_name, data_root=data_root, device=device, channels_last=False
            )
        data = data_cache[dataset_name]
        y_true = data.test_y.cpu().numpy()

        # 1. 逐类准确率与混淆矩阵（幂等，直接覆盖写出）
        logits = np.load(logits_path).astype(np.float32)
        y_pred = logits.argmax(axis=1)
        num_classes = data.num_classes

        cm = np.zeros((num_classes, num_classes), dtype=np.int64)
        np.add.at(cm, (y_true, y_pred), 1)
        np.save(run_dir / "confusion_matrix.npy", cm)

        class_totals = cm.sum(axis=1)
        class_correct = np.diag(cm)
        per_class_acc = np.where(class_totals > 0, 100.0 * class_correct / np.maximum(1, class_totals), 0.0)

        # 2. 鲁棒性评估（固定种子 42）
        model, _ = _load_model_from_run(run_dir, num_classes=num_classes, device=device)
        robustness = _eval_robustness(model, data, batch_size=256, seed=42)

        post_info = {
            "run_name": fin.get("run_name", run_dir.name),
            "dataset": dataset_name,
            "per_class_acc": [float(round(x, 4)) for x in per_class_acc.tolist()],
            "robustness": robustness,
        }
        with (run_dir / "postprocess.json").open("w", encoding="utf-8") as f:
            json.dump(post_info, f, indent=2, ensure_ascii=False)
        print(
            f"[Postprocess] {run_dir.name}: clean={robustness['clean_top1']:.2f}%, "
            f"noise={robustness['gaussian_0.15_top1']:.2f}%, blur={robustness['blur_3x3_top1']:.2f}%, "
            f"bright={robustness['brightness_1.2_top1']:.2f}%"
        )

    # 3. baseline_s1 与 full_s1 配对 McNemar 精确检验 & Grad-CAM
    base_dir = outputs_dir / "baseline_s1"
    full_dir = outputs_dir / "full_s1"
    if (base_dir / "test_logits.npy").exists() and (full_dir / "test_logits.npy").exists():
        if "cifar100" not in data_cache:
            data_cache["cifar100"] = GPUCIFARData(
                dataset_name="cifar100", data_root=data_root, device=device, channels_last=False
            )
        y_true = data_cache["cifar100"].test_y.cpu().numpy()
        p_base = np.load(base_dir / "test_logits.npy").argmax(axis=1) == y_true
        p_full = np.load(full_dir / "test_logits.npy").argmax(axis=1) == y_true

        n11 = int(np.sum(p_base & p_full))
        n10 = int(np.sum(p_base & ~p_full))  # baseline 对, full 错
        n01 = int(np.sum(~p_base & p_full))  # baseline 错, full 对
        n00 = int(np.sum(~p_base & ~p_full))
        discordant = n10 + n01
        p_val = float(binomtest(min(n10, n01), discordant, 0.5).pvalue) if discordant > 0 else 1.0

        mcnemar_res = {
            "n_total": int(len(y_true)),
            "both_correct_n11": n11,
            "base_only_n10": n10,
            "full_only_n01": n01,
            "both_wrong_n00": n00,
            "exact_p_value": p_val,
        }
        with (outputs_dir / "mcnemar_test.json").open("w", encoding="utf-8") as f:
            json.dump(mcnemar_res, f, indent=2, ensure_ascii=False)
        print(f"[McNemar] n01(full_only)={n01}, n10(base_only)={n10}, p={p_val:.4e}")

    if (base_dir / "last.pt").exists() and (full_dir / "last.pt").exists():
        if "cifar100" not in data_cache:
            data_cache["cifar100"] = GPUCIFARData(
                dataset_name="cifar100", data_root=data_root, device=device, channels_last=False
            )
        _generate_gradcam_figure(
            base_dir, full_dir, data_cache["cifar100"], outputs_dir / "gradcam_comparison.png"
        )
        print(f"[Grad-CAM] 已生成 {outputs_dir / 'gradcam_comparison.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="对已完成实验运行后处理分析")
    parser.add_argument("--outputs-dir", type=str, default=str(PROJECT_ROOT / "outputs"))
    parser.add_argument("--data-root", type=str, default=str(PROJECT_ROOT / "data"))
    args = parser.parse_args()
    run_postprocess(Path(args.outputs_dir), Path(args.data_root))


if __name__ == "__main__":
    main()
