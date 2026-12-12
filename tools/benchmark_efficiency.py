from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.engine.trainer import build_model_from_config
from src.losses.distill import SelfDistillLoss
from src.optim.sam import SAM, disable_bn_running_stats
from src.utils.config import load_config

CONFIGS_11 = [
    "baseline",
    "se",
    "cbam",
    "eca",
    "dpa",
    "sam",
    "sd",
    "dpa_sam",
    "dpa_sd",
    "sam_sd",
    "full",
]


def count_flops_and_params(model: nn.Module, input_size: tuple[int, ...] = (1, 3, 32, 32)) -> Dict[str, float]:
    """使用 Conv2d/Linear 钩子统计推理 FLOPs（每个 MAC 计 2 FLOPs）与参数量。"""
    model.eval()
    device = next(model.parameters()).device
    total_flops = 0
    hooks: List[Any] = []

    def conv_hook(m: nn.Conv2d, _inp: Any, out: torch.Tensor) -> None:
        nonlocal total_flops
        batch, out_c, out_h, out_w = out.shape
        k_h, k_w = m.kernel_size
        in_c_per_grp = m.in_channels // m.groups
        macs = batch * out_c * out_h * out_w * in_c_per_grp * k_h * k_w
        total_flops += 2 * macs

    def conv1d_hook(m: nn.Conv1d, _inp: Any, out: torch.Tensor) -> None:
        nonlocal total_flops
        batch, out_c, out_l = out.shape
        k = m.kernel_size[0]
        in_c_per_grp = m.in_channels // m.groups
        macs = batch * out_c * out_l * in_c_per_grp * k
        total_flops += 2 * macs

    def linear_hook(m: nn.Linear, _inp: Any, out: torch.Tensor) -> None:
        nonlocal total_flops
        batch = out.shape[0]
        macs = batch * m.in_features * m.out_features
        total_flops += 2 * macs

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Conv1d):
            hooks.append(m.register_forward_hook(conv1d_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    x = torch.randn(*input_size, device=device)
    with torch.no_grad():
        model(x, return_aux=False)

    for h in hooks:
        h.remove()

    # 推理参数量（不含辅助头）与总训练参数量
    train_params = sum(p.numel() for p in model.parameters())
    aux_params = 0
    for name in ("aux_head2", "aux_head3"):
        sub = getattr(model, name, None)
        if sub is not None:
            aux_params += sum(p.numel() for p in sub.parameters())
    infer_params = train_params - aux_params

    return {
        "infer_params": int(infer_params),
        "train_params": int(train_params),
        "infer_flops": int(total_flops),
    }


@torch.no_grad()
def measure_inference_throughput(
    model: nn.Module,
    batch_size: int = 128,
    warmup: int = 20,
    iters: int = 100,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, float]:
    model.eval()
    device = next(model.parameters()).device
    x = torch.randn(batch_size, 3, 32, 32, device=device, dtype=amp_dtype).to(memory_format=torch.channels_last)

    for _ in range(warmup):
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            model(x, return_aux=False)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            model(x, return_aux=False)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    throughput = float(batch_size * iters) / elapsed
    latency_ms = 1000.0 * elapsed / float(iters)
    return {"infer_throughput_img_s": throughput, "infer_batch_ms": latency_ms}


def measure_train_iter_ms(
    cfg: Dict[str, Any],
    batch_size: int = 128,
    warmup: int = 10,
    iters: int = 30,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> float:
    device = torch.device("cuda")
    model = build_model_from_config(cfg, num_classes=100).to(device, memory_format=torch.channels_last)
    use_sd = bool(cfg["model"].get("use_self_distill", False))
    use_sam = bool(cfg["optim"].get("use_sam", False))
    criterion = SelfDistillLoss(0.1, 4.0, 0.5 if use_sd else 0.0).to(device)

    if use_sam:
        opt: torch.optim.Optimizer = SAM(
            model.parameters(), torch.optim.SGD, rho=0.05, lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True
        )
    else:
        opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)

    xb = torch.randn(batch_size, 3, 32, 32, device=device, dtype=amp_dtype).to(memory_format=torch.channels_last)
    yb = torch.randint(0, 100, (batch_size,), device=device)

    model.train()
    t0 = 0.0
    for i in range(warmup + iters):
        if i == warmup:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = model(xb, return_aux=use_sd)
            loss, _, _ = criterion(*((out[0], yb, out[1], out[2]) if use_sd else (out, yb)))
        loss.backward()
        if use_sam:
            opt.first_step(zero_grad=True)
            with disable_bn_running_stats(model):
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out2 = model(xb, return_aux=use_sd)
                    loss2, _, _ = criterion(*((out2[0], yb, out2[1], out2[2]) if use_sd else (out2, yb)))
                loss2.backward()
            opt.second_step(zero_grad=True)
        else:
            opt.step()
    torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - t0) / float(iters)


def run_efficiency_benchmark(outputs_dir: Path, warmup_scale: float = 1.0) -> None:
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results: Dict[str, Dict[str, Any]] = {}

    for name in CONFIGS_11:
        cfg = load_config(PROJECT_ROOT / "configs" / f"{name}.yaml")
        model_fp32 = build_model_from_config(cfg, num_classes=100).to(device)
        fp_info = count_flops_and_params(model_fp32)
        del model_fp32

        if device.type == "cuda":
            model_cl = build_model_from_config(cfg, num_classes=100).to(device, memory_format=torch.channels_last)
            inf_info = measure_inference_throughput(
                model_cl,
                batch_size=128,
                warmup=max(2, int(20 * warmup_scale)),
                iters=max(5, int(100 * warmup_scale)),
            )
            del model_cl
            train_ms = measure_train_iter_ms(
                cfg,
                batch_size=128,
                warmup=max(2, int(10 * warmup_scale)),
                iters=max(5, int(30 * warmup_scale)),
            )
        else:
            inf_info = {"infer_throughput_img_s": 0.0, "infer_batch_ms": 0.0}
            train_ms = 0.0

        results[name] = {
            **fp_info,
            **inf_info,
            "train_iter_ms": train_ms,
        }
        print(
            f"[Efficiency] {name:10s}: params={fp_info['infer_params']/1e6:.3f}M, "
            f"FLOPs={fp_info['infer_flops']/1e6:.2f}M, "
            f"infer={inf_info['infer_throughput_img_s']:.0f} img/s, train_iter={train_ms:.2f} ms"
        )

    outputs_dir.mkdir(parents=True, exist_ok=True)
    with (outputs_dir / "efficiency_benchmark.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="隔离环境测量 11 种配置的参数量、FLOPs、推理吞吐与训练迭代耗时")
    parser.add_argument("--outputs-dir", type=str, default=str(PROJECT_ROOT / "outputs"))
    parser.add_argument("--quick", action="store_true", help="缩减预热和计时轮数（冒烟测试用）")
    args = parser.parse_args()
    run_efficiency_benchmark(Path(args.outputs_dir), warmup_scale=0.1 if args.quick else 1.0)


if __name__ == "__main__":
    main()
