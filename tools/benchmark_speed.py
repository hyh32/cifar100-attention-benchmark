from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.cifar_gpu import GPUCIFARData
from src.engine.trainer import build_model_from_config, evaluate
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


def _run_iters(
    cfg: Dict[str, Any],
    data: GPUCIFARData,
    precision: str,
    warmup_iters: int = 10,
    timed_iters: int = 30,
) -> Tuple[float, float]:
    """返回 (每 iter 平均秒数, 完整评测秒数)。"""
    device = data.device
    train_cfg = cfg["train"]
    batch_size = int(train_cfg["batch_size"])
    eval_batch_size = int(train_cfg["eval_batch_size"])
    channels_last = bool(train_cfg.get("channels_last", True))

    use_amp = precision in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    use_scaler = precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    scaler2 = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model_cfg = cfg["model"]
    use_sd = bool(model_cfg.get("use_self_distill", False))
    use_sam = bool(cfg["optim"].get("use_sam", False))

    model = build_model_from_config(cfg, num_classes=data.num_classes).to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)

    criterion = SelfDistillLoss(
        label_smoothing=float(train_cfg["label_smoothing"]),
        temperature=float(model_cfg["distill_temp"]),
        distill_lambda=float(model_cfg["distill_lambda"]) if use_sd else 0.0,
    ).to(device)

    if use_sam:
        optimizer: torch.optim.Optimizer = SAM(
            model.parameters(),
            torch.optim.SGD,
            rho=float(cfg["optim"]["sam_rho"]),
            lr=float(train_cfg["lr"]),
            momentum=float(train_cfg["momentum"]),
            weight_decay=float(train_cfg["weight_decay"]),
            nesterov=bool(train_cfg["nesterov"]),
        )
    else:
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=float(train_cfg["lr"]),
            momentum=float(train_cfg["momentum"]),
            weight_decay=float(train_cfg["weight_decay"]),
            nesterov=bool(train_cfg["nesterov"]),
        )

    model.train()
    total_needed = warmup_iters + timed_iters
    iter_idx = 0
    t_timed_start = 0.0

    while iter_idx < total_needed:
        for xb, yb in data.iter_train(batch_size=batch_size, dtype=amp_dtype if use_amp else torch.float32):
            if iter_idx == warmup_iters:
                torch.cuda.synchronize()
                t_timed_start = time.perf_counter()

            if use_sam:
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out = model(xb, return_aux=use_sd)
                    loss, _, _ = criterion(*((out[0], yb, out[1], out[2]) if use_sd else (out, yb)))
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    optimizer.first_step(zero_grad=True)
                    with disable_bn_running_stats(model):
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                            out2 = model(xb, return_aux=use_sd)
                            loss2, _, _ = criterion(*((out2[0], yb, out2[1], out2[2]) if use_sd else (out2, yb)))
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
                            out2 = model(xb, return_aux=use_sd)
                            loss2, _, _ = criterion(*((out2[0], yb, out2[1], out2[2]) if use_sd else (out2, yb)))
                        loss2.backward()
                    optimizer.second_step(zero_grad=True)
            else:
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out = model(xb, return_aux=use_sd)
                    loss, _, _ = criterion(*((out[0], yb, out[1], out[2]) if use_sd else (out, yb)))
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            iter_idx += 1
            if iter_idx >= total_needed:
                break

    torch.cuda.synchronize()
    iter_time = (time.perf_counter() - t_timed_start) / float(timed_iters)

    # 测量单次完整测试集评测耗时
    torch.cuda.synchronize()
    t_eval0 = time.perf_counter()
    evaluate(model, data, eval_batch_size=eval_batch_size, amp_dtype=amp_dtype, use_amp=use_amp, return_logits=False)
    torch.cuda.synchronize()
    eval_time = time.perf_counter() - t_eval0

    return iter_time, eval_time


def _thermal_soak(data: GPUCIFARData, precision: str, seconds: float = 120.0) -> None:
    """持续运行 full 配置约 2 分钟，使笔记本达到稳态热降频。"""
    print(f"[Thermal Soak] 持续运行 full 配置 {seconds:.0f}s 以反映真实笔记本热降频...")
    cfg = load_config(PROJECT_ROOT / "configs" / "full.yaml")
    device = data.device
    model = build_model_from_config(cfg, num_classes=data.num_classes).to(device, memory_format=torch.channels_last)
    criterion = SelfDistillLoss(0.1, 4.0, 0.5).to(device)
    optimizer = SAM(model.parameters(), torch.optim.SGD, rho=0.05, lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    use_scaler = precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    scaler2 = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model.train()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        for xb, yb in data.iter_train(batch_size=128, dtype=amp_dtype):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                h4, h2, h3 = model(xb, return_aux=True)
                loss, _, _ = criterion(h4, yb, h2, h3)
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                optimizer.first_step(zero_grad=True)
                with disable_bn_running_stats(model):
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        h4_2, h2_2, h3_2 = model(xb, return_aux=True)
                        loss2, _, _ = criterion(h4_2, yb, h2_2, h3_2)
                    scaler.scale(loss2).backward()
                scaler.unscale_(optimizer)
                optimizer.second_step(zero_grad=True)
                scaler.update()
            else:
                loss.backward()
                optimizer.first_step(zero_grad=True)
                with disable_bn_running_stats(model):
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        h4_2, h2_2, h3_2 = model(xb, return_aux=True)
                        loss2, _, _ = criterion(h4_2, yb, h2_2, h3_2)
                    loss2.backward()
                optimizer.second_step(zero_grad=True)
            if time.perf_counter() - t0 >= seconds:
                break
    torch.cuda.synchronize()


def main() -> None:
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    data = GPUCIFARData(dataset_name="cifar100", data_root=PROJECT_ROOT / "data", device=device, channels_last=True)
    iters_per_epoch = math.ceil(data.num_train / 128)  # 391

    # 1. 比较 bf16 与 fp16+GradScaler
    prec_results: Dict[str, Dict[str, float]] = {}
    for prec in ["bf16", "fp16"]:
        s_map: Dict[str, float] = {}
        for name in ["baseline", "full"]:
            cfg = load_config(PROJECT_ROOT / "configs" / f"{name}.yaml")
            it_t, ev_t = _run_iters(cfg, data, precision=prec, warmup_iters=10, timed_iters=30)
            s_c = it_t * iters_per_epoch + ev_t
            s_map[name] = s_c
        prec_results[prec] = s_map
        print(f"[Precision {prec}] baseline={s_map['baseline']:.2f}s/ep, full={s_map['full']:.2f}s/ep")

    best_prec = "bf16" if (prec_results["bf16"]["baseline"] + prec_results["bf16"]["full"]) <= (
        prec_results["fp16"]["baseline"] + prec_results["fp16"]["full"]
    ) else "fp16"
    print(f"[Selected Precision] {best_prec}")

    # 2. 持续运行约 2 分钟热身/降频
    _thermal_soak(data, precision=best_prec, seconds=120.0)

    # 3. 正式测量 11 种配置（取热身前/后较慢值）
    sc_dict: Dict[str, float] = {}
    detail_dict: Dict[str, Dict[str, float]] = {}
    for name in CONFIGS_11:
        cfg = load_config(PROJECT_ROOT / "configs" / f"{name}.yaml")
        it_t, ev_t = _run_iters(cfg, data, precision=best_prec, warmup_iters=10, timed_iters=30)
        s_post = it_t * iters_per_epoch + ev_t
        s_pre = prec_results[best_prec].get(name, 0.0)
        s_final = max(s_post, s_pre)
        sc_dict[name] = s_final
        detail_dict[name] = {
            "iter_ms": it_t * 1000.0,
            "eval_sec": ev_t,
            "epoch_sec_post_soak": s_post,
            "epoch_sec_conservative": s_final,
        }
        print(f"  {name:10s}: {s_final:5.2f} s/epoch ({it_t*1000:.2f} ms/iter, eval {ev_t:.2f} s)")

    # 4. 计算 S 与选择 E
    # S = 4*s_baseline + 4*s_full + 其余 9 种配置各 1 份
    other_9 = [k for k in CONFIGS_11 if k not in ("baseline", "full")]
    S = 4.0 * sc_dict["baseline"] + 4.0 * sc_dict["full"] + sum(sc_dict[k] for k in other_9)
    budget_sec = 4.8 * 3600.0  # 17280 s

    selected_E = None
    for e in range(40, 9, -5):
        if 1.05 * S * e <= budget_sec:
            selected_E = e
            break

    dropped: List[str] = []
    S_effective = S
    if selected_E is None:
        selected_E = 10
        # 按规定顺序剔除
        drop_groups = [
            (["cifar10_baseline", "cifar10_full"], sc_dict["baseline"] + sc_dict["full"]),
            (["dpa_sam", "dpa_sd"], sc_dict["dpa_sam"] + sc_dict["dpa_sd"]),
            (["baseline_s3", "full_s3"], sc_dict["baseline"] + sc_dict["full"]),
        ]
        for names, cost in drop_groups:
            if 1.05 * S_effective * selected_E <= budget_sec:
                break
            dropped.extend(names)
            S_effective -= cost

    est_train_sec = 1.05 * S_effective * selected_E
    est_post_sec = 25.0 * 60.0  # 25 分钟后处理预留
    est_total_sec = est_train_sec + est_post_sec

    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    bench_json = {
        "precision_comparison": prec_results,
        "selected_precision": best_prec,
        "iters_per_epoch": iters_per_epoch,
        "s_c": sc_dict,
        "details": detail_dict,
        "S_all_17_runs_sec": S,
        "S_effective_sec": S_effective,
        "selected_E": selected_E,
        "dropped_experiments": dropped,
        "est_train_hours": est_train_sec / 3600.0,
        "est_postprocess_hours": est_post_sec / 3600.0,
        "est_total_hours": est_total_sec / 3600.0,
    }
    with (out_dir / "speed_benchmark.json").open("w", encoding="utf-8") as f:
        json.dump(bench_json, f, indent=2, ensure_ascii=False)

    # 写入 outputs/PIPELINE_PLAN.md
    lines = [
        "# 实验流水线测速与 Epoch 规划 (PIPELINE_PLAN)",
        "",
        f"- **选定混合精度**: `{best_prec}`（对比: bf16 baseline={prec_results['bf16']['baseline']:.2f}s/ep, full={prec_results['bf16']['full']:.2f}s/ep; "
        f"fp16+GradScaler baseline={prec_results['fp16']['baseline']:.2f}s/ep, full={prec_results['fp16']['full']:.2f}s/ep）",
        f"- **热身降频策略**: 正式测速前持续运行 `full` 配置 120s，取较慢值作为保守估计。",
        "",
        "## 1. 各配置实测每 Epoch 耗时 ($s_c$)",
        "",
        "| 配置 | ms/iter | 单次评测 (s) | 保守 $s_c$ (s/epoch) |",
        "|---|---:|---:|---:|",
    ]
    for name in CONFIGS_11:
        d = detail_dict[name]
        lines.append(f"| `{name}` | {d['iter_ms']:.2f} | {d['eval_sec']:.2f} | {d['epoch_sec_conservative']:.2f} |")

    lines.extend([
        "",
        "## 2. 总预算与 Epoch 数 ($E$) 选择",
        f"- 17 个实验每 epoch 总成本 $S = 4 s_{{baseline}} + 4 s_{{full}} + \\sum_{{其余9}} s_c = {S:.2f}$ s ({S/60:.2f} min)",
        f"- 选定 Epoch 数: **$E = {selected_E}$**（满足 $1.05 \\times S \\times E \\le 4.8$ 小时）",
        f"- 被去掉的实验: {', '.join(dropped) if dropped else '无（全部 17 项均保留）'}",
        "",
        "## 3. 各阶段预计耗时",
        f"- 训练阶段 (含 5% 冗余): **{est_train_sec/3600:.2f} 小时** ({est_train_sec/60:.1f} 分钟)",
        f"- 后处理 + 隔离效率测量预留: **0.42 小时** (25.0 分钟)",
        f"- **总预计耗时**: **{est_total_sec/3600:.2f} 小时**（硬上限 5.50 小时）",
    ])
    with (out_dir / "PIPELINE_PLAN.md").open("w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\n[PLAN] S={S:.2f}s, selected_E={selected_E}, dropped={dropped}, est_train={est_train_sec/3600:.2f}h, est_total={est_total_sec/3600:.2f}h")


if __name__ == "__main__":
    main()
