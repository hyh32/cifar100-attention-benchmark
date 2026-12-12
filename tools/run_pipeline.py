from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.cifar_gpu import GPUCIFARData
from src.engine.trainer import train_experiment
from src.utils.config import load_config

# 严格按优先级排列的 17 项实验: (run_name, config_stem, seed, dataset)
EXPERIMENT_SCHEDULE: List[Tuple[str, str, int, str]] = [
    ("baseline_s1", "baseline", 1, "cifar100"),
    ("full_s1", "full", 1, "cifar100"),
    ("baseline_s2", "baseline", 2, "cifar100"),
    ("full_s2", "full", 2, "cifar100"),
    ("sam_s1", "sam", 1, "cifar100"),
    ("sd_s1", "sd", 1, "cifar100"),
    ("dpa_s1", "dpa", 1, "cifar100"),
    ("sam_sd_s1", "sam_sd", 1, "cifar100"),
    ("eca_s1", "eca", 1, "cifar100"),
    ("se_s1", "se", 1, "cifar100"),
    ("cbam_s1", "cbam", 1, "cifar100"),
    ("baseline_s3", "baseline", 3, "cifar100"),
    ("full_s3", "full", 3, "cifar100"),
    ("dpa_sam_s1", "dpa_sam", 1, "cifar100"),
    ("dpa_sd_s1", "dpa_sd", 1, "cifar100"),
    ("cifar10_baseline_s1", "cifar10_baseline", 1, "cifar10"),
    ("cifar10_full_s1", "cifar10_full", 1, "cifar10"),
]


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("pipeline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def save_status(status_path: Path, status: Dict[str, Any]) -> None:
    tmp = status_path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(status, f, indent=2, ensure_ascii=False)
    tmp.replace(status_path)


def main() -> None:
    out_root = PROJECT_ROOT / "outputs"
    out_root.mkdir(parents=True, exist_ok=True)
    log_path = out_root / "pipeline.log"
    status_path = out_root / "pipeline_status.json"
    done_path = out_root / "PIPELINE_DONE.txt"
    bench_path = out_root / "speed_benchmark.json"

    logger = setup_logger(log_path)

    if not bench_path.exists():
        raise FileNotFoundError(f"未找到测速文件 {bench_path}，请先运行 tools/benchmark_speed.py")

    with bench_path.open("r", encoding="utf-8") as f:
        bench = json.load(f)

    selected_E = int(bench["selected_E"])
    selected_prec = str(bench.get("selected_precision", "bf16"))
    s_c: Dict[str, float] = bench["s_c"]
    dropped_plan = set(bench.get("dropped_experiments", []))

    # 加载或初始化流水线状态
    if status_path.exists():
        with status_path.open("r", encoding="utf-8") as f:
            status = json.load(f)
        # 续跑时保留已累计耗时基数
        prev_elapsed = float(status.get("elapsed_sec", 0.0))
    else:
        status = {
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "selected_E": selected_E,
            "selected_precision": selected_prec,
            "hard_limit_min": 330.0,
            "postprocess_reserve_min": 25.0,
            "elapsed_sec": 0.0,
            "current_run": None,
            "runs": {},
        }
        prev_elapsed = 0.0

    session_t0 = time.perf_counter()

    def current_elapsed_min() -> float:
        return (prev_elapsed + (time.perf_counter() - session_t0)) / 60.0

    # 预加载 GPU 数据集（按需懒加载并复用）
    cached_data: Dict[str, GPUCIFARData] = {}
    data_root = PROJECT_ROOT / "data"

    logger.info(f"流水线启动: E={selected_E}, precision={selected_prec}, 已累计={prev_elapsed/60:.1f} min")

    for run_name, cfg_stem, seed, dataset_name in EXPERIMENT_SCHEDULE:
        run_out_dir = out_root / run_name
        final_json = run_out_dir / "final.json"
        logits_npy = run_out_dir / "test_logits.npy"

        # 检查是否已完成
        if final_json.exists() and logits_npy.exists():
            with final_json.open("r", encoding="utf-8") as f:
                fin = json.load(f)
            if not fin.get("failed", False) and int(fin.get("epochs_completed", 0)) >= selected_E:
                status["runs"][run_name] = {
                    "status": "completed",
                    "test_top1": fin.get("final_test_top1"),
                    "time_sec": fin.get("total_time_sec"),
                }
                status["elapsed_sec"] = prev_elapsed + (time.perf_counter() - session_t0)
                save_status(status_path, status)
                logger.info(f"[跳过已完成] {run_name} (top1={fin.get('final_test_top1'):.2f}%)")
                continue

        # 检查是否在规划阶段被剔除
        if run_name in dropped_plan or f"{cfg_stem}_s{seed}" in dropped_plan:
            status["runs"][run_name] = {"status": "skipped_by_plan", "reason": "dropped in PIPELINE_PLAN"}
            save_status(status_path, status)
            logger.warning(f"[规划剔除] {run_name}")
            continue

        # 预算预测检查（已用 + 预测 + 25 min 后处理预留 > 330 min）
        base_key = cfg_stem.replace("cifar10_", "")
        sec_per_ep = float(s_c.get(base_key, s_c.get("full", 10.0)))
        # 考虑可能已跑完部分 epoch 的续跑情况
        epochs_done = 0
        ckpt_path = run_out_dir / "last.pt"
        if ckpt_path.exists():
            try:
                import torch
                ckpt_meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                epochs_done = int(ckpt_meta.get("epoch", -1)) + 1
            except Exception:
                epochs_done = 0
        rem_epochs = max(0, selected_E - epochs_done)
        pred_min = (rem_epochs * sec_per_ep) / 60.0
        elapsed_m = current_elapsed_min()

        if elapsed_m + pred_min + 25.0 > 330.0:
            msg = f"elapsed={elapsed_m:.1f}m + pred={pred_min:.1f}m + 25m > 330m"
            status["runs"][run_name] = {"status": "skipped_by_budget", "reason": msg}
            save_status(status_path, status)
            logger.warning(f"[预算跳过] {run_name}: {msg}")
            continue

        # 执行训练
        status["current_run"] = run_name
        status["runs"][run_name] = {
            "status": "running",
            "epochs_target": selected_E,
            "pred_min": round(pred_min, 2),
        }
        status["elapsed_sec"] = prev_elapsed + (time.perf_counter() - session_t0)
        save_status(status_path, status)
        logger.info(f"[开始训练] {run_name} (config={cfg_stem}, seed={seed}, E={selected_E}, 预计 {pred_min:.1f} min)")

        try:
            if dataset_name not in cached_data:
                cached_data[dataset_name] = GPUCIFARData(
                    dataset_name=dataset_name,
                    data_root=data_root,
                    device="cuda",
                    channels_last=True,
                )
            cfg = load_config(PROJECT_ROOT / "configs" / f"{cfg_stem}.yaml")
            cfg["run_name"] = run_name
            cfg["seed"] = seed
            cfg["dataset"] = dataset_name
            cfg["train"]["epochs"] = selected_E
            cfg["train"]["precision"] = selected_prec

            summary = train_experiment(
                cfg=cfg,
                output_dir=run_out_dir,
                data_root=data_root,
                resume=True,
                shared_data=cached_data[dataset_name],
            )
            if summary.get("failed", False):
                status["runs"][run_name] = {
                    "status": "failed",
                    "reason": summary.get("fail_reason", "unknown"),
                }
                logger.error(f"[训练失败] {run_name}: {summary.get('fail_reason')}")
            else:
                status["runs"][run_name] = {
                    "status": "completed",
                    "test_top1": summary.get("final_test_top1"),
                    "test_top5": summary.get("final_test_top5"),
                    "time_sec": summary.get("total_time_sec"),
                }
                logger.info(
                    f"[训练完成] {run_name}: top1={summary.get('final_test_top1'):.2f}%, "
                    f"top5={summary.get('final_test_top5'):.2f}%, time={summary.get('total_time_sec'):.1f}s"
                )
        except Exception as exc:
            status["runs"][run_name] = {"status": "failed", "reason": repr(exc)}
            logger.exception(f"[异常失败] {run_name}: {exc}")

        status["current_run"] = None
        status["elapsed_sec"] = prev_elapsed + (time.perf_counter() - session_t0)
        save_status(status_path, status)

    # 释放 GPU 缓存，准备后处理与隔离效率测量
    cached_data.clear()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 后处理
    logger.info("[后处理] 运行 tools/postprocess.py ...")
    status["current_run"] = "postprocess"
    save_status(status_path, status)
    subprocess.run([sys.executable, str(PROJECT_ROOT / "tools" / "postprocess.py")], check=False)

    # 隔离效率测量
    logger.info("[效率测量] 运行 tools/benchmark_efficiency.py ...")
    status["current_run"] = "benchmark_efficiency"
    save_status(status_path, status)
    subprocess.run([sys.executable, str(PROJECT_ROOT / "tools" / "benchmark_efficiency.py")], check=False)

    # 汇总表与图
    logger.info("[结果汇总] 运行 tools/aggregate_results.py ...")
    status["current_run"] = "aggregate_results"
    save_status(status_path, status)
    subprocess.run([sys.executable, str(PROJECT_ROOT / "tools" / "aggregate_results.py")], check=False)

    status["current_run"] = None
    status["finished_at"] = datetime.now().isoformat(timespec="seconds")
    status["elapsed_sec"] = prev_elapsed + (time.perf_counter() - session_t0)
    save_status(status_path, status)

    # 写入 PIPELINE_DONE.txt
    completed = [k for k, v in status["runs"].items() if v.get("status") == "completed"]
    failed = [k for k, v in status["runs"].items() if v.get("status") == "failed"]
    skipped = [k for k, v in status["runs"].items() if str(v.get("status", "")).startswith("skipped")]

    done_lines = [
        f"PIPELINE FINISHED at {status['finished_at']}",
        f"Total elapsed: {status['elapsed_sec']/3600:.2f} hours ({status['elapsed_sec']/60:.1f} min)",
        f"Completed ({len(completed)}): {', '.join(completed) if completed else 'None'}",
        f"Failed ({len(failed)}): {', '.join(failed) if failed else 'None'}",
        f"Skipped ({len(skipped)}): {', '.join(skipped) if skipped else 'None'}",
    ]
    with done_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(done_lines) + "\n")
    logger.info("流水线全部结束，已写出 PIPELINE_DONE.txt")


if __name__ == "__main__":
    main()
