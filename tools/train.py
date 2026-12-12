from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.engine.trainer import train_experiment
from src.utils.config import load_config, merge_cli_overrides


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练单个 CIFAR 实验配置")
    parser.add_argument("--config", type=str, required=True, help="配置文件路径 (YAML)")
    parser.add_argument("--output-dir", type=str, required=True, help="实验输出目录")
    parser.add_argument("--data-root", type=str, default=str(PROJECT_ROOT / "data"), help="数据集缓存目录")
    parser.add_argument("--no-resume", action="store_true", help="忽略已有断点，从头训练")
    parser.add_argument("--max-iters", type=int, default=None, help="每个 epoch 最多执行的 iter 数（冒烟测试用）")
    parser.add_argument("--set", dest="overrides", nargs="*", default=[], help="命令行覆盖参数，如 train.epochs=20")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.overrides:
        cfg = merge_cli_overrides(cfg, args.overrides)
    summary = train_experiment(
        cfg=cfg,
        output_dir=args.output_dir,
        data_root=args.data_root,
        resume=not args.no_resume,
        max_iters_per_epoch=args.max_iters,
    )
    print(
        f"[{summary['run_name']}] epochs={summary['epochs_completed']}/{summary['epochs_target']} "
        f"test_top1={summary['final_test_top1']:.2f}% time={summary['total_time_sec']:.1f}s "
        f"failed={summary['failed']}"
    )


if __name__ == "__main__":
    main()
