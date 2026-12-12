from __future__ import annotations

import json
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "outputs"


def main() -> None:
    print("=" * 60)
    print("DL_Course_Project 训练流水线进度检查")
    print("=" * 60)

    pid_file = OUT_DIR / "pipeline.pid"
    if pid_file.exists():
        print(f"记录 PID: {pid_file.read_text(encoding='utf-8').strip()}")

    done_file = OUT_DIR / "PIPELINE_DONE.txt"
    if done_file.exists():
        print("\n[已完成] PIPELINE_DONE.txt:")
        print(done_file.read_text(encoding="utf-8"))

    status_file = OUT_DIR / "pipeline_status.json"
    if status_file.exists():
        st = json.loads(status_file.read_text(encoding="utf-8"))
        runs = st.get("runs", {})
        completed = [k for k, v in runs.items() if v.get("status") == "completed"]
        failed = [k for k, v in runs.items() if v.get("status") == "failed"]
        skipped = [k for k, v in runs.items() if str(v.get("status", "")).startswith("skipped")]
        print(f"当前运行: {st.get('current_run')} | Epoch E={st.get('selected_E')} | 已用时={st.get('elapsed_sec', 0)/60:.1f} min")
        print(f"进度统计: 完成 {len(completed)} / 17, 失败 {len(failed)}, 跳过 {len(skipped)}")

        bench_file = OUT_DIR / "speed_benchmark.json"
        if bench_file.exists():
            bench = json.loads(bench_file.read_text(encoding="utf-8"))
            est_total_min = float(bench.get("est_total_hours", 0)) * 60.0
            rem_min = max(0.0, est_total_min - float(st.get("elapsed_sec", 0)) / 60.0)
            print(f"预计总耗时: {est_total_min:.1f} min | 预计剩余: {rem_min:.1f} min")
    else:
        print("尚未生成 pipeline_status.json")

    print("\n--- GPU 状态 (nvidia-smi) ---")
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader"],
            capture_output=True, text=True, check=False
        )
        print(res.stdout.strip())
    except Exception as e:
        print(f"nvidia-smi 查询失败: {e}")

    log_file = OUT_DIR / "pipeline.log"
    if log_file.exists():
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
        print("\n--- pipeline.log 末尾 15 行 ---")
        for line in lines[-15:]:
            print(line)


if __name__ == "__main__":
    main()
