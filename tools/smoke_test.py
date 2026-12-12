from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.cifar_gpu import GPUCIFARData
from src.engine.trainer import train_experiment
from src.utils.config import load_config


def main() -> None:
    smoke_out = PROJECT_ROOT / "outputs_smoke"
    smoke_report = PROJECT_ROOT.parent / "CVPR_Report_smoke"
    data_root = PROJECT_ROOT / "data"

    c100_configs = [
        ("baseline_s1", "baseline"),
        ("se_s1", "se"),
        ("cbam_s1", "cbam"),
        ("eca_s1", "eca"),
        ("dpa_s1", "dpa"),
        ("sam_s1", "sam"),
        ("sd_s1", "sd"),
        ("dpa_sam_s1", "dpa_sam"),
        ("dpa_sd_s1", "dpa_sd"),
        ("sam_sd_s1", "sam_sd"),
        ("full_s1", "full"),
    ]
    c10_configs = [
        ("cifar10_baseline_s1", "cifar10_baseline"),
        ("cifar10_full_s1", "cifar10_full"),
    ]

    print("[Smoke] Loading CIFAR-100 to GPU...")
    data_100 = GPUCIFARData("cifar100", data_root=data_root, device="cuda", channels_last=True)
    for run_name, stem in c100_configs:
        cfg = load_config(PROJECT_ROOT / "configs" / f"{stem}.yaml")
        cfg["run_name"] = run_name
        cfg["seed"] = 1
        cfg["train"]["epochs"] = 1
        res = train_experiment(
            cfg, smoke_out / run_name, data_root=data_root, resume=False, max_iters_per_epoch=20, shared_data=data_100
        )
        assert not res["failed"], f"{run_name} failed: {res['fail_reason']}"
        print(f"  [OK] {run_name}: top1={res['final_test_top1']:.2f}%")

    del data_100
    print("[Smoke] Loading CIFAR-10 to GPU...")
    data_10 = GPUCIFARData("cifar10", data_root=data_root, device="cuda", channels_last=True)
    for run_name, stem in c10_configs:
        cfg = load_config(PROJECT_ROOT / "configs" / f"{stem}.yaml")
        cfg["run_name"] = run_name
        cfg["seed"] = 1
        cfg["train"]["epochs"] = 1
        res = train_experiment(
            cfg, smoke_out / run_name, data_root=data_root, resume=False, max_iters_per_epoch=20, shared_data=data_10
        )
        assert not res["failed"], f"{run_name} failed: {res['fail_reason']}"
        print(f"  [OK] {run_name}: top1={res['final_test_top1']:.2f}%")

    del data_10
    print("[Smoke] Running postprocess.py ...")
    subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "tools" / "postprocess.py"), "--outputs-dir", str(smoke_out)],
        check=True,
    )

    print("[Smoke] Running benchmark_efficiency.py --quick ...")
    subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "tools" / "benchmark_efficiency.py"), "--outputs-dir", str(smoke_out), "--quick"],
        check=True,
    )

    print("[Smoke] Running aggregate_results.py ...")
    subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "tools" / "aggregate_results.py"),
            "--outputs-dir",
            str(smoke_out),
            "--report-dir",
            str(smoke_report),
        ],
        check=True,
    )
    print("ALL SMOKE TESTS PASSED!")


if __name__ == "__main__":
    main()
