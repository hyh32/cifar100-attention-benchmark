# CIFAR-100 Attention Benchmark

深度学习课程项目：在 CIFAR 小分辨率图像分类任务上，比较多种注意力模块，并研究 SAM（Sharpness-Aware Minimization）与层间自蒸馏的组合效果。主实验使用 CIFAR-100，另以 CIFAR-10 做泛化对比。

## 方法概览

项目以 CIFAR 版 ResNet-18 为基线（3×3 卷积 stem、无 max-pooling），可组合以下方法：

- **注意力模块**：SE、CBAM、ECA，以及轻量双路径注意力 DPA（通道与空间分支，并以零初始化残差系数进行融合）。
- **优化方法**：SAM，在扰动参数位置进行第二次前向与反向传播。
- **层间自蒸馏（SD）**：在 ResNet 第 2、3 个 stage 添加辅助分类头，以最终分类头作为教师计算温度缩放的 KL 蒸馏损失。
- **训练加速**：CIFAR 数据以 `uint8` 张量常驻 GPU，训练批次在 GPU 上执行随机裁剪和水平翻转；支持 channels-last 与 CUDA bf16/fp16 混合精度。

注意力配置与训练选项可在 `configs/` 中查看；基础超参数由 `configs/base.yaml` 提供，其余配置会覆盖对应字段。

## 环境与安装

- Python 3.10+
- PyTorch 2.5+、torchvision 0.20+
- 完整测速与流水线需要可用的 NVIDIA CUDA GPU；数据集会由 torchvision 自动下载到 `data/`。

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

请确保安装的 PyTorch 与机器上的 CUDA 驱动及目标 GPU 相匹配。CPU 可运行单个训练配置，但完整测速和实验流水线会直接使用 CUDA。

## 运行

运行模型形状与接口测试：

```bash
python tests/test_shapes_and_interfaces.py
```

运行单个配置（以下示例为 DPA + SAM + SD）：

```bash
python tools/train.py \
  --config configs/full.yaml \
  --output-dir outputs/full_run \
  --set train.epochs=40 seed=1
```

命令行覆盖项采用 `key=value` 格式；例如 `train.epochs=20`。已有训练检查点时默认续训；需要从头开始时添加 `--no-resume`。

运行完整 17 项实验前，先测速并生成流水线计划，再启动实验：

```bash
python tools/benchmark_speed.py
python tools/run_pipeline.py
```

测速脚本会比较 bf16 与 fp16、测量配置耗时并选择 epoch 数；完整流水线依次执行训练、后处理、效率测量和结果汇总。运行时间取决于 GPU 与负载，完整实验可能需要数小时。Windows 用户也可使用 `start_pipeline.bat` 和 `check_progress.bat`；这两个脚本会调用系统 `PATH` 中的 `python`。

## 实验结果

仓库内的已完成实验均训练 40 epochs。下表中的 CIFAR-100 主结果是 3 个随机种子的均值 ± 样本标准差；其余消融和 CIFAR-10 对比各为单个种子，结果仅作参考。

| 数据集 / 实验 | Top-1 | Top-5 | 种子数 |
|---|---:|---:|---:|
| CIFAR-100 Baseline（ResNet-18） | 76.42% ± 0.11% | 93.19% | 3 |
| CIFAR-100 Full（DPA + SAM + SD） | 76.94% ± 0.05% | 93.90% | 3 |
| CIFAR-10 Baseline | 94.47% | 99.61% | 1 |
| CIFAR-10 Full（DPA + SAM + SD） | 94.75% | 99.87% | 1 |

CIFAR-100 单种子消融（Top-1）：

| 配置 | Top-1 |
|---|---:|
| +SAM | 77.50% |
| +SD | 75.93% |
| +SE | 76.36% |
| +CBAM | 76.11% |
| +ECA | 75.90% |
| +DPA | 75.92% |
| SAM + SD | 76.85% |
| DPA + SAM | 76.34% |
| DPA + SD | 75.41% |
| DPA + SAM + SD（Full） | 76.99% |

Baseline 与 Full 的 CIFAR-100 单种子预测进行 McNemar 精确检验，`p = 0.183`；该检验未显示显著差异。单种子消融不应视为统计结论。

上述结果来自仓库中已保存的实验产物：`outputs/summary_results.csv`、`outputs/mcnemar_test.json`。实际训练环境为 Windows 11、NVIDIA GeForce RTX 3080 Laptop GPU（16 GB）、PyTorch 2.5.1+cu121；不同硬件、随机种子和软件环境可能得到不同结果。

## 项目结构

```text
configs/       基础参数及各注意力、优化方法组合的 YAML 配置
src/
  datasets/    CIFAR 数据加载、GPU 数据增强
  engine/      训练与评估
  losses/      分类与自蒸馏损失
  models/      CIFAR ResNet-18
  modules/     SE、CBAM、ECA、DPA
  optim/       SAM 优化器
tools/         训练、测速、流水线、后处理和结果汇总脚本
tests/         模型形状与接口测试
outputs/       已有实验结果、日志、检查点与汇总
```

每个实验的 `outputs/<run_name>/` 目录保存逐 epoch 指标 `metrics.json`、最终摘要 `final.json`、断点 `last.pt` 和测试 logits；后处理还会生成混淆矩阵及分类分析。总表位于 `outputs/summary_results.csv`。
