================================================================================
DL_Course_Project: 面向小分辨率图像分类的轻量双路径注意力与“尖锐度感知 + 层间自蒸馏”协同训练
================================================================================

1. 运行环境
--------------------------------------------------------------------------------
- 操作系统: Windows 11
- CPU / RAM: AMD Ryzen 9 5900HX / 32GB
- GPU: NVIDIA GeForce RTX 3080 Laptop GPU (16GB)
- Python 解释器: D:\Miniforge3\envs\jupyter\python.exe (PyTorch 2.5.1+cu121, 支持 bfloat16)

2. 依赖安装
--------------------------------------------------------------------------------
pip install -r requirements.txt

3. 数据准备与加速管线
--------------------------------------------------------------------------------
- 数据集: CIFAR-100（主实验）与 CIFAR-10（泛化对比），由 torchvision 下载至 data/。
- GPU 常驻向量化管线: 训练集与测试集以 uint8 张量整体常驻 GPU 显存，训练时在 GPU 上向量化执行随机裁剪 (padding=4) 与随机水平翻转，结合 channels_last 与 bfloat16 混合精度。
- 实测提速: 经 120s 热降频后，基线 10.00 s/epoch（原参考约 64 s/epoch），完整方法 37.10 s/epoch（原参考约 156 s/epoch）。

4. 实际实验结果摘要 (E=40, 共 17 项全部完成, 总耗时 3.64 小时)
--------------------------------------------------------------------------------
- CIFAR-100 主结果 (3 种子 1/2/3):
  * Baseline (ResNet-18): 76.42% ± 0.11% (Top-5: 93.19%)
  * Full (DPA + SAM + SD): 76.94% ± 0.05% (Top-5: 93.90%, 差值 +0.52%)
- CIFAR-100 单因子消融 (种子 1, n=1):
  * +SAM: 77.50% (+0.96%, 单因子最佳)
  * +SE: 76.36% | +CBAM: 76.11% | +ECA: 75.90% | +DPA: 75.92% | +SD: 75.93%
  * SAM+SD: 76.85% | DPA+SAM: 76.34% | DPA+SD: 75.41% | Full: 76.99%
- CIFAR-10 (种子 1, n=1):
  * Baseline: 94.47% | Full: 94.75% (+0.28%)
- McNemar 精确检验 (baseline_s1 vs full_s1): n01=701, n10=651, p=1.83e-01

5. 常用运行命令
--------------------------------------------------------------------------------
(1) 单元测试:
    D:\Miniforge3\envs\jupyter\python.exe tests\test_shapes_and_interfaces.py
(2) 测速与自动选定 Epoch 数:
    D:\Miniforge3\envs\jupyter\python.exe tools\benchmark_speed.py
(3) 后台启动/续跑完整实验流水线:
    双击 start_pipeline.bat，或运行 python tools\run_pipeline.py
(4) 查看进度:
    双击 check_progress.bat，或运行 python tools\check_progress.py
(5) 后处理 / 效率测量 / 结果汇总:
    D:\Miniforge3\envs\jupyter\python.exe tools\postprocess.py
    D:\Miniforge3\envs\jupyter\python.exe tools\benchmark_efficiency.py
    D:\Miniforge3\envs\jupyter\python.exe tools\aggregate_results.py

6. 输出文件说明
--------------------------------------------------------------------------------
- outputs/<run_name>/metrics.json: 逐 epoch 训练与测试指标
- outputs/<run_name>/final.json: 最终测试指标与配置摘要
- outputs/<run_name>/confusion_matrix.npy & postprocess.json: 混淆矩阵、逐类准确率与鲁棒性
- outputs/summary_results.csv: 全部 17 项实验结果汇总表
- outputs/PIPELINE_PLAN.md, pipeline_status.json, PIPELINE_DONE.txt: 流水线规划与完成摘要
- ../CVPR_Report/: 论文源码 (main.tex, sec/, tables/, figs/, results_macros.tex)
