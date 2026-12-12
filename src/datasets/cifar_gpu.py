from __future__ import annotations

from pathlib import Path
from typing import Iterator, Tuple
import torch
import torch.nn.functional as F
import torchvision.datasets as tv_datasets


CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


def get_cifar_stats(dataset_name: str) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], int]:
    """返回指定数据集的 (mean, std, num_classes)。"""
    name = dataset_name.lower()
    if name == "cifar100":
        return CIFAR100_MEAN, CIFAR100_STD, 100
    if name == "cifar10":
        return CIFAR10_MEAN, CIFAR10_STD, 10
    raise ValueError(f"不支持的数据集: {dataset_name}")


class GPUCIFARData:
    """将 CIFAR 训练集与测试集整体常驻于 GPU (uint8)，并在 GPU 上向量化执行数据增强与归一化。"""

    def __init__(
        self,
        dataset_name: str = "cifar100",
        data_root: str | Path = "./data",
        device: torch.device | str = "cuda",
        channels_last: bool = True,
    ) -> None:
        self.dataset_name = dataset_name.lower()
        self.device = torch.device(device)
        self.channels_last = channels_last
        mean, std, self.num_classes = get_cifar_stats(self.dataset_name)

        ds_cls = tv_datasets.CIFAR100 if self.dataset_name == "cifar100" else tv_datasets.CIFAR10
        root_str = str(data_root)
        train_ds = ds_cls(root=root_str, train=True, download=True)
        test_ds = ds_cls(root=root_str, train=False, download=True)

        # train_ds.data 为 (N, H, W, C) uint8 numpy 数组 -> 转为 (N, C, H, W) uint8 张量并整体搬入 GPU
        train_x = torch.from_numpy(train_ds.data).permute(0, 3, 1, 2).contiguous()
        train_y = torch.tensor(train_ds.targets, dtype=torch.long)
        test_x = torch.from_numpy(test_ds.data).permute(0, 3, 1, 2).contiguous()
        test_y = torch.tensor(test_ds.targets, dtype=torch.long)

        self.train_x = train_x.to(self.device, non_blocking=True)
        self.train_y = train_y.to(self.device, non_blocking=True)
        self.test_x = test_x.to(self.device, non_blocking=True)
        self.test_y = test_y.to(self.device, non_blocking=True)

        self.mean_f32 = torch.tensor(mean, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std_f32 = torch.tensor(std, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)

    @property
    def num_train(self) -> int:
        return int(self.train_x.shape[0])

    @property
    def num_test(self) -> int:
        return int(self.test_x.shape[0])

    def _augment_batch(self, x: torch.Tensor) -> torch.Tensor:
        """在 GPU 上对整批 uint8 图像执行随机裁剪 (padding=4) 与随机水平翻转。"""
        b = x.shape[0]
        # 整批 pad 一次: (B, 3, 32, 32) -> (B, 3, 40, 40)
        x_pad = F.pad(x, (4, 4, 4, 4), mode="constant", value=0)
        oy = torch.randint(0, 9, (b,), device=self.device)
        ox = torch.randint(0, 9, (b,), device=self.device)
        # unfold 得到零拷贝视图 (B, 3, 9, 9, 32, 32)，再按随机偏移索引
        unfolded = x_pad.unfold(2, 32, 1).unfold(3, 32, 1)
        batch_idx = torch.arange(b, device=self.device)
        cropped = unfolded[batch_idx, :, oy, ox]  # (B, 3, 32, 32)

        flip_mask = (torch.rand(b, device=self.device) < 0.5).view(b, 1, 1, 1)
        cropped = torch.where(flip_mask, cropped.flip(-1), cropped)
        return cropped

    def _normalize(self, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """在 GPU 上归一化并转换为目标 dtype 与内存格式。"""
        out = (x.float().mul_(1.0 / 255.0).sub_(self.mean_f32).div_(self.std_f32)).to(dtype)
        if self.channels_last:
            out = out.contiguous(memory_format=torch.channels_last)
        return out

    def iter_train(
        self, batch_size: int, dtype: torch.dtype = torch.bfloat16, drop_last: bool = False
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """生成打乱后的训练批次（GPU 向量化增强）。"""
        perm = torch.randperm(self.num_train, device=self.device)
        limit = (self.num_train // batch_size) * batch_size if drop_last else self.num_train
        for start in range(0, limit, batch_size):
            idx = perm[start : start + batch_size]
            xb = self._augment_batch(self.train_x[idx])
            xb = self._normalize(xb, dtype=dtype)
            yb = self.train_y[idx]
            yield xb, yb

    def iter_test(
        self, batch_size: int = 256, dtype: torch.dtype = torch.bfloat16
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """生成测试批次（无数据增强）。"""
        for start in range(0, self.num_test, batch_size):
            end = min(start + batch_size, self.num_test)
            xb = self._normalize(self.test_x[start:end], dtype=dtype)
            yb = self.test_y[start:end]
            yield xb, yb
