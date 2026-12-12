from __future__ import annotations

import math
from typing import Optional
import torch
import torch.nn as nn


def eca_kernel_size(channels: int, gamma: float = 2.0, b: float = 1.0) -> int:
    """根据 ECA 论文的自适应公式计算一维卷积核长度。"""
    t = int(abs((math.log2(channels) + b) / gamma))
    k = t if t % 2 == 1 else t + 1
    return max(k, 3)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation 通道注意力模块 (r=16)。"""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = z.shape
        y = z.mean(dim=(2, 3))
        scale = self.fc(y).view(b, c, 1, 1)
        return z * scale


class CBAMBlock(nn.Module):
    """CBAM 通道+空间串联注意力模块 (r=16, 空间核 7)。"""

    def __init__(self, channels: int, reduction: int = 16, spatial_kernel: int = 7) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=True),
        )
        self.spatial_conv = nn.Conv2d(
            2, 1, kernel_size=spatial_kernel, padding=spatial_kernel // 2, bias=False
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = z.shape
        avg_pool = z.mean(dim=(2, 3))
        max_pool = z.amax(dim=(2, 3))
        mc = torch.sigmoid(self.mlp(avg_pool) + self.mlp(max_pool)).view(b, c, 1, 1)
        z_ca = z * mc

        avg_sp = z_ca.mean(dim=1, keepdim=True)
        max_sp = z_ca.amax(dim=1, keepdim=True)
        ms = torch.sigmoid(self.spatial_conv(torch.cat([avg_sp, max_sp], dim=1)))
        return z_ca * ms


class ECABlock(nn.Module):
    """Efficient Channel Attention 模块 (gamma=2, b=1)。"""

    def __init__(self, channels: int, gamma: float = 2.0, b: float = 1.0) -> None:
        super().__init__()
        k = eca_kernel_size(channels, gamma=gamma, b=b)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = z.shape
        y = z.mean(dim=(2, 3)).unsqueeze(1)  # (B, 1, C)
        a_c = torch.sigmoid(self.conv(y)).view(b, c, 1, 1)
        return z * a_c


class DPABlock(nn.Module):
    """轻量双路径注意力 (Dual-Path Attention, DPA)。

    - 通道路径：GAP -> 1D 卷积（ECA 自适应核长, gamma=2, b=1）-> sigmoid 得到 a_c
    - 空间路径：7x7 深度卷积（groups=C, 无偏置）-> 1x1 卷积（C->1）-> sigmoid 得到 a_s
    - 残差融合：r = z*(a_c - 1) + z*a_s，输出 z + gamma * r，gamma 初始化为 0
    """

    def __init__(self, channels: int, eca_gamma: float = 2.0, eca_b: float = 1.0) -> None:
        super().__init__()
        k = eca_kernel_size(channels, gamma=eca_gamma, b=eca_b)
        self.channel_conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)
        self.spatial_dw = nn.Conv2d(
            channels, channels, kernel_size=7, padding=3, groups=channels, bias=False
        )
        self.spatial_pw = nn.Conv2d(channels, 1, kernel_size=1, bias=False)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = z.shape
        y = z.mean(dim=(2, 3)).unsqueeze(1)  # (B, 1, C)
        a_c = torch.sigmoid(self.channel_conv(y)).view(b, c, 1, 1)
        a_s = torch.sigmoid(self.spatial_pw(self.spatial_dw(z)))
        r = z * (a_c - 1.0) + z * a_s
        return z + self.gamma * r


def build_attention(attn_type: Optional[str], channels: int) -> Optional[nn.Module]:
    """根据配置名称构建对应的注意力模块。"""
    if attn_type is None or attn_type.lower() in ("none", ""):
        return None
    name = attn_type.lower()
    if name == "se":
        return SEBlock(channels, reduction=16)
    if name == "cbam":
        return CBAMBlock(channels, reduction=16, spatial_kernel=7)
    if name == "eca":
        return ECABlock(channels, gamma=2.0, b=1.0)
    if name == "dpa":
        return DPABlock(channels, eca_gamma=2.0, eca_b=1.0)
    raise ValueError(f"未知的注意力类型: {attn_type}")
