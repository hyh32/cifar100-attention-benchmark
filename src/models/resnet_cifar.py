from __future__ import annotations

from typing import Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.modules.attention import build_attention


class BasicBlock(nn.Module):
    """CIFAR ResNet-18 基础残差块，可在第二个 BN 之后、残差相加之前插入注意力模块。"""

    expansion: int = 1

    def __init__(
        self,
        in_planes: int,
        planes: int,
        stride: int = 1,
        attn_type: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.attn = build_attention(attn_type, planes)

        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    planes * self.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(planes * self.expansion),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        z = self.bn2(self.conv2(out))
        if self.attn is not None:
            z = self.attn(z)
        out = z + self.shortcut(x)
        return F.relu(out, inplace=True)


class AuxClassifierHead(nn.Module):
    """层间自蒸馏辅助分类头：全局平均池化 + 线性层。"""

    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_channels, num_classes)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        pooled = feat.mean(dim=(2, 3))
        return self.fc(pooled)


class ResNet18CIFAR(nn.Module):
    """CIFAR 版 ResNet-18（3x3 stem、无 maxpool，4 个 stage 各 2 个 BasicBlock，宽度 64/128/256/512）。"""

    def __init__(
        self,
        num_classes: int = 100,
        attn_type: Optional[str] = None,
        use_self_distill: bool = False,
    ) -> None:
        super().__init__()
        self.in_planes = 64
        self.use_self_distill = use_self_distill

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(64, num_blocks=2, stride=1, attn_type=attn_type)
        self.layer2 = self._make_layer(128, num_blocks=2, stride=2, attn_type=attn_type)
        self.layer3 = self._make_layer(256, num_blocks=2, stride=2, attn_type=attn_type)
        self.layer4 = self._make_layer(512, num_blocks=2, stride=2, attn_type=attn_type)

        self.fc = nn.Linear(512, num_classes)

        if self.use_self_distill:
            self.aux_head2 = AuxClassifierHead(128, num_classes)
            self.aux_head3 = AuxClassifierHead(256, num_classes)
        else:
            self.aux_head2 = None
            self.aux_head3 = None

        self._init_weights()

    def _make_layer(
        self,
        planes: int,
        num_blocks: int,
        stride: int,
        attn_type: Optional[str],
    ) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, stride=s, attn_type=attn_type))
            self.in_planes = planes * BasicBlock.expansion
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        """标准 Kaiming 初始化（注意保留 DPA 中 gamma=0 的初始化）。"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self, x: torch.Tensor, return_aux: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        f1 = self.layer1(out)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)

        h4 = self.fc(f4.mean(dim=(2, 3)))
        if return_aux and self.use_self_distill and self.aux_head2 is not None and self.aux_head3 is not None:
            h2 = self.aux_head2(f2)
            h3 = self.aux_head3(f3)
            return h4, h2, h3
        return h4
