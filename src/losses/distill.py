from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfDistillLoss(nn.Module):
    """主头交叉熵 + 层间自蒸馏 KL 散度损失。"""

    def __init__(
        self,
        label_smoothing: float = 0.1,
        temperature: float = 4.0,
        distill_lambda: float = 0.5,
    ) -> None:
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.temperature = temperature
        self.distill_lambda = distill_lambda

    def forward(
        self,
        h4: torch.Tensor,
        targets: torch.Tensor,
        h2: torch.Tensor | None = None,
        h3: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回 (总损失, 主头交叉熵损失, 蒸馏损失)。"""
        h4_f32 = h4.float()
        ce_loss = self.ce(h4_f32, targets)

        if h2 is None or h3 is None or self.distill_lambda <= 0.0:
            zero = torch.zeros_like(ce_loss)
            return ce_loss, ce_loss, zero

        t = self.temperature
        p4 = F.softmax(h4_f32.detach() / t, dim=1)
        kl2 = F.kl_div(F.log_softmax(h2.float() / t, dim=1), p4, reduction="batchmean")
        kl3 = F.kl_div(F.log_softmax(h3.float() / t, dim=1), p4, reduction="batchmean")
        distill_loss = self.distill_lambda * (t * t) * 0.5 * (kl2 + kl3)
        total_loss = ce_loss + distill_loss
        return total_loss, ce_loss, distill_loss
