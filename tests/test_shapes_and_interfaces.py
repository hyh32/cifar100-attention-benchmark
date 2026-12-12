from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.resnet_cifar import ResNet18CIFAR
from src.losses.distill import SelfDistillLoss
from src.optim.sam import SAM, disable_bn_running_stats


def test_models_and_attentions() -> None:
    x = torch.randn(4, 3, 32, 32)
    y = torch.randint(0, 100, (4,))
    criterion = SelfDistillLoss()

    for attn in [None, "se", "cbam", "eca", "dpa"]:
        for sd in [False, True]:
            model = ResNet18CIFAR(num_classes=100, attn_type=attn, use_self_distill=sd)
            out = model(x, return_aux=sd)
            if sd:
                assert isinstance(out, tuple) and len(out) == 3
                h4, h2, h3 = out
                assert h4.shape == (4, 100)
                assert h2.shape == (4, 100)
                assert h3.shape == (4, 100)
                loss, ce, dist = criterion(h4, y, h2, h3)
                assert loss.ndim == 0 and ce.ndim == 0 and dist.ndim == 0
            else:
                assert isinstance(out, torch.Tensor) and out.shape == (4, 100)
                loss, ce, dist = criterion(out, y)
                assert loss.ndim == 0 and dist.item() == 0.0

            # 推理时仅返回主头
            model.eval()
            with torch.no_grad():
                infer_out = model(x, return_aux=False)
                assert isinstance(infer_out, torch.Tensor) and infer_out.shape == (4, 100)


def test_sam_bn_freeze() -> None:
    model = ResNet18CIFAR(num_classes=10, attn_type="dpa", use_self_distill=True)
    model.train()
    opt = SAM(model.parameters(), torch.optim.SGD, rho=0.05, lr=0.1, momentum=0.9)
    crit = SelfDistillLoss()

    x = torch.randn(4, 3, 32, 32)
    y = torch.randint(0, 10, (4,))

    h4, h2, h3 = model(x, return_aux=True)
    loss, _, _ = crit(h4, y, h2, h3)
    loss.backward()
    opt.first_step(zero_grad=True)

    bn_mean_before = model.bn1.running_mean.clone()
    with disable_bn_running_stats(model):
        h4_2, h2_2, h3_2 = model(x, return_aux=True)
        loss2, _, _ = crit(h4_2, y, h2_2, h3_2)
        loss2.backward()
    assert torch.allclose(model.bn1.running_mean, bn_mean_before), "BN running_mean 在第二次前向不应被更新"
    assert model.bn1.track_running_stats is True, "BN track_running_stats 应被恢复"
    opt.second_step(zero_grad=True)


if __name__ == "__main__":
    test_models_and_attentions()
    test_sam_bn_freeze()
    print("ALL SHAPE AND INTERFACE TESTS PASSED")
