# -*- coding: utf-8 -*-
"""验证 WholeBrainTrainingEngine._compute_basic_loss 修复
   旧实现：返回 0（placeholder）
   新实现：调用 _whole_brain_forward 或 model.lm_forward 计算真实 loss
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), '..', '..', 'src')))

import logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s')

import torch

print("=" * 70)
print("验证 _compute_basic_loss 修复")
print("=" * 70)

# 构造一个最小化的 mock orchestrator
class MockModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.vocab_size = 500
        self.embed = torch.nn.Embedding(500, 64)
        self.fc = torch.nn.Linear(64, 500)

    def lm_forward(self, x, return_hidden=False, **kwargs):
        h = self.embed(x)
        logits = self.fc(h)
        if return_hidden:
            return logits, h
        return logits, h


class MockOrchestrator:
    """模拟 bootstrap_orchestrator — 不暴露 train_step，
    迫使 WholeBrainTrainingEngine 走 _compute_basic_loss 回退路径
    """
    def __init__(self):
        self.model = MockModel()


from common.L4_0_engines.training.whole_brain.training_engine import (
    WholeBrainTrainingEngine,
)

orch = MockOrchestrator()
engine = WholeBrainTrainingEngine(orchestrator=orch, device='cpu')

# 不调用 build_optimizer，直接测试 _compute_basic_loss
weights = {'lm_loss': 1.0, 'hilbert_loss': 0.5}

print("\n[测试] 调用 _compute_basic_loss('意识是大脑的认知状态', weights)")
loss = engine._compute_basic_loss("意识是大脑的认知状态", weights)

print(f"\n[结果]")
print(f"  type(loss)        = {type(loss).__name__}")
print(f"  loss.requires_grad = {loss.requires_grad}")
print(f"  loss.item()       = {float(loss.item()):.6f}")

# 检查梯度流
if loss.requires_grad and float(loss.item()) > 0:
    loss.backward()
    # 检查模型参数是否有梯度
    has_grad = False
    grad_norm = 0.0
    for name, p in orch.model.named_parameters():
        if p.grad is not None:
            has_grad = True
            grad_norm += float(p.grad.norm().item()) ** 2
    grad_norm = grad_norm ** 0.5
    print(f"  反向传播成功！模型参数梯度范数 = {grad_norm:.6f}")
    if has_grad and grad_norm > 0:
        print("\n✅ 验证通过：loss > 0 且梯度可流回模型参数")
    else:
        print("\n⚠ 警告：loss > 0 但梯度未流回参数")
else:
    print(f"\n❌ 验证失败：loss={float(loss.item())}, requires_grad={loss.requires_grad}")

# 第二轮：测试多次调用保证稳定
print("\n[稳定性测试] 连续调用 3 次 _compute_basic_loss")
for i in range(3):
    text = f"测试文本 #{i}：意识、感知、学习的循环"
    l = engine._compute_basic_loss(text, weights)
    print(f"  step {i}: loss={float(l.item()):.6f}, requires_grad={l.requires_grad}")

print("\n" + "=" * 70)
print("验证完成")
print("=" * 70)
