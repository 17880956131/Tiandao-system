"""
P3-F6-3：课程学习吞吐量基准测试

测试范围：
  - 完整 epoch（5 阶段各 10 步）总时长与 loss 变化
  - 阶段切换开销（checkpoint save + weight stacking 模拟）

使用 mock 模型模拟课程学习行为。
"""

import sys
import os
import time
import logging
import statistics

import pytest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

for name in logging.root.manager.loggerDict:
    logging.getLogger(name).setLevel(logging.WARNING)

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


# ---------------------------------------------------------------------------
# Mock 课程学习组件
# ---------------------------------------------------------------------------

# 5 阶段课程定义
CURRICULUM_PHASES = [
    {"name": "perception_projection", "loss_weights": {"vis_recon": 1.0, "aud_recon": 0.5}},
    {"name": "core_language", "loss_weights": {"lm": 1.0, "contrastive": 0.3}},
    {"name": "verification_hilbert", "loss_weights": {"hilbert": 1.0, "consistency": 0.5}},
    {"name": "knowledge_injection", "loss_weights": {"kg_loss": 1.0, "memory_loss": 0.7}},
    {"name": "dream_exploration", "loss_weights": {"dream_recon": 1.0, "novelty": 0.4}},
]


class MockCurriculumModel(nn.Module):
    """模拟课程训练的轻量模型。"""

    def __init__(self, d_model=128, vocab_size=821):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=2, dim_feedforward=512,
            dropout=0.0, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.lm_head = nn.Linear(d_model, vocab_size)
        self.vis_proj = nn.Linear(d_model, d_model)
        self.hilbert_proj = nn.Linear(d_model, d_model)
        self.kg_proj = nn.Linear(d_model, d_model)
        self.dream_proj = nn.Linear(d_model, d_model)

    def forward(self, input_ids, phase=None):
        emb = self.embedding(input_ids)
        hidden = self.encoder(emb)

        # 根据不同课程阶段产生不同输出
        if phase == "perception_projection":
            vis_out = self.vis_proj(hidden.mean(dim=1))
            return {"vis_recon": vis_out}
        elif phase == "verification_hilbert":
            hilbert_out = self.hilbert_proj(hidden.mean(dim=1))
            return {"hilbert": hilbert_out, "consistency": hilbert_out * 0.5}
        elif phase == "knowledge_injection":
            kg_out = self.kg_proj(hidden.mean(dim=1))
            return {"kg_loss": kg_out, "memory_loss": kg_out * 0.7}
        elif phase == "dream_exploration":
            dream_out = self.dream_proj(hidden.mean(dim=1))
            return {"dream_recon": dream_out, "novelty": dream_out * 0.4}
        else:
            # core_language（默认）
            logits = self.lm_head(hidden)
            return {"lm": logits, "contrastive": hidden.mean(dim=1)}


def _simulate_checkpoint_save(model):
    """模拟 checkpoint 保存的轻量开销（深拷贝状态字典）。"""
    import copy
    _ = copy.deepcopy({k: v.clone() for k, v in model.state_dict().items()})


def _simulate_weight_stacking(model):
    """模拟权重堆叠的轻量开销。"""
    for param in model.parameters():
        if param.requires_grad:
            _ = param.data * 1.001  # 微小的张量操作，模拟权重处理


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def curriculum_components():
    """模块级 fixture：返回模型、优化器和训练数据。"""
    if not _HAS_TORCH:
        pytest.skip("torch 未安装，跳过课程性能基准测试")

    model = MockCurriculumModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = nn.MSELoss()

    input_ids = torch.randint(0, 800, (1, 32))
    target = torch.randn(1, model.embedding.embedding_dim)

    return {
        "model": model,
        "optimizer": optimizer,
        "loss_fn": loss_fn,
        "input_ids": input_ids,
        "target": target,
    }


# ---------------------------------------------------------------------------
# 测试类：课程学习吞吐量
# ---------------------------------------------------------------------------

@pytest.mark.perf
class TestCurriculumPerformance:
    """5 阶段课程学习吞吐量"""

    def test_full_epoch_throughput(self, curriculum_components):
        """完整 epoch（5 阶段各 10 步）总时长和 loss 变化。

        模拟 5 个课程阶段，每个阶段执行 10 步训练，记录 wall clock time。
        """
        model = curriculum_components["model"]
        optimizer = curriculum_components["optimizer"]
        loss_fn = curriculum_components["loss_fn"]
        x = curriculum_components["input_ids"]
        y = curriculum_components["target"]

        model.train()

        phase_results = []
        total_start = time.perf_counter()
        total_steps = 0

        for phase_info in CURRICULUM_PHASES:
            phase_name = phase_info["name"]
            phase_start = time.perf_counter()
            phase_losses = []

            for _ in range(10):  # 每阶段 10 步
                optimizer.zero_grad()
                outputs = model(x, phase=phase_name)

                # 用阶段对应的 loss key 计算总损失
                total_loss = 0.0
                for loss_key, weight in phase_info["loss_weights"].items():
                    if loss_key in outputs:
                        if outputs[loss_key].dim() > 2:
                            # logits 需要展平
                            total_loss = total_loss + weight * outputs[loss_key].mean()
                        else:
                            total_loss = total_loss + weight * loss_fn(outputs[loss_key], y)

                total_loss.backward()
                optimizer.step()
                phase_losses.append(float(total_loss.item()))
                total_steps += 1

            phase_elapsed = (time.perf_counter() - phase_start) * 1000.0
            phase_results.append({
                "phase": phase_name,
                "duration_ms": round(phase_elapsed, 1),
                "avg_loss": round(statistics.mean(phase_losses), 6),
            })

        total_elapsed = (time.perf_counter() - total_start) * 1000.0
        avg_per_step = total_elapsed / total_steps if total_steps > 0 else 0

        assert total_elapsed > 0, "总时长应大于 0"
        assert total_steps == 50, "应有 50 步训练"

        print(f"\n  5 阶段课程吞吐量 | 共 {total_steps} 步, 总时长 {total_elapsed:.0f}ms, 平均单步 {avg_per_step:.1f}ms")
        for r in phase_results:
            print(f"    {r['phase']}: {r['duration_ms']:.0f}ms  avg_loss={r['avg_loss']:.6f}")

    def test_phase_transition_cost(self, curriculum_components):
        """阶段切换开销（checkpoint save + weight stacking）。

        模拟保存 checkpoint 和权重堆叠的过程，测量每个阶段切换的耗时。
        """
        model = curriculum_components["model"]

        transition_costs = []

        for phase_info in CURRICULUM_PHASES:
            phase_name = phase_info["name"]

            t0 = time.perf_counter()
            # 模拟 checkpoint 保存
            _simulate_checkpoint_save(model)
            # 模拟权重堆叠
            _simulate_weight_stacking(model)
            cost_ms = (time.perf_counter() - t0) * 1000.0

            transition_costs.append({
                "phase": phase_name,
                "cost_ms": round(cost_ms, 3),
            })

        avg_cost = statistics.mean([t["cost_ms"] for t in transition_costs])
        max_cost = max(t["cost_ms"] for t in transition_costs)

        assert avg_cost > 0

        print(f"\n  阶段切换开销 | avg={avg_cost:.3f}ms  max={max_cost:.3f}ms")
        for t in transition_costs:
            print(f"    {t['phase']}: {t['cost_ms']:.3f}ms")
