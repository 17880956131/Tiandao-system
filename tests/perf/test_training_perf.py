"""
P3-F6-2：训练性能基准测试

测试范围：
  - 纯文本训练步延迟（无传感器 I/O）
  - 多模态训练步延迟（含传感器）
  - 梯度计算时间（forward + backward 占比）
  - 优化器更新耗时

使用 mock 模型和假数据进行测试。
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
# Mock 训练组件
# ---------------------------------------------------------------------------

class MockTrainableModel(nn.Module):
    """用于训练基准的轻量 mock 模型。

    模拟完整训练循环：forward + loss + backward + optimizer.step()
    """

    def __init__(self, d_model=128, vocab_size=821):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=2,
            dim_feedforward=512,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.lm_head = nn.Linear(d_model, vocab_size)

        # 多模态投影
        self.vision_proj = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(512, d_model),
        )
        self.audio_proj = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=8, stride=4),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
            nn.Linear(128, d_model),
        )
        self.sensory_encoder = nn.Sequential(
            nn.Linear(256, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, input_ids, vision=None, audio=None):
        emb = self.embedding(input_ids)

        if vision is not None:
            vf = self.vision_proj(vision)
            emb = emb + vf.unsqueeze(1) * 0.1

        if audio is not None:
            af = self.audio_proj(audio)
            emb = emb + af.unsqueeze(1) * 0.1

        hidden = self.encoder(emb)
        logits = self.lm_head(hidden)
        return logits, hidden


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def train_components():
    """模块级 fixture：返回模型、优化器和数据。"""
    if not _HAS_TORCH:
        pytest.skip("torch 未安装，跳过训练性能基准测试")

    model = MockTrainableModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    # 纯文本数据
    text_input = torch.randint(0, 800, (1, 32))
    text_target = torch.randint(0, 800, (1, 32))

    # 多模态数据
    vision = torch.randn(1, 3, 64, 64)
    audio = torch.randn(1, 1, 1600)

    return {
        "model": model,
        "optimizer": optimizer,
        "loss_fn": loss_fn,
        "text_input": text_input,
        "text_target": text_target,
        "vision": vision,
        "audio": audio,
    }


# ---------------------------------------------------------------------------
# 测试类：训练性能基准
# ---------------------------------------------------------------------------

@pytest.mark.perf
class TestTrainingPerformance:
    """训练性能基准"""

    def test_train_step_latency_pure_text(self, train_components):
        """纯文本训练步延迟（无传感器 I/O）。

        测量完整 train_step：forward + loss + backward + optimizer.step()
        """
        model = train_components["model"]
        optimizer = train_components["optimizer"]
        loss_fn = train_components["loss_fn"]
        x = train_components["text_input"]
        y = train_components["text_target"]

        model.train()

        # 预热
        for _ in range(3):
            optimizer.zero_grad()
            logits, _ = model(x)
            loss = loss_fn(logits.view(-1, logits.size(-1)), y.view(-1))
            loss.backward()
            optimizer.step()

        # 测量
        latencies_ms = []
        for _ in range(10):
            optimizer.zero_grad()
            t0 = time.perf_counter()
            logits, _ = model(x)
            loss = loss_fn(logits.view(-1, logits.size(-1)), y.view(-1))
            loss.backward()
            optimizer.step()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        p50 = sorted(latencies_ms)[len(latencies_ms) // 2]
        mean_ms = statistics.mean(latencies_ms)
        min_ms = min(latencies_ms)
        max_ms = max(latencies_ms)

        assert p50 > 0, "训练步延迟应大于 0"
        print(
            f"\n  纯文本训练步 | P50={p50:.2f}ms  mean={mean_ms:.2f}ms  "
            f"min={min_ms:.2f}ms  max={max_ms:.2f}ms"
        )

    def test_train_step_latency_multimodal(self, train_components):
        """多模态训练步延迟（含视觉 + 音频传感器）。

        模拟传感器数据注入后的完整训练步延迟。
        """
        model = train_components["model"]
        optimizer = train_components["optimizer"]
        loss_fn = train_components["loss_fn"]
        x = train_components["text_input"]
        y = train_components["text_target"]
        vision = train_components["vision"]
        audio = train_components["audio"]

        model.train()

        # 预热
        for _ in range(3):
            optimizer.zero_grad()
            logits, _ = model(x, vision=vision, audio=audio)
            loss = loss_fn(logits.view(-1, logits.size(-1)), y.view(-1))
            loss.backward()
            optimizer.step()

        # 测量
        latencies_ms = []
        for _ in range(10):
            optimizer.zero_grad()
            t0 = time.perf_counter()
            logits, _ = model(x, vision=vision, audio=audio)
            loss = loss_fn(logits.view(-1, logits.size(-1)), y.view(-1))
            loss.backward()
            optimizer.step()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        p50 = sorted(latencies_ms)[len(latencies_ms) // 2]
        mean_ms = statistics.mean(latencies_ms)
        min_ms = min(latencies_ms)
        max_ms = max(latencies_ms)

        assert p50 > 0
        print(
            f"\n  多模态训练步 | P50={p50:.2f}ms  mean={mean_ms:.2f}ms  "
            f"min={min_ms:.2f}ms  max={max_ms:.2f}ms"
        )

    def test_gradient_computation_time(self, train_components):
        """梯度计算时间（forward + backward 占比）。

        分别测量 forward 耗时、backward 耗时、以及各自占总计算时间的比例。
        """
        model = train_components["model"]
        loss_fn = train_components["loss_fn"]
        x = train_components["text_input"]
        y = train_components["text_target"]

        model.train()

        forward_times = []
        backward_times = []
        total_times = []

        for _ in range(10):
            model.zero_grad()

            # 测量 forward
            t0 = time.perf_counter()
            logits, _ = model(x)
            loss = loss_fn(logits.view(-1, logits.size(-1)), y.view(-1))
            t_forward = time.perf_counter() - t0

            # 测量 backward
            t1 = time.perf_counter()
            loss.backward()
            t_backward = time.perf_counter() - t1

            total_times.append(t_forward + t_backward)
            forward_times.append(t_forward)
            backward_times.append(t_backward)

        avg_forward = statistics.mean(forward_times) * 1000.0
        avg_backward = statistics.mean(backward_times) * 1000.0
        avg_total = statistics.mean(total_times) * 1000.0

        fwd_pct = (avg_forward / avg_total * 100) if avg_total > 0 else 0
        bwd_pct = (avg_backward / avg_total * 100) if avg_total > 0 else 0

        assert avg_forward > 0 and avg_backward > 0
        print(
            f"\n  梯度计算 | forward={avg_forward:.2f}ms ({fwd_pct:.0f}%)  "
            f"backward={avg_backward:.2f}ms ({bwd_pct:.0f}%)  "
            f"合计={avg_total:.2f}ms"
        )

    def test_optimizer_step_time(self, train_components):
        """优化器更新耗时。

        在 backward 后单独测量 optimizer.step() 的耗时。
        """
        model = train_components["model"]
        optimizer = train_components["optimizer"]
        loss_fn = train_components["loss_fn"]
        x = train_components["text_input"]
        y = train_components["text_target"]

        model.train()

        # 先构建 ready-to-step 状态
        step_times = []
        for _ in range(10):
            optimizer.zero_grad()
            logits, _ = model(x)
            loss = loss_fn(logits.view(-1, logits.size(-1)), y.view(-1))
            loss.backward()

            t0 = time.perf_counter()
            optimizer.step()
            step_times.append((time.perf_counter() - t0) * 1000.0)

        avg_step = statistics.mean(step_times)
        min_step = min(step_times)
        max_step = max(step_times)

        assert avg_step > 0
        print(
            f"\n  optimizer.step() | mean={avg_step:.3f}ms  "
            f"min={min_step:.3f}ms  max={max_step:.3f}ms"
        )
