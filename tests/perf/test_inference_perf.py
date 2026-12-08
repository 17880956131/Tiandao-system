"""
P3-F6-1：推理性能基准测试

测试范围：
  - lm_forward 单次推理延迟 (P50/P95/P99)
  - 吞吐量 (tokens/s)
  - 内存占用 (CPU RAM)

使用 mock SelfAssemblingModel 进行测试，不依赖全脑模型启动。
"""

import sys
import os
import time
import logging
import statistics

import pytest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

# 抑制非关键日志
for name in logging.root.manager.loggerDict:
    logging.getLogger(name).setLevel(logging.WARNING)

try:
    import psutil
    _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


# ---------------------------------------------------------------------------
# Mock 组件：轻量级假模型，模拟推理行为而不加载真实权重
# ---------------------------------------------------------------------------

class MockSelfAssemblingModel(nn.Module):
    """模拟 SelfAssemblingModel 的轻量推理行为。

    使用小型随机网络，模拟 lm_forward 的计算延迟特征。
    不加载任何真实权重，不访问文件系统。
    """

    def __init__(self):
        super().__init__()
        self.d_model = 128
        self.sensory_dim = 256
        self.vocab_size = 821

        # 轻量 token embedding
        self.embedding = nn.Embedding(self.vocab_size, self.d_model)

        # 小型 Transformer 编码器（2 层，用于模拟推理延迟）
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=2,
            dim_feedforward=512,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # LM head
        self.lm_head = nn.Linear(self.d_model, self.vocab_size)

        # 多模态投影（视觉、音频、传感器）
        self.vision_proj = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(32 * 16, self.d_model),
        )
        self.audio_proj = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=8, stride=4),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
            nn.Linear(128, self.d_model),
        )
        self.sensory_encoder = nn.Sequential(
            nn.Linear(self.sensory_dim, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )

        self.eval()

    def forward(self, input_ids):
        """纯语言前向"""
        if isinstance(input_ids, np.ndarray):
            input_ids = torch.from_numpy(input_ids).long()
        emb = self.embedding(input_ids)
        hidden = self.encoder(emb)
        logits = self.lm_head(hidden)
        return {"logits": logits, "hidden_states": hidden}

    def lm_forward(self, input_ids, sensory_context=None, audio_context=None, return_hidden=False):
        """多模态前向（语言 + 视觉 + 音频 + 传感器）"""
        if isinstance(input_ids, np.ndarray):
            input_ids = torch.from_numpy(input_ids).long()
        emb = self.embedding(input_ids)

        # 融合多模态上下文
        if sensory_context is not None:
            if isinstance(sensory_context, np.ndarray):
                sensory_context = torch.from_numpy(sensory_context).float()
            vis_feat = self.vision_proj(sensory_context)
            emb = emb + vis_feat.unsqueeze(1) * 0.1

        if audio_context is not None:
            if isinstance(audio_context, np.ndarray):
                audio_context = torch.from_numpy(audio_context).float()
            aud_feat = self.audio_proj(audio_context)
            emb = emb + aud_feat.unsqueeze(1) * 0.1

        hidden = self.encoder(emb)
        logits = self.lm_head(hidden)

        result = {"logits": logits}
        if return_hidden:
            result["hidden_states"] = hidden
        return result


def _compute_percentiles(values):
    """计算 P50 / P95 / P99"""
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    if n == 0:
        return 0, 0, 0

    def _p(pct):
        idx = max(0, int(n * pct / 100.0) - 1)
        return sorted_vals[min(idx, n - 1)]

    return _p(50), _p(95), _p(99)


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mock_model():
    """模块级 fixture：创建并返回轻量 mock 模型。"""
    if not _HAS_TORCH:
        pytest.skip("torch 未安装，跳过性能基准测试")
    model = MockSelfAssemblingModel()
    return model


# ---------------------------------------------------------------------------
# 测试类：推理性能基准
# ---------------------------------------------------------------------------

@pytest.mark.perf
class TestInferencePerformance:
    """推理性能基准"""

    def test_lm_forward_latency(self, mock_model):
        """单次 lm_forward 延迟 (P50/P95/P99)。

        预热 3 次后，测量 10 次推理延迟并计算百分位数。
        """
        model = mock_model
        input_ids = np.random.randint(0, 800, size=(1, 32))

        # 预热
        for _ in range(3):
            with torch.no_grad():
                model.forward(input_ids)

        # 测量
        latencies_ms = []
        for _ in range(10):
            t0 = time.perf_counter()
            with torch.no_grad():
                model.forward(input_ids)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

        p50, p95, p99 = _compute_percentiles(latencies_ms)
        mean_ms = statistics.mean(latencies_ms)

        assert p50 > 0, "P50 延迟应大于 0"
        assert p95 >= p50, "P95 应 >= P50"
        assert p99 >= p95, "P99 应 >= P95"

        print(
            f"\n  lm_forward 延迟 | P50={p50:.2f}ms  P95={p95:.2f}ms  "
            f"P99={p99:.2f}ms  mean={mean_ms:.2f}ms"
        )

    def test_lm_forward_throughput(self, mock_model):
        """吞吐量 (tokens/s)。

        固定 128 tokens 输入，批量推理 10 次测量吞吐。
        """
        model = mock_model
        seq_len = 128
        input_ids = np.random.randint(0, 800, size=(1, seq_len))

        # 预热
        for _ in range(2):
            with torch.no_grad():
                model.forward(input_ids)

        # 批量推理
        n_runs = 10
        total_tokens = 0
        total_time = 0.0

        for _ in range(n_runs):
            t0 = time.perf_counter()
            with torch.no_grad():
                model.forward(input_ids)
            elapsed = time.perf_counter() - t0
            total_time += elapsed
            total_tokens += seq_len

        tokens_per_sec = total_tokens / total_time if total_time > 0 else 0

        assert tokens_per_sec > 0, "吞吐量应大于 0"
        print(f"\n  吞吐量 | {tokens_per_sec:.1f} tokens/s  (共 {total_tokens} tokens, {total_time:.3f}s)")

    def test_memory_footprint(self, mock_model):
        """内存占用 (CPU RAM)。

        通过 psutil 获取进程 RSS 内存占用。
        """
        if not _HAS_PSUTIL:
            pytest.skip("psutil 未安装，跳过内存基准测试")

        process = psutil.Process()
        rss_mb = process.memory_info().rss / (1024 * 1024)

        assert rss_mb > 0, "内存占用应大于 0"
        print(f"\n  CPU RAM 占用 | {rss_mb:.1f} MB")

    def test_multimodal_inference_latency(self, mock_model):
        """多模态推理延迟（语言+视觉+音频）。"""
        model = mock_model
        input_ids = np.random.randint(0, 800, size=(1, 32))
        vis = np.random.randn(1, 3, 64, 64).astype(np.float32)
        aud = np.random.randn(1, 1, 1600).astype(np.float32)

        # 预热
        for _ in range(3):
            with torch.no_grad():
                model.lm_forward(input_ids, sensory_context=vis, audio_context=aud, return_hidden=True)

        # 测量
        latencies_ms = []
        for _ in range(10):
            t0 = time.perf_counter()
            with torch.no_grad():
                model.lm_forward(input_ids, sensory_context=vis, audio_context=aud, return_hidden=True)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        p50, p95, p99 = _compute_percentiles(latencies_ms)
        mean_ms = statistics.mean(latencies_ms)

        assert p50 > 0
        print(
            f"\n  多模态推理延迟 | P50={p50:.2f}ms  P95={p95:.2f}ms  "
            f"P99={p99:.2f}ms  mean={mean_ms:.2f}ms"
        )
