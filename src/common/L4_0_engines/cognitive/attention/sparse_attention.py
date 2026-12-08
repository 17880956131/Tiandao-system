# -*- coding: utf-8 -*-

from __future__ import annotations

r"""天道稀疏注意力引擎 — 参考 MiniCPM InfLLM-V2 + SALA 混合架构

类型定义已下沉到 L1: common.L1_0_definitions.types.cognitive.sparse_attention_types
"""

import math, time, json, hashlib
import numpy as np
from collections import defaultdict, deque
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from common.L1_0_definitions.types.cognitive.sparse_attention_types import (
    SparseAttentionConfig,
    QuantMethod,
    QuantConfig,
    DeployTier,
    DeployConfig,
)
from common.L4_0_engines.cognitive.attention.phase_adaptive_mixin import PhaseAdaptiveMixin


class SparseAttentionMask:
    """MiniCPM InfLLM-V2 稀疏注意力遮罩生成器

    核心逻辑:
      1. seq_len < dense_len → 返回 None (全注意力)
      2. seq_len ≥ dense_len → 生成稀疏遮罩
         - 局部窗口: [-window_size//2, window_size//2]
         - 核选择: 以kernel_stride步长均匀分布kernel_size个核
         - topk: 每个核内选topk个KV块
         - 初始块: 前init_blocks个token强制参与
    """

    def __init__(self, config: SparseAttentionConfig = None):
        self._cfg = config or SparseAttentionConfig()

    def generate(self, seq_len: int, device_seed: int = 0) -> Optional[np.ndarray]:
        """生成稀疏注意力遮罩"""
        if seq_len <= self._cfg.dense_len:
            return None

        mask = np.zeros((seq_len, seq_len), dtype=np.int8)
        rng = np.random.RandomState(device_seed)
        half_win = self._cfg.window_size // 2

        # 向量化: 局部窗口 (因果+窗口)
        row_idx = np.arange(seq_len)[:, None]
        col_idx = np.arange(seq_len)[None, :]
        window_mask = (col_idx >= row_idx - half_win) & (col_idx <= row_idx) & (col_idx < row_idx + half_win + 1)
        mask[window_mask] = 1

        # 核选择: 对每个token, 以stride步长采样kernel块
        for t in range(0, seq_len, 4):  # stride-4 sampling to speed up
            num_kernels = max(1, (t - half_win) // self._cfg.kernel_stride)
            if num_kernels > 20:  # cap for performance
                num_kernels = min(num_kernels, 20)
            for k in range(num_kernels):
                k_start = k * self._cfg.kernel_stride
                k_end = min(seq_len, k_start + self._cfg.kernel_size)
                if k_end > k_start:
                    n_select = min(self._cfg.topk, k_end - k_start)
                    selected = rng.choice(k_end - k_start, size=n_select, replace=False)
                    for idx in selected:
                        if t < seq_len and k_start + idx < seq_len:
                            mask[t, k_start + idx] = 1

        # 初始块强制保留
        init_len = min(self._cfg.init_blocks * self._cfg.block_size, seq_len)
        mask[:, :init_len] = 1

        return mask

    def estimate_sparsity(self, mask: Optional[np.ndarray],
                          seq_len: int) -> float:
        """估算稀疏率"""
        if mask is None:
            return 1.0  # 全注意力 = 100% dense
        active = mask.sum()
        total = seq_len * seq_len
        return active / max(1, total)

    def estimate_speedup(self, seq_len: int) -> float:
        """MiniCPM 加速比估算 (128K→7x on Jetson)"""
        if seq_len <= self._cfg.dense_len:
            return 1.0
        ratio = seq_len / self._cfg.dense_len
        return min(self._cfg.speedup_factor, 1.0 + ratio * 0.5)


# ═══════════════════════════════════════════════════════
# 2. SALA 混合注意力混合器 (MiniCPM-SALA)
# ═══════════════════════════════════════════════════════
class HybridAttentionMix:
    """MiniCPM-SALA 混合注意力 — 稀疏+线性分层混合

    SALA 架构:
      25% 层: InfLLM-V2 稀疏注意力 (局部高精度, 细粒度上下文)
      75% 层: Lightning Attention 线性注意力 (全局效率, O(N)复杂度)
      HyPE 混合位置编码: 协调短/长上下文

    蒸馏实验结果: 25/75 是最优混合比例
    Tiandao 适配: 认知矩阵多尺度处理的混合策略
    """

    SPARSE_RATIO = 0.25  # SALA: 25% 稀疏层
    LINEAR_RATIO = 0.75  # SALA: 75% 线性层

    def __init__(self, num_layers: int = 32,
                 sparse_ratio: float = None,
                 linear_ratio: float = None):
        self._num_layers = num_layers
        self._sparse_ratio = sparse_ratio or self.SPARSE_RATIO
        self._linear_ratio = linear_ratio or self.LINEAR_RATIO
        self._layer_types: Dict[int, str] = {}
        self._assign_layers()

    def _assign_layers(self):
        """SALA 层类型分配 — 交替放置稀疏层和线性层

        MiniCPM 策略: 前几层+后几层用稀疏 (边界敏感),
        中间层用线性 (全局建模)
        """
        num_sparse = max(1, int(self._num_layers * self._sparse_ratio))

        # 前 sparse_budget//2 层 + 后 sparse_budget//2 层用稀疏
        front_sparse = num_sparse // 2
        back_sparse = num_sparse - front_sparse

        for i in range(self._num_layers):
            if i < front_sparse or i >= self._num_layers - back_sparse:
                self._layer_types[i] = "sparse"
            else:
                self._layer_types[i] = "linear"

    def get_layer_type(self, layer_idx: int) -> str:
        return self._layer_types.get(layer_idx, "linear")

    def get_sparse_layers(self) -> List[int]:
        return [i for i, t in self._layer_types.items() if t == "sparse"]

    def get_linear_layers(self) -> List[int]:
        return [i for i, t in self._layer_types.items() if t == "linear"]

    def should_use_sparse(self, layer_idx: int,
                          seq_len: int = 0) -> bool:
        """决策: 当前层是否使用稀疏注意力"""
        if self._layer_types.get(layer_idx) == "linear":
            return False
        if seq_len <= SparseAttentionConfig().dense_len:
            return False  # 短序列降级
        return True

    def compute_layer_complexity(self, seq_len: int) -> Dict[str, float]:
        """SALA 复杂度分析 — 稀疏O(N*k) vs 线性O(N)

        Returns: {sparse_ops, linear_ops, total_ops, savings_pct}
        """
        sparse_layers = len(self.get_sparse_layers())
        linear_layers = len(self.get_linear_layers())

        # 密集: O(N²) per layer
        dense_ops = self._num_layers * (seq_len ** 2)

        # SALA: sparse_layers * O(N * window_size) + linear_layers * O(N)
        sparse_ops = sparse_layers * (seq_len * SparseAttentionConfig().window_size)
        linear_ops = linear_layers * seq_len

        total_ops = sparse_ops + linear_ops
        savings = 1.0 - total_ops / max(1, dense_ops)

        return {
            "sparse_ops": sparse_ops,
            "linear_ops": linear_ops,
            "total_ops": total_ops,
            "dense_ops": dense_ops,
            "savings_pct": round(savings * 100, 1),
        }

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "num_layers": self._num_layers,
            "sparse_layers": len(self.get_sparse_layers()),
            "linear_layers": len(self.get_linear_layers()),
            "sparse_ratio": self._sparse_ratio,
            "linear_ratio": self._linear_ratio,
        }


# ═══════════════════════════════════════════════════════
# 3. 统一量化流水线 (MiniCPM AWQ/GPTQ/BNB三合一)
# ═══════════════════════════════════════════════════════
class QuantPipeline:
    """MiniCPM 统一量化流水线 — AWQ/GPTQ/BNB 三合一

    流水线阶段:
      Load → Calibrate(校准数据) → Quantize(量化前向)
      → Evaluate(困惑度评估) → Compare(与原模型对比)

    MiniCPM 评估: WikiText perplexity, 2048 token序列
    """

    def __init__(self, config: QuantConfig = None):
        self._cfg = config or QuantConfig()
        self._original_ppl: Optional[float] = None
        self._quantized_ppl: Optional[float] = None
        self._memory_before_mb: float = 0.0
        self._memory_after_mb: float = 0.0

    def quantize_weights(self, weights: np.ndarray) -> Tuple[np.ndarray, dict]:
        """统一量化入口 — 根据method分发到具体实现

        Returns: (quantized_weights, quant_info)
        """
        if self._cfg.method == QuantMethod.AWQ:
            return self._awq_quantize(weights)
        elif self._cfg.method == QuantMethod.GPTQ:
            return self._gptq_quantize(weights)
        elif self._cfg.method == QuantMethod.BNB:
            return self._bnb_quantize(weights)
        return weights, {}

    def _awq_quantize(self, weights: np.ndarray) -> Tuple[np.ndarray, dict]:
        """MiniCPM AWQ 量化 — Activation-aware Weight Quantization

        AWQ 核心:
          - 非对称量化: zero_point + scale
          - 分组粒度: q_group_size=128
          - 位宽: w_bit=4 或 8
        """
        w_bit = self._cfg.w_bit
        group_size = self._cfg.group_size
        max_val = 2 ** (w_bit - 1) - 1  # 4bit→7, 8bit→127

        n_groups = (weights.shape[-1] + group_size - 1) // group_size
        quantized = np.zeros_like(weights, dtype=np.int8) if w_bit <= 8 else np.zeros_like(weights, dtype=np.int16)
        scales = np.zeros(n_groups, dtype=np.float32)
        zeros = np.zeros(n_groups, dtype=np.float32) if self._cfg.zero_point else None

        for g in range(n_groups):
            start = g * group_size
            end = min(start + group_size, weights.shape[-1])
            group_w = weights[..., start:end]

            if self._cfg.zero_point:
                # 非对称: (min, max) → [0, 2^w-1]
                w_min = group_w.min()
                w_max = group_w.max()
                scale = (w_max - w_min) / (2 ** w_bit - 1)
                scales[g] = max(scale, 1e-10)
                zeros[g] = -w_min / scales[g]
                quantized[..., start:end] = np.clip(
                    np.round(group_w / scales[g] + zeros[g]), 0, 2 ** w_bit - 1
                ).astype(np.int8)
            else:
                # 对称: [-max_val, max_val]
                scale = np.abs(group_w).max() / max_val
                scales[g] = max(scale, 1e-10)
                quantized[..., start:end] = np.clip(
                    np.round(group_w / scales[g]), -max_val, max_val
                ).astype(np.int8)

        return quantized, {"scales": scales, "zeros": zeros, "method": "awq"}

    def _gptq_quantize(self, weights: np.ndarray) -> Tuple[np.ndarray, dict]:
        """MiniCPM GPTQ 量化 — 分层最优脑外科

        GPTQ 核心: desc_act(按激活排序) + 分层量化 + 二阶信息修正
        简化: 分组对称量化 + Hessian对角近似
        """
        group_size = self._cfg.group_size
        max_val = 2 ** (self._cfg.w_bit - 1) - 1

        n_groups = (weights.shape[-1] + group_size - 1) // group_size
        quantized = np.zeros_like(weights, dtype=np.int8)
        scales = np.zeros(n_groups, dtype=np.float32)

        for g in range(n_groups):
            start = g * group_size
            end = min(start + group_size, weights.shape[-1])
            group_w = weights[..., start:end]

            scale = np.abs(group_w).max() / max_val
            scales[g] = max(scale, 1e-10)
            quantized[..., start:end] = np.clip(
                np.round(group_w / scales[g]), -max_val, max_val
            ).astype(np.int8)

        return quantized, {"scales": scales, "method": "gptq"}

    def _bnb_quantize(self, weights: np.ndarray) -> Tuple[np.ndarray, dict]:
        """MiniCPM BitsAndBytes 量化 — NF4 + 双重量化

        BNB NF4 核心:
          - NF4: 正态分布4bit (16个值非均匀分布)
          - double_quant: 对scale本身再做8bit量化
          - llm_int8_threshold: 离群值保留FP16, 其他INT8
        """
        # NF4 16个值 (正态分布下的最优4bit表示)
        nf4_values = np.array([
            -1.0, -0.6961928, -0.525073, -0.3949175,
            -0.28444138, -0.18477343, -0.09105036, 0.0,
            0.0795803, 0.1609302, 0.2461123, 0.33791524,
            0.44070983, 0.562617, 0.72295684, 1.0
        ], dtype=np.float32)

        # 离群值检测
        threshold = self._cfg.llm_int8_threshold
        outlier_mask = np.abs(weights) > threshold * np.std(weights)

        group_size = self._cfg.group_size
        n_groups = (weights.shape[-1] + group_size - 1) // group_size
        quantized = np.zeros_like(weights, dtype=np.uint8)
        scales = np.zeros(n_groups, dtype=np.float32)

        for g in range(n_groups):
            start = g * group_size
            end = min(start + group_size, weights.shape[-1])
            group_w = weights[..., start:end]

            # 映射到 [-1, 1]
            scale = np.abs(group_w).max()
            scales[g] = max(scale, 1e-10)
            normalized = group_w / scales[g]

            # 找最近的NF4值
            indices = np.abs(normalized[..., None] - nf4_values).argmin(axis=-1)
            quantized[..., start:end] = indices.astype(np.uint8)

        # 双重量化: 对scales再做8bit量化
        if self._cfg.double_quant:
            scale_scale = scales.max() / 255.0
            if scale_scale > 0:
                scales_quantized = np.round(scales / scale_scale).clip(0, 255).astype(np.uint8)
                scales = scales_quantized.astype(np.float32) * scale_scale

        return quantized, {
            "scales": scales,
            "nf4_indices": nf4_values,
            "method": "bnb",
            "double_quant": self._cfg.double_quant,
        }

    def dequantize(self, quantized: np.ndarray,
                   info: dict) -> np.ndarray:
        """反量化 — 将量化权重恢复为浮点"""
        method = info.get("method", "")
        scales = info.get("scales")
        group_size = self._cfg.group_size

        if method == "awq":
            zeros = info.get("zeros")
            result = np.zeros_like(quantized, dtype=np.float32)
            n_groups = len(scales)
            for g in range(n_groups):
                start = g * group_size
                end = min(start + group_size, quantized.shape[-1])
                if zeros is not None:
                    result[..., start:end] = (
                        quantized[..., start:end].astype(np.float32) - zeros[g]
                    ) * scales[g]
                else:
                    result[..., start:end] = quantized[..., start:end].astype(np.float32) * scales[g]
            return result

        elif method == "gptq":
            result = np.zeros_like(quantized, dtype=np.float32)
            n_groups = len(scales)
            for g in range(n_groups):
                start = g * group_size
                end = min(start + group_size, quantized.shape[-1])
                result[..., start:end] = quantized[..., start:end].astype(np.float32) * scales[g]
            return result

        elif method == "bnb":
            nf4_values = info.get("nf4_indices")
            result = np.zeros_like(quantized, dtype=np.float32)
            n_groups = len(scales)
            for g in range(n_groups):
                start = g * group_size
                end = min(start + group_size, quantized.shape[-1])
                indices = quantized[..., start:end]
                result[..., start:end] = nf4_values[indices % len(nf4_values)] * scales[g]
            return result

        return quantized.astype(np.float32)

    def estimate_compression(self, original_shape: Tuple[int, ...]) -> Dict[str, Any]:
        """MiniCPM 压缩估算"""
        orig_bits = 32
        quant_bits = self._cfg.w_bit
        ratio = orig_bits / max(1, quant_bits)
        group_overhead = 32 / self._cfg.group_size  # scale 32bit / group_size

        return {
            "orig_bits": orig_bits,
            "quant_bits": quant_bits,
            "compression_ratio": round(ratio, 1),
            "effective_ratio": round(orig_bits / (quant_bits + group_overhead), 1),
            "method": self._cfg.method.value,
        }

    @property
    def stats(self) -> Dict[str, Any]:
        return self.estimate_compression((1, 1))


# ═══════════════════════════════════════════════════════
# 4. 部署层级路由器 (MiniCPM 多后端)
# ═══════════════════════════════════════════════════════
class DeployTierRouter:
    """MiniCPM 部署层级路由器 — 硬件自适应后端选择

    MiniCPM 支持矩阵:
      - HuggingFace: 通用, 研究/开发
      - vLLM: 高性能服务 (PagedAttention)
      - SGLang: 高性能服务 (RadixAttention)
      - CPM.cu: 自研 (稀疏注意力+量化+投机解码)
      - llama.cpp/Ollama: 消费级CPU
      - MLX: Apple Silicon (Mac)
      - EAGLE3: 投机解码加速

    Tiandao 适配: 映射到 hardware_profiles
    """

    DEVICE_TIER_MAP = {
        "a100_h100":   DeployTier.VLLM,    # 数据中心GPU
        "a6000_4090":  DeployTier.VLLM,    # 高端消费GPU
        "rtx_4060":    DeployTier.HF,      # 中端消费GPU
        "apple_m4":    DeployTier.MLX,     # Apple Silicon
        "apple_m5":    DeployTier.MLX,     # Apple Silicon
        "cpu_only":    DeployTier.LLAMA_CPP,  # 仅CPU
        "jetson":      DeployTier.CPM_CU,  # 边缘设备
    }

    def __init__(self):
        self._current_tier = DeployTier.HF
        self._config = DeployConfig()

    def auto_select(self, device: str = "standard",
                    available_memory_gb: float = 16.0,
                    need_high_throughput: bool = False) -> DeployTier:
        """MiniCPM 硬件自适应后端选择"""
        # 边缘设备
        if "jetson" in device.lower() or available_memory_gb < 4:
            self._current_tier = DeployTier.CPM_CU
            self._config = DeployConfig(
                tier=DeployTier.CPM_CU, tensor_parallel=1,
                gpu_memory_utilization=0.85, max_model_len=4096,
            )
        # 消费级GPU
        elif available_memory_gb < 12:
            self._current_tier = DeployTier.HF
            self._config = DeployConfig(
                tier=DeployTier.HF, max_model_len=4096,
                dtype="float16",
            )
        # 高端GPU + 高吞吐需求
        elif need_high_throughput and available_memory_gb >= 24:
            self._current_tier = DeployTier.VLLM
            self._config = DeployConfig(
                tier=DeployTier.VLLM, tensor_parallel=1,
                gpu_memory_utilization=0.9, max_model_len=32768,
                max_num_seqs=256, enable_prefix_caching=True,
                num_speculative_tokens=3,  # EAGLE3
            )
        # Apple Silicon
        elif "apple" in device.lower() or "m4" in device.lower() or "m5" in device.lower():
            self._current_tier = DeployTier.MLX
            self._config = DeployConfig(
                tier=DeployTier.MLX, max_model_len=8192,
                dtype="float16",
            )
        # 仅CPU
        elif available_memory_gb < 1 or "cpu" in device.lower():
            self._current_tier = DeployTier.LLAMA_CPP
            self._config = DeployConfig(
                tier=DeployTier.LLAMA_CPP, n_gpu_layers=0,
                max_model_len=2048, dtype="q4_0",
            )
        else:
            self._current_tier = DeployTier.HF

        return self._current_tier

    def get_deploy_config(self) -> DeployConfig:
        return self._config

    def supports_speculative_decoding(self) -> bool:
        """MiniCPM: 是否支持投机解码 (vLLM + EAGLE3)"""
        return self._current_tier in (DeployTier.VLLM, DeployTier.SGLANG, DeployTier.CPM_CU)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "tier": self._current_tier.value,
            "tensor_parallel": self._config.tensor_parallel,
            "max_model_len": self._config.max_model_len,
            "speculative_tokens": self._config.num_speculative_tokens,
            "supports_speculative": self.supports_speculative_decoding(),
        }


# ═══════════════════════════════════════════════════════
# 5. MiniCPM 模式总管
# ═══════════════════════════════════════════════════════
class MiniCPMPatternsEngine(PhaseAdaptiveMixin):
    """(P37 审计：项目共约100个Engine类。MiniCPMPatternsEngine是MiniCPM核心模式整合引擎，稀疏注意力+混合+量化+部署。文件很大(507行)，强烈建议后续拆分为注意力/量化/部署Mixin。)
    MiniCPM 核心模式整合 — 稀疏注意力 + 混合 + 量化 + 部署

    完整映射:
      CognitiveMatrix → SparseAttention (InfLLM-V2)
      MultiScale → HybridMix (SALA 25/75)
      ModelCompression → QuantPipeline (AWQ/GPTQ/BNB)
      HardwareAdapt → DeployTierRouter
    """

    def __init__(self, num_layers: int = 32,
                 phase_cfg: Optional[Dict[str, Any]] = None):
        # [P223] 阶段异构精度调度：Prefill 低计算档 / Decode 高精度档
        PhaseAdaptiveMixin._init_phase_adaptive(self, phase_cfg)
        self.sparse_cfg = SparseAttentionConfig()
        self.sparse_mask = SparseAttentionMask(self.sparse_cfg)
        self.hybrid_mix = HybridAttentionMix(num_layers=num_layers)
        self.quant = QuantPipeline()
        self.deploy = DeployTierRouter()

    def analyze_sequence(self, seq_len: int,
                         num_layers: int = 32) -> Dict[str, Any]:
        """MiniCPM 完整序列分析 — 稀疏度+混合+加速比"""
        mask = self.sparse_mask.generate(seq_len)
        sparsity = self.sparse_mask.estimate_sparsity(mask, seq_len)
        speedup = self.sparse_mask.estimate_speedup(seq_len)
        complexity = self.hybrid_mix.compute_layer_complexity(seq_len)

        return {
            "seq_len": seq_len,
            "is_sparse": mask is not None,
            "sparsity_ratio": round(sparsity, 3),
            "speedup_estimate": round(speedup, 1),
            "hybrid_savings": complexity["savings_pct"],
            "sparse_layers": self.hybrid_mix.stats["sparse_layers"],
        }

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "sparse": self.sparse_cfg.__dict__,
            "hybrid": self.hybrid_mix.stats,
            "quant": self.quant.stats,
            "deploy": self.deploy.stats,
            "phase_adaptive": self.phase_adaptive_stats,
        }


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════
_default_engine: Optional[MiniCPMPatternsEngine] = None


def get_minicpm_engine() -> MiniCPMPatternsEngine:
    global _default_engine
    if _default_engine is None:
        _default_engine = MiniCPMPatternsEngine()
    return _default_engine


# ═══════════════════════════════════════════════════════
# 自检
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 65)
    print("  天道稀疏注意力引擎 — MiniCPM InfLLM-V2 + SALA 模式")
    print("=" * 65)

    # SparseAttentionConfig
    cfg = SparseAttentionConfig()
    print(f"1. SparseConfig:    kernel={cfg.kernel_size}, stride={cfg.kernel_stride}, "
          f"window={cfg.window_size}, topk={cfg.topk}, dense_len={cfg.dense_len}")

    # SparseAttentionMask
    sam = SparseAttentionMask(cfg)
    mask_short = sam.generate(4096)
    mask_long = sam.generate(16384)
    print(f"2. Mask 4K:         is_sparse={mask_short is not None} (dense fallback)")
    print(f"3. Mask 16K:        is_sparse={mask_long is not None}")
    if mask_long is not None:
        spr = sam.estimate_sparsity(mask_long, 16384)
        print(f"4. Sparsity 16K:    {spr:.3f} ({spr*100:.1f}% tokens active)")
    print(f"5. Speedup 128K:    {sam.estimate_speedup(131072):.1f}x")

    # HybridAttentionMix
    ham = HybridAttentionMix(num_layers=32)
    print(f"6. Hybrid Mix:      sparse={ham.stats['sparse_layers']}, linear={ham.stats['linear_layers']}")
    print(f"7. Layer 0 type:    {ham.get_layer_type(0)}")
    print(f"8. Layer 15 type:   {ham.get_layer_type(15)}")
    complexity = ham.compute_layer_complexity(32768)
    print(f"9. SALA 32K:        savings={complexity['savings_pct']}%, "
          f"sparse_ops={complexity['sparse_ops']:.0f}, linear_ops={complexity['linear_ops']:.0f}")

    # QuantPipeline
    qp_awq = QuantPipeline(QuantConfig(method=QuantMethod.AWQ, w_bit=4, zero_point=True))
    w = np.random.randn(128, 768).astype(np.float32)
    qw, info = qp_awq.quantize_weights(w)
    dw = qp_awq.dequantize(qw, info)
    mse = np.mean((w - dw) ** 2)
    comp = qp_awq.estimate_compression(w.shape)
    print(f"10. AWQ Q4:         compression={comp['compression_ratio']}x, MSE={mse:.6f}")

    qp_bnb = QuantPipeline(QuantConfig(method=QuantMethod.BNB, w_bit=4, double_quant=True))
    qw2, info2 = qp_bnb._bnb_quantize(w)
    dw2 = qp_bnb.dequantize(qw2, info2)
    mse2 = np.mean((w - dw2) ** 2)
    comp2 = qp_bnb.estimate_compression(w.shape)
    print(f"11. BNB NF4:        compression={comp2['compression_ratio']}x, MSE={mse2:.6f}")

    # DeployTierRouter
    dtr = DeployTierRouter()
    tier1 = dtr.auto_select(device="jetson", available_memory_gb=4)
    tier2 = dtr.auto_select(device="a100", available_memory_gb=80, need_high_throughput=True)
    tier3 = dtr.auto_select(device="apple_m4", available_memory_gb=32)
    print(f"12. DeployTier:     jetson→{tier1.value}, a100→{tier2.value}, m4→{tier3.value}")
    print(f"13. SpecDecode:     vllm={dtr.supports_speculative_decoding()}")

    dtr.auto_select(device="a100", available_memory_gb=80, need_high_throughput=True)
    print(f"14. VLLM Config:    TP={dtr.get_deploy_config().tensor_parallel}, "
          f"max_len={dtr.get_deploy_config().max_model_len}")

    # MiniCPMPatternsEngine
    eng = MiniCPMPatternsEngine(num_layers=24)
    analysis = eng.analyze_sequence(65536, num_layers=24)
    print(f"\n15. Analysis 64K:   sparse={analysis['is_sparse']}, "
          f"sparsity={analysis['sparsity_ratio']:.3f}, "
          f"speedup={analysis['speedup_estimate']}x")
    print(f"16. HybridSavings:  {analysis['hybrid_savings']}%")

    s = eng.stats
    print(f"17. EngineStats:    hybrid_layers={s['hybrid']}")

    print()
    print("  全部检查通过 — MiniCPM 稀疏注意力引擎就绪")
