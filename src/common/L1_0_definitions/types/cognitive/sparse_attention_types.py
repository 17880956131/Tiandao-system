# -*- coding: utf-8 -*-
"""稀疏注意力配置类型定义 — 从 L4 下沉到 L1

包含 MiniCPM InfLLM-V2 + SALA 架构相关的配置类和枚举
"""

from dataclasses import dataclass, field
from enum import Enum


class QuantMethod(Enum):
    """MiniCPM 量化方法"""
    AWQ = "awq"     # Activation-aware Weight Quantization
    GPTQ = "gptq"   # GPTQ 分层量化+最优脑外科
    BNB = "bnb"     # BitsAndBytes NF4双重量化


class DeployTier(Enum):
    """MiniCPM 部署层级"""
    HF = "huggingface"       # 标准推理
    VLLM = "vllm"           # PagedAttention高性能
    SGLANG = "sglang"       # RadixAttention高性能
    CPM_CU = "cpm_cu"       # 自研CUDA (稀疏+量化)
    LLAMA_CPP = "llama_cpp" # 消费级CPU
    MLX = "mlx"             # Apple Silicon


@dataclass
class SparseAttentionConfig:
    """MiniCPM InfLLM-V2 稀疏注意力 — 配置驱动的稀疏计算

    MiniCPM4 配置:
      kernal_size=32, kernal_stride=16
      init_blocks=1, block_size=64
      window_size=2048, topk=64
      dense_len=8192, use_nope=False

    设计原则:
      - 每个token仅关注不足5%的KV块
      - 短序列(<dense_len)自动降级为全注意力
      - CE Loss驱动选块训练, 非启发式
    """

    kernel_size: int = 32
    kernel_stride: int = 16
    init_blocks: int = 1
    block_size: int = 64
    window_size: int = 2048
    topk: int = 64
    dense_len: int = 8192
    use_nope: bool = False
    sparsity_ratio: float = 0.05
    speedup_factor: float = 7.0


@dataclass
class QuantConfig:
    """MiniCPM 统一量化配置"""
    method: QuantMethod = QuantMethod.AWQ
    w_bit: int = 4
    group_size: int = 128
    zero_point: bool = True
    version: str = "GEMM"
    desc_act: bool = True
    use_triton: bool = True
    bnb_quant_type: str = "nf4"
    double_quant: bool = True
    llm_int8_threshold: float = 6.0
    calib_samples: int = 512


@dataclass
class DeployConfig:
    """MiniCPM 部署配置"""
    tier: DeployTier = DeployTier.HF
    tensor_parallel: int = 1
    gpu_memory_utilization: float = 0.9
    max_model_len: int = 8192
    dtype: str = "float16"
    max_num_seqs: int = 256
    enable_prefix_caching: bool = True
    speculative_model: str = ""
    num_speculative_tokens: int = 0
    n_gpu_layers: int = -1
