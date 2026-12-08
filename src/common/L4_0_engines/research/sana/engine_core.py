# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
r"""天道高效扩散推理引擎 — Sana 核心模式整合引擎

SanaPatternsEngine 整合以下核心组件:
- LinearAttentionLite: O(N) 线性注意力
- FlowMatchSampler: 流匹配采样调度
- GLUMBConvBlock: 门控卷积前馈网络
- AdaLNSingleModulator: 时间条件注入
- PromptEnhancer: Prompt 自动增强
- MultiAxisRoPE: 多轴旋转位置编码
"""

import numpy as np
from typing import Any, Dict, Optional

from common.L1_0_definitions.types.sana.engine_types import (
    LinearAttentionLite,
    FlowMatchSampler,
    GLUMBConvBlock,
    AdaLNSingleModulator,
    PromptEnhancer,
    MultiAxisRoPE,
)


# ═══════════════════════════════════════════════════════
# Sana 模式总管
# ═══════════════════════════════════════════════════════
class SanaPatternsEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。SanaPatternsEngine是Sana核心模式整合引擎，线性注意力+Flow采样+GLUMBConv，属于研究层高效生成模式整合。)
    Sana 核心模式整合 — 线性注意力+Flow采样+GLUMBConv+增强"""

    def __init__(self, dim: int = 512):
        self.linear_attn = LinearAttentionLite(head_dim=dim // 8)
        self.flow_sampler = FlowMatchSampler(num_steps=20, flow_shift=3.0)
        self.glumb_conv = GLUMBConvBlock(dim=dim)
        self.ada_ln = AdaLNSingleModulator(dim=dim)
        self.prompt_enhancer = PromptEnhancer()
        self.rope = MultiAxisRoPE(axes_dim=[0, 16, 16])

    def simulate_diffusion_step(self, dim: int = 512,
                                 seq_len: int = 2048) -> Dict[str, Any]:
        """模拟完整扩散推理步骤"""
        head_dim = dim // 8
        B, H = 1, 8

        # 生成随机token
        q = np.random.randn(B, H, seq_len, head_dim).astype(np.float32)
        k = np.random.randn(B, H, seq_len // 4, head_dim).astype(np.float32)
        v = np.random.randn(B, H, seq_len // 4, head_dim).astype(np.float32)

        # 1. 线性注意力 vs 传统复杂度
        complexity_ratio = LinearAttentionLite.compute_complexity_ratio(
            seq_len, head_dim)

        # 2. 线性注意力前向
        out = self.linear_attn.forward(q, k, v, causal=True)

        # 3. Flow采样步
        self.flow_sampler.init_timesteps(20)
        sample_x = np.random.randn(B, 4, 32, 32).astype(np.float32)
        velocity = np.random.randn(B, 4, 32, 32).astype(np.float32) * 0.1

        # 模拟整个采样链
        final_x = sample_x.copy()
        for i in range(min(3, len(self.flow_sampler._timesteps))):
            t = self.flow_sampler._timesteps[i]
            final_x = self.flow_sampler.sample_step(final_x, velocity, t)

        # 4. GLUMBConv
        ff_in = np.random.randn(B, seq_len, dim).astype(np.float32)
        ff_out = self.glumb_conv.forward(ff_in)

        # 5. Prompt增强
        enhanced = self.prompt_enhancer.enhance("a cat")
        medium = self.prompt_enhancer.enhance(
            "a red cat sitting on a wooden table in a garden"
        )

        return {
            "complexity_ratio": f"{complexity_ratio:.0f}x faster at {seq_len} tokens",
            "attention_out_shape": str(out.shape),
            "flow_steps": len(self.flow_sampler._timesteps),
            "ff_out_shape": str(ff_out.shape),
            "enhanced_simple": enhanced,
            "enhanced_medium": medium,
        }

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "linear_attn": self.linear_attn.stats,
            "flow_sampler": self.flow_sampler.stats,
            "glumb_conv": self.glumb_conv.stats,
            "ada_ln": self.ada_ln.stats,
            "prompt_enhancer": self.prompt_enhancer.stats,
            "rope": self.rope.stats,
        }


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════
_default_sana: Optional[SanaPatternsEngine] = None


def get_sana_engine() -> SanaPatternsEngine:
    """获取 SanaPatternsEngine 全局单例"""
    global _default_sana
    if _default_sana is None:
        _default_sana = SanaPatternsEngine()
    return _default_sana


__all__ = [
    "SanaPatternsEngine",
    "get_sana_engine",
]
