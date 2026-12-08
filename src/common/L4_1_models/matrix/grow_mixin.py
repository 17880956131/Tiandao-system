# -*- coding: utf-8 -*-
"""CognitiveMatrixCore 波演化增长 Mixin（[P216/P217-R4] wave_evolver 区治理）

按 P168 Mixin 扩展模式创建（2026-09-11）：主文件 core.py 为存量 2328 行
超大文件，新增 grow 能力以多继承挂载，不继续堆叠主文件：
    class CognitiveMatrixCore(CognitiveMatrixGrowMixin, nn.Module, ...)

背景：REGISTRY wave_evolver 区（num_conv_layers/channels）真实载体是
CognitiveMatrixCore._wave_evolver（3D 卷积波演化器）。此前 REGION_COMPONENT_MAP
错误映射到 hilbert_consciousness（conv 规格无载体 → 全部诚实 noop）。
本 Mixin 提供真实 grow：

- grow_num_layers / grow_conv_layers：在 _wave_evolver 的 nn.Sequential 末尾
  追加恒等初始化的 Conv3d 层（中心=1 其余=0 的 3×3×3 核，bias=0）——
  追加后前向数学等价（残差在 _wave_evolve 循环外，必须保证逐层恒等）；
  后续训练会逐步学出非恒等权重，实现层数真实增长。
- grow_channels：诚实 noop——conv 通道 = 全局 state_dim（ArchitectureDims
  对齐的认知矩阵状态维度），无独立 channels 载体，不误报增长。
- get_param_version：结构参数版本号（grow 后自增）。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CognitiveMatrixGrowMixin:
    """认知矩阵核心波演化可增长机制（SIOF 统一接口）。"""

    # ── [P216/P217-R4] wave_evolver 区可增长机制 ──

    def _ensure_wave_evolver(self) -> None:
        """确保 _wave_evolver 存在（与 _wave_evolve 的 lazy init 等价兜底）。"""
        if hasattr(self, "_wave_evolver") and self._wave_evolver is not None:
            return
        state_dim = int(getattr(self, "state_dim", 256) or 256)
        self._wave_evolver = nn.Sequential(
            nn.Conv3d(in_channels=state_dim, out_channels=state_dim,
                      kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(in_channels=state_dim, out_channels=state_dim,
                      kernel_size=3, padding=1),
        )

    def _count_wave_conv_layers(self) -> int:
        """统计 _wave_evolver 中 Conv3d 层数（兼容 __init__ 与 lazy 两种结构）。"""
        evolver = getattr(self, "_wave_evolver", None)
        if evolver is None:
            return 0
        return sum(1 for m in evolver if isinstance(m, nn.Conv3d))

    def get_param_version(self) -> int:
        """获取结构参数版本号（grow 后自增）。"""
        return int(getattr(self, "_param_version", 0))

    def grow_num_layers(self, new_layers: int) -> dict:
        """SIOF 增长：扩展 _wave_evolver 的 Conv3d 层数。

        安全策略：只增不减；新层恒等初始化（3×3×3 中心=1 其余=0，bias=0），
        追加后前向数学等价；后续训练逐步学出非恒等权重。_param_version 自增。
        """
        self._ensure_wave_evolver()
        cur = self._count_wave_conv_layers()
        new_layers = int(new_layers)
        if new_layers <= cur:
            return {"status": "noop", "old": cur, "new": cur}
        evolver = self._wave_evolver
        ch = int(evolver[0].in_channels)
        for _ in range(new_layers - cur):
            conv = nn.Conv3d(ch, ch, kernel_size=3, padding=1)
            with torch.no_grad():
                conv.weight.zero_()
                conv.weight[:, :, 1, 1, 1] = torch.eye(ch, dtype=conv.weight.dtype)
                conv.bias.zero_()
            evolver.append(conv)
        self._param_version = int(getattr(self, "_param_version", 0)) + 1
        return {"status": "grown", "old": cur, "new": new_layers}

    # 方法解析别名（apply_growth 剥 num_ 前缀 → grow_conv_layers）
    grow_conv_layers = grow_num_layers

    def grow_channels(self, new_channels: int) -> dict:
        """SIOF 增长：channels 在本组件无独立载体。

        Conv3d 通道 = 全局 state_dim（ArchitectureDims 对齐的认知矩阵状态
        维度），不属于 wave_evolver 区独立参数。返回 noop 诚实标注，
        不误报增长（如需独立卷积通道架构，属架构变更，另行专项）。
        """
        return {"status": "noop", "old": -1, "new": int(new_channels)}
