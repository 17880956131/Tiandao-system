# -*- coding: utf-8 -*-
"""CognitiveMatrixCore 自适应波传播循环 Mixin（P492）

按 P168 Mixin 扩展模式创建（2026-10-04）：把语言区 P182 的自适应循环机制
（recurrent_wrapper._compute_adaptive_loops）扩散到认知矩阵波传播：

- _wave_evolve 的 steps 从"调用方传的固定值"改为"按状态复杂度动态计算"
  （对齐语言区 adaptive_loops：复杂度特征 mean+max+std 映射步数，训练时平滑）。
- 配置驱动（cognitive_adaptive_loop 配置段，走 config_router），不硬编码。
- adaptive_loops=False（默认）时 resolve_wave_steps 返回 base_steps，前向数学等价，
  不破坏现有行为；配置注册后才启用自适应。

背景：P492 语言区自适应机制未扩散到认知矩阵——认知矩阵 _wave_evolve 的
steps 是固定值（默认 1），无自适应循环，也无 loops 配置接口。本 Mixin 补齐
"循环"方向（维度扩展 grow_channels 保持 noop；收缩剪枝另专项）。
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


class CognitiveMatrixAdaptiveWaveMixin:
    """认知矩阵自适应波传播循环（P492，对齐语言区 P182 adaptive_loops）。

    通过多继承挂载到 CognitiveMatrixCore：
        class CognitiveMatrixCore(..., CognitiveMatrixAdaptiveWaveMixin, ...)
    """

    # 自适应波传播配置（懒加载）
    _adaptive_wave_cfg = None
    _adaptive_last_steps = None

    # ── 配置加载（配置驱动，走 config_router，P327）──

    def _init_adaptive_wave(self) -> None:
        """初始化自适应波传播配置。

        从 cognitive_adaptive_loop 配置段读（走 load_yaml_config，P327 路由）。
        配置未注册/加载失败 → 回退默认 adaptive_loops=False（安全，不改现有行为）。
        """
        if getattr(self, "_adaptive_wave_cfg", None) is not None:
            return
        cfg = {
            "adaptive_loops": False,
            "max_steps": 4,
            "min_steps": 1,
            "smoothing": 0.6,
        }
        try:
            from common.L3_0_base.config.config_router import load_yaml_config

            raw = load_yaml_config("cognitive_adaptive_loop")
            section = (raw or {}).get("adaptive_loop", {})
            if section:
                for k in list(cfg):
                    if k in section:
                        cfg[k] = section[k]
        except Exception as e:  # noqa: BLE001 — L8 降级，配置未注册不阻塞
            logger.debug("[P492] adaptive_loop 配置走路由失败，回退默认(adaptive_loops=False): %s",
                         str(e)[:80])
        self._adaptive_wave_cfg = cfg
        self._adaptive_last_steps = None

    # ── 开关 ──

    @property
    def adaptive_loops_enabled(self) -> bool:
        """自适应循环是否启用（配置驱动）。"""
        return bool((self._adaptive_wave_cfg or {}).get("adaptive_loops", False))

    # ── 自适应步数计算（对齐 recurrent_wrapper._compute_adaptive_loops，P182）──

    def _compute_adaptive_steps(self, state_tensor: torch.Tensor) -> int:
        """按状态复杂度动态计算波传播步数。

        复杂度特征 = mean + max + std（状态张量，对齐语言区 pooling 特征），
        映射到 [min_steps, max_steps]。训练时用 smoothing 抑制步数抖动。
        """
        cfg = self._adaptive_wave_cfg or {}
        max_steps = int(cfg.get("max_steps", 4))
        min_steps = int(cfg.get("min_steps", 1))
        smoothing = float(cfg.get("smoothing", 0.6))
        try:
            x = state_tensor.float()
            complexity = x.mean() + x.max() + x.std()
            raw = int(torch.ceil(complexity.abs()).item())
            raw = max(min_steps, min(max_steps, raw))
            # 训练时平滑（抑制步数逐 tick 抖动）
            if self.training and getattr(self, "_adaptive_last_steps", None) is not None:
                raw = int(smoothing * self._adaptive_last_steps + (1 - smoothing) * raw)
                raw = max(min_steps, min(max_steps, raw))
            self._adaptive_last_steps = raw
            return raw
        except Exception as e:  # noqa: BLE001 — 计算失败回退 base（不阻塞前向）
            logger.debug("[P492] 自适应步数计算失败，回退默认: %s", str(e)[:80])
            return max_steps if self.training else 1

    def resolve_wave_steps(self, state_tensor: torch.Tensor, base_steps: int) -> int:
        """解析波传播步数。

        adaptive_loops 开启 → 按复杂度动态；否则 → base_steps（数学等价，不破坏现有）。
        """
        if not self.adaptive_loops_enabled:
            return int(base_steps)
        return self._compute_adaptive_steps(state_tensor)
