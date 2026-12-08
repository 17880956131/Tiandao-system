# -*- coding: utf-8 -*-
"""
天道自演化 — Deep Transformer 块 Mixin
================================================
SelfEvolvingOrchestratorDeepTransformerMixin: Deep Transformer 计算

提取自 trainer_step.py（P168 长文件拆分，2026-09-19）
原位置：src/common/L2_0_tools/training/self/evolving/orchestrator/trainer_step.py 行 479-1182
"""
import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_logger = logging.getLogger("SelfEvolving")


class SelfEvolvingOrchestratorDeepTransformerMixin:
    """Deep Transformer 块 Mixin

    负责 deep_transformer 前向计算和相关辅助逻辑
    """

    def _compute_deep_transformer(
        self,
        hidden: torch.Tensor,
        text: str,
        phase_weights: Dict[str, float],
        _call_state: Dict[str, Any],
    ) -> Tuple[torch.Tensor, Dict[str, Any], Dict[str, Any]]:
        """执行 Deep Transformer 计算

        Args:
            hidden: 隐藏状态
            text: 输入文本
            phase_weights: 阶段权重
            _call_state: 调用状态字典

        Returns:
            (hidden, combined_concepts, dt_extra) 更新后的隐藏状态和额外信息
        """
        combined_concepts = {}
        dt_extra = {}

        if self._extension_modules.get('deep_transformer') is not None:
            # [去重保护] 若 orchestrator 已在 forward_core 阶段执行 deep_transformer，则跳过
            _orch_dt = getattr(self, '_call_orchestrator', None)
            if _orch_dt is not None and _orch_dt.was_executed('deep_transformer'):
                deep_hidden = getattr(self, '_last_deep_hidden', None)
                if deep_hidden is not None:
                    hidden = deep_hidden
            else:
                try:
                    dt = self._extension_modules['deep_transformer']
                    if hidden.dim() == 2:
                        hidden = hidden.unsqueeze(1)
                    cs = None
                    if self.H is not None:
                        try:
                            born = self.H.born_probabilities()
                            topb = sorted(born.items(), key=lambda kv: -kv[1])[:8]
                            cs = torch.zeros(128, dtype=torch.float32)
                            for idx, (_, v) in enumerate(topb):
                                if idx < len(cs):
                                    cs[idx] = float(v)
                        except Exception as e:
                            _logger.warning("_compute_deep_transformer 操作失败: %s", e)
                    # [P4] 动态深度：根据配置自适应决定活跃层数
                    _dd_cfg = getattr(dt, '_dynamic_depth_cfg', {})
                    _cur_step = getattr(self.replay, 'current_step', 0)
                    dt_result = dt(
                        hidden,
                        context_state=cs,
                        step=_cur_step,
                        return_intermediate=True,
                    )

                    # 处理 deep_transformer 返回值
                    if isinstance(dt_result, dict):
                        deep_hidden = dt_result.get('hidden', dt_result.get('output', hidden))
                        combined_concepts = dt_result.get('concepts', {})
                        dt_extra = dt_result.get('extra', {})
                    else:
                        deep_hidden = dt_result

                    if deep_hidden is not None:
                        hidden = deep_hidden
                        self._last_deep_hidden = deep_hidden.detach()

                    # [P4] 动态深度：记录活跃层数
                    if hasattr(dt, '_last_active_layers'):
                        dt_extra['active_layers'] = dt._last_active_layers

                except Exception as _e:
                    _logger.debug("[Deep Transformer] 前向计算失败: %s", _e)

        return hidden, combined_concepts, dt_extra
