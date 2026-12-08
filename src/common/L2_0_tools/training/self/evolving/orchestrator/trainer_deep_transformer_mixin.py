# -*- coding: utf-8 -*-
"""
天道自演化 — Deep Transformer 块 Mixin
================================================
SelfEvolvingOrchestratorDeepTransformerMixin: Deep Transformer 计算块

提取自 trainer_step.py（P168 长文件拆分，2026-09-20）
"""
import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

_logger = logging.getLogger("SelfEvolving")


class SelfEvolvingOrchestratorDeepTransformerMixin:
    """Deep Transformer 块 Mixin

    负责 deep_transformer 前向计算和相关辅助逻辑
    """

    def _run_deep_transformer_block(
        self,
        hidden: torch.Tensor,
        target: torch.Tensor,
        phase_weights: Dict[str, float],
        _call_state: Dict[str, Any],
        _wb_state: Optional[Any],
        should_compute_aux: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any], Dict[str, Any]]:
        """运行 Deep Transformer 块

        Args:
            hidden: 隐藏状态
            target: 目标张量
            phase_weights: 阶段权重
            _call_state: 调用状态字典
            _wb_state: 全脑状态
            should_compute_aux: 是否计算辅助损失

        Returns:
            (hidden, loss, combined_concepts, _call_state)
        """
        # [P0-3 修复] combined_concepts 必须在 deep_transformer 块之前初始化
        combined_concepts = {}

        if self._extension_modules.get('deep_transformer') is not None:
            # [去重保护] 若 orchestrator 已在 forward_core 阶段执行 deep_transformer，则跳过
            _orch_dt = getattr(self, '_call_orchestrator', None)
            if _orch_dt is not None and _orch_dt.was_executed('deep_transformer'):
                deep_hidden = getattr(self, '_last_deep_hidden', None)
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
                            _logger.warning("_run_deep_transformer_block 操作失败: %s", e)
                    _dd_cfg = getattr(dt, '_dynamic_depth_cfg', {})
                    _cur_step = getattr(self.replay, 'current_step', 0)
                    dt_result = dt(
                        hidden, consciousness_state=cs, step=_cur_step,
                    )
                    if isinstance(dt_result, tuple):
                        deep_hidden = dt_result[0]
                    else:
                        deep_hidden = dt_result
                    if deep_hidden is not None:
                        hidden = deep_hidden
                        self._last_deep_hidden = deep_hidden.detach()
                except Exception as _e:
                    _logger.debug("[Deep Transformer] 前向计算失败: %s", _e)

        logits = self.model.lm_head(hidden)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))

        return hidden, loss, combined_concepts, _call_state
