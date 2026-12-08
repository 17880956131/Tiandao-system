# -*- coding: utf-8 -*-
"""
天道自演化 — 文本处理 Mixin
================================================
SelfEvolvingOrchestratorTextMixin: 文本预处理 + 概念提取 + 频率控制

提取自 trainer_step.py（P168 长文件拆分，2026-09-20）
"""
import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

_logger = logging.getLogger("SelfEvolving")


class SelfEvolvingOrchestratorTextMixin:
    """文本处理 Mixin

    负责：
    - 扩展模块频率控制
    - 辅助损失开关控制
    - 文本概念提取
    - 文本 token 化
    """

    def _prepare_text_and_concepts(
        self,
        text: str,
        _cur_step: int,
        _orch_cfg: Dict[str, Any],
        _perf_cfg_0: Dict[str, Any],
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """准备文本和概念

        Args:
            text: 输入文本
            _cur_step: 当前步数
            _orch_cfg: 编排配置
            _perf_cfg_0: 性能配置

        Returns:
            (x, context) 输入张量和上下文字典
        """
        context = {}

        # [P4] 扩展模块独立频率控制
        _ext_intervals = _orch_cfg.get('extension_intervals', {})
        self._ext_should = {
            name: _cur_step % max(1, int(interval)) == 0
            for name, interval in _ext_intervals.items()
        }

        # 辅助损失/扩展模块开关
        _fast_mode = _perf_cfg_0.get('fast_training_mode', False)
        _skip_aux = _perf_cfg_0.get('skip_auxiliary_losses', False)
        _aux_interval = max(1, int(_perf_cfg_0.get('auxiliary_loss_interval', 1)))
        _step_count = getattr(self, '_train_step_counter', 0)
        self._train_step_counter = _step_count + 1
        self._should_compute_aux = (not _fast_mode) and (not _skip_aux) and (_step_count % _aux_interval == 0)

        # 概念提取
        text_input_tokens = None
        extracted_concepts = {}
        if text and len(text.strip()) > 0:
            try:
                known_concepts = [k for k in self.H._basis.keys()
                                  if not k.startswith('dim_') and not k.startswith('vis_')
                                  and len(k) >= 1]

                text_stripped = text.strip()
                matched_positions = []
                for concept in known_concepts:
                    pos = text_stripped.find(concept)
                    if pos >= 0:
                        matched_positions.append((pos, concept))

                matched_positions.sort()
                extracted_concepts = {c: 1.0 for _, c in matched_positions[:10]}
            except Exception as e:
                _logger.warning("_prepare_text_and_concepts 操作失败: %s", e)

        # 文本 token 化
        if hasattr(self, 'tokenizer') and self.tokenizer is not None and text:
            try:
                tokens = self.tokenizer.encode(text)
                text_input_tokens = torch.tensor([tokens], dtype=torch.long)
            except Exception as e:
                _logger.warning("_prepare_text_and_concepts 操作失败: %s", e)

        if text_input_tokens is not None:
            x = text_input_tokens
        else:
            # 生成随机输入
            vocab_size = getattr(self, '_vocab_size', 512)
            seq_len = getattr(self, '_seq_len', 32)
            x = torch.randint(0, vocab_size, (1, seq_len))

        context['text_input_tokens'] = text_input_tokens
        context['extracted_concepts'] = extracted_concepts
        context['_fast_mode'] = _fast_mode
        context['_skip_aux'] = _skip_aux

        return x, context
