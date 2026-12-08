# -*- coding: utf-8 -*-
"""
天道系统 — 文本预处理步骤
================================================
TextPreprocessorStep: 文本预处理步骤

P348 配置化训练流程引擎专项
创建时间：2026-09-20
"""
from __future__ import annotations

import logging

from ..base import TrainingStep, register_step
from ..context import TrainingContext

_logger = logging.getLogger("TrainingWorkflow")


@register_step("workflow.steps.text_preprocessor")
class TextPreprocessorStep(TrainingStep):
    """文本预处理步骤

    对输入文本进行预处理：token化、概念提取等
    """

    def _execute(self, context: TrainingContext) -> TrainingContext:
        """执行文本预处理"""
        _logger.debug("[TextPreprocessorStep] 预处理文本: %s", context.text[:50])

        orch = context.orchestrator
        if orch is None:
            context.metadata['text_preprocessed'] = False
            return context

        import torch

        text = context.text
        step_num = context.step_num
        _orch_cfg = context.metadata.get('orch_cfg', {})
        _perf_cfg_0 = getattr(orch, '_yaml_config', {}).get('performance', {})

        # [P4] 扩展模块独立频率控制
        _ext_intervals = _orch_cfg.get('extension_intervals', {})
        orch._ext_should = {
            name: step_num % max(1, int(interval)) == 0
            for name, interval in _ext_intervals.items()
        }

        # 辅助损失/扩展模块开关
        _fast_mode = _perf_cfg_0.get('fast_training_mode', False)
        _skip_aux = _perf_cfg_0.get('skip_auxiliary_losses', False)
        _aux_interval = max(1, int(_perf_cfg_0.get('auxiliary_loss_interval', 1)))
        _step_count = getattr(orch, '_train_step_counter', 0)
        orch._train_step_counter = _step_count + 1
        orch._should_compute_aux = (not _fast_mode) and (not _skip_aux) and (_step_count % _aux_interval == 0)
        context.should_compute_aux = orch._should_compute_aux

        # 概念提取
        text_input_tokens = None
        extracted_concepts = {}
        if text and len(text.strip()) > 0:
            try:
                known_concepts = [k for k in orch.H._basis.keys()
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
                _logger.warning("_execute 执行失败: %s", e)

        # 文本 token 化
        if hasattr(orch, 'tokenizer') and orch.tokenizer is not None and text:
            try:
                tokens = orch.tokenizer.encode(text)
                text_input_tokens = torch.tensor([tokens], dtype=torch.long)
            except Exception as e:
                _logger.warning("_execute 执行失败: %s", e)

        if text_input_tokens is not None:
            x = text_input_tokens
        else:
            # 生成随机输入
            vocab_size = getattr(orch, '_vocab_size', 512)
            seq_len = getattr(orch, '_seq_len', 32)
            x = torch.randint(0, vocab_size, (1, seq_len))

        context.x = x
        context.extracted_concepts = extracted_concepts
        context.metadata['text_input_tokens'] = text_input_tokens
        context.metadata['_fast_mode'] = _fast_mode
        context.metadata['_skip_aux'] = _skip_aux

        context.metadata['text_preprocessed'] = True
        return context
