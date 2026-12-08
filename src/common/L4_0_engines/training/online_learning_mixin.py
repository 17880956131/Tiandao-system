# -*- coding: utf-8 -*-
"""
DynamicBrainAssembler - 在线学习Mixin

从 dynamic.py 中分离，遵循单文件不超过1000行的规则。

包含在线学习相关的方法：
- _online_learning_step: 在线学习单步
- get_online_learning_status: 获取在线学习状态

[2026-09-03 创建] 代码长度治理专项
"""
from __future__ import annotations

import logging
from typing import Any, Dict

_logger = logging.getLogger(__name__)


class OnlineLearningMixin:
    """在线学习Mixin

    提供在线学习相关的方法。
    依赖主类的以下实例变量和方法：
    - self._online_learning_config: 在线学习配置
    - self._replay_buffer: 回放缓冲区
    - self._online_learning_stats: 在线学习统计
    - 以及其他全脑模型相关的方法和属性
    """

    def _online_learning_step(self, input_data: Dict[str, Any], state: Dict[str, Any]) -> None:
        """[P128] 在线学习步骤：推理即训练

        用当前推理的输入（视觉/音频特征）和输出（生成的token）作为训练样本，
        执行一步梯度下降，实现权重的持续更新。

        设计原则：
        - 低学习率（0.0005），避免灾难性遗忘
        - 间隔执行（每3次推理一次），避免性能开销过大
        - 梯度裁剪，防止梯度爆炸
        - L8降级：任何失败都静默，不影响推理
        """
        if not self._online_learning_enabled:
            return
        
        # [P164] 训练模式下禁用在线学习，避免独立优化器更新权重导致梯度计算图断开
        if hasattr(self, '_pipeline') and self._pipeline is not None:
            if getattr(self._pipeline, '_training_mode', False):
                return
        
        self._online_learning_call_count += 1

        # 间隔控制
        if self._online_learning_call_count % self._online_learning_interval != 0:
            return

        try:
            import numpy as _np
            import torch as _torch

            core = self.get_core()
            if core is None:
                return

            # 提取训练信号
            vision_feat = None
            audio_feat = None
            target_token_ids = None

            # 视觉特征（来自run_information_flow前处理）
            if isinstance(input_data, dict):
                vf = input_data.get("vision_features")
                if vf is not None:
                    vision_feat = _np.asarray(vf, dtype=_np.float32).flatten()
                af = input_data.get("audio_features")
                if af is not None:
                    audio_feat = _np.asarray(af, dtype=_np.float32).flatten()

            # 目标token：用生成的concept_stream token_ids
            concept_stream = state.get("concept_stream", {})
            if isinstance(concept_stream, dict):
                token_ids = concept_stream.get("token_ids")
                if token_ids is not None and len(token_ids) > 2:
                    target_token_ids = _torch.tensor([token_ids], dtype=_torch.long)

            # 至少需要视觉特征或目标token
            if vision_feat is None and target_token_ids is None:
                return

            # 延迟初始化优化器
            if self._online_learning_optimizer is None:
                self._online_learning_optimizer = _torch.optim.Adam(
                    core.parameters(), lr=self._online_learning_lr
                )

            # 执行一步训练
            self._online_learning_optimizer.zero_grad()

            loss, loss_dict = core.compute_multimodal_e2e_loss(
                vision_feat=vision_feat,
                audio_feat=audio_feat,
                target_token_ids=target_token_ids,
            )

            if loss is None or not _torch.isfinite(loss):
                return

            loss.backward()

            # 梯度裁剪
            _torch.nn.utils.clip_grad_norm_(
                core.parameters(), max_norm=self._online_learning_max_grad_norm
            )

            self._online_learning_optimizer.step()

            # 记录
            self._online_learning_step_count += 1
            self._online_learning_loss_history.append(loss_dict.get("total", 0.0))
            if len(self._online_learning_loss_history) > 100:
                self._online_learning_loss_history = self._online_learning_loss_history[-100:]

        except Exception as _ol_e:  # noqa: BLE001 — L8降级
            _logger.debug("在线学习步骤失败（不影响推理）: %s", _ol_e)

    def get_online_learning_status(self) -> Dict[str, Any]:
        """获取在线学习状态"""
        avg_loss = 0.0
        if self._online_learning_loss_history:
            avg_loss = sum(self._online_learning_loss_history[-10:]) / min(10, len(self._online_learning_loss_history))
        return {
            "enabled": self._online_learning_enabled,
            "call_count": self._online_learning_call_count,
            "train_step_count": self._online_learning_step_count,
            "interval": self._online_learning_interval,
            "lr": self._online_learning_lr,
            "avg_loss_last10": avg_loss,
            "loss_history": self._online_learning_loss_history[-20:],
        }

