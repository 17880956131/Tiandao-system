# -*- coding: utf-8 -*-
"""
时间队列状态 Mixin（[P301] 2026-09-15）

功能：参考Ouro架构的c_state_queue时间队列，为认知矩阵增加中期记忆。
保留最近N步的状态轨迹，支持时间注意力读取。

Ouro三类状态：
1. 向量状态c_state（短期记忆）→ 现有_state_param
2. 时间队列c_state_queue（中期记忆）→ 本Mixin
3. 矩阵状态mem（长期记忆）→ DeltaRuleStateMixin

设计要点：
- 固定长度队列（默认65步），新状态入队，旧状态出队
- 时间注意力：用当前状态作为Query，从队列中读取历史信息
- 可选启用，默认关闭，不影响现有逻辑
- L8：任何异常 → 回退，不crash

接入：CognitiveMatrixCore 多继承（core.py）——遵循 P168 Mixin 模式。
"""
import logging
from collections import deque
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger("CognitiveMatrixCore")


class TemporalQueueMixin:
    """时间队列状态（中期记忆）"""

    _TEMPORAL_DEFAULTS: Dict[str, Any] = {
        "enabled": False,           # 默认关闭
        "queue_length": 65,         # 队列长度（Ouro默认65）
        "attention_dim": 128,       # 时间注意力维度
    }

    def _init_temporal_queue(self, state_dim: int = 256):
        """初始化时间队列（延迟初始化）"""
        if hasattr(self, "_temporal_initialized") and self._temporal_initialized:
            return
        self._state_queue = deque(maxlen=self._TEMPORAL_DEFAULTS["queue_length"])
        attn_dim = self._TEMPORAL_DEFAULTS["attention_dim"]
        # 状态压缩投影：D → state_dim（避免524288维大矩阵）
        self._temporal_state_compress = nn.Linear(state_dim, attn_dim, bias=False)
        self._temporal_query_proj = nn.Linear(attn_dim, attn_dim, bias=False)
        self._temporal_key_proj = nn.Linear(attn_dim, attn_dim, bias=False)
        self._temporal_initialized = True
        logger.info(f"[P301] 时间队列初始化: length={self._TEMPORAL_DEFAULTS['queue_length']}, attn_dim={attn_dim}")

    def push_state(self, state: torch.Tensor):
        """将当前状态推入队列（压缩到低维后detach保存）"""
        try:
            if not hasattr(self, "_temporal_initialized") or not self._temporal_initialized:
                # 从状态形状推断维度，限制为1024避免过大
                if state.dim() == 4:
                    state_dim = min(state.shape[1] * state.shape[2] * state.shape[3], 1024)
                else:
                    state_dim = min(state.shape[-1], 1024)
                self._init_temporal_queue(state_dim=state_dim)

            # 展平并压缩到低维
            if state.dim() == 4:
                state_flat = state.reshape(state.shape[0], -1).mean(dim=0)  # (D,)
            else:
                state_flat = state.reshape(-1)
            # 截断或填充到压缩维度
            compress_dim = self._temporal_state_compress.in_features
            if state_flat.shape[0] > compress_dim:
                state_flat = state_flat[:compress_dim]
            elif state_flat.shape[0] < compress_dim:
                state_flat = torch.nn.functional.pad(state_flat, (0, compress_dim - state_flat.shape[0]))
            state_compressed = self._temporal_state_compress(state_flat.unsqueeze(0)).squeeze(0)  # (attn_dim,)
            self._state_queue.append(state_compressed.detach().cpu())
        except Exception as e:
            logger.warning(f"[P301] push_state失败: {e}")

    def temporal_attention(self, current_state: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """时间注意力：用当前状态作为Query，从队列中读取历史信息

        Returns:
            context: 历史上下文向量 (D,)
            metrics: 注意力指标
        """
        metrics = {"queue_size": 0, "attention_entropy": 0.0}
        try:
            if not hasattr(self, "_state_queue") or len(self._state_queue) == 0:
                attn_dim = self._TEMPORAL_DEFAULTS["attention_dim"]
                return torch.zeros(attn_dim, device=current_state.device), metrics

            queue_tensor = torch.stack(list(self._state_queue)).to(current_state.device)  # (N, attn_dim)
            metrics["queue_size"] = len(self._state_queue)

            # 当前状态展平并压缩
            if current_state.dim() == 4:
                current_flat = current_state.reshape(current_state.shape[0], -1).mean(dim=0)  # (D,)
            else:
                current_flat = current_state.reshape(-1)
            # 截断或填充到压缩维度
            compress_dim = self._temporal_state_compress.in_features
            if current_flat.shape[0] > compress_dim:
                current_flat = current_flat[:compress_dim]
            elif current_flat.shape[0] < compress_dim:
                current_flat = torch.nn.functional.pad(current_flat, (0, compress_dim - current_flat.shape[0]))
            current_compressed = self._temporal_state_compress(current_flat.unsqueeze(0))  # (1, attn_dim)

            # 投影到注意力维度
            q = self._temporal_query_proj(current_compressed)  # (1, attn_dim)
            k = self._temporal_key_proj(queue_tensor)  # (N, attn_dim)

            # 注意力分数
            scores = torch.matmul(q, k.T) / (k.shape[-1] ** 0.5)  # (1, N)
            attn = torch.softmax(scores, dim=-1)  # (1, N)

            # 加权求和
            context = torch.matmul(attn, queue_tensor)  # (1, attn_dim)
            context = context.squeeze(0)  # (attn_dim,)

            # 注意力熵（衡量分布均匀性）
            attn_probs = attn.squeeze(0)
            entropy = -(attn_probs * (attn_probs + 1e-10).log()).sum().item()
            metrics["attention_entropy"] = entropy

            return context, metrics

        except Exception as e:
            logger.warning(f"[P301] temporal_attention失败: {e}")
            return torch.zeros(current_state.shape[-1], device=current_state.device), metrics

    def get_queue_state(self) -> Dict[str, Any]:
        """获取队列状态（用于保存/加载）"""
        if not hasattr(self, "_state_queue"):
            return {"queue": [], "length": 0}
        return {
            "queue": [s.tolist() for s in self._state_queue],
            "length": len(self._state_queue),
        }

    def load_queue_state(self, state_dict: Dict[str, Any]):
        """加载队列状态"""
        try:
            if "queue" in state_dict:
                self._state_queue = deque(
                    [torch.tensor(s) for s in state_dict["queue"]],
                    maxlen=self._TEMPORAL_DEFAULTS["queue_length"]
                )
                logger.info(f"[P301] 队列状态已加载: {len(self._state_queue)}步")
        except Exception as e:
            logger.warning(f"[P301] load_queue_state失败: {e}")
