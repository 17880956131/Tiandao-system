"""
[P344] MTP多令牌损失策略Mixin

把training_engine.py里的多令牌预测损失与统计拆出来，
变成独立的可插拔策略。
"""

import logging
from typing import Any, Dict, Optional

import torch

_logger = logging.getLogger(__name__)


class MTPLossStrategyMixin:
    """[P344] MTP多令牌损失策略Mixin

    提供功能：
    - _compute_mtp_loss()
    - get_mtp_stats()
    """

    def _compute_mtp_loss(self, text: Optional[str] = None) -> Optional[torch.Tensor]:
        """[P348-P0B] 计算 MTP 多 Token 预测损失

        当 mtp_loss_weight > 0 时，读取 E2ELanguageBridge 最近一次成功 e2e 前向
        导出的隐藏态（sem_vec，保留计算图）与目标 token 序列：MTP 头基于隐藏态预测
        未来 k 个 token 的 logits，与右移目标算交叉熵 → MTP 头梯度回传四头/认知矩阵。
        否则返回 None（退化为标准训练）。

        MTP 损失 = Σ_{i=1}^{k} -log P(Token_{t+i} | Token_{≤t})

        Args:
            text: 训练文本（可选，本实现不依赖；目标 token 取自 bridge 导出）

        Returns:
            MTP 损失张量，或 None（未启用/数据缺失/异常时，L8 退化为标准训练）
        """
        if self._mtp_loss_weight <= 0.0:
            return None

        try:
            # 生产者侧导出（loss_mixin.compute_e2e_loss 成功路径写入）
            from common.L4_0_engines.cognitive.e2e_language_bridge import (
                E2ELanguageBridge,
            )
            bridge = E2ELanguageBridge.get_instance()
            hidden = getattr(bridge, "_last_mtp_hidden", None)
            target_ids = getattr(bridge, "_last_mtp_target_ids", None)
            if hidden is None or target_ids is None:
                return None
            if not isinstance(hidden, torch.Tensor):
                return None
            if not isinstance(target_ids, torch.Tensor):
                return None
            if hidden.dim() != 2 or target_ids.dim() != 2:
                return None
            if target_ids.size(1) < 2:
                return None

            head = self._ensure_mtp_head(hidden)
            if head is None:
                return None

            k = max(1, int(getattr(head, "num_draft_tokens",
                                    self._mtp_num_draft_tokens)))
            last_token = target_ids[:, 0].long()
            logits = head(hidden, last_token)  # (B, k, vocab)
            if logits.dim() != 3:
                return None

            future = target_ids[:, 1:1 + k].long()  # (B, k') 右移目标
            if future.size(1) < k:  # 序列过短 → 补 0（ignore_index，不计损失）
                pad = torch.zeros(future.size(0), k - future.size(1),
                                  dtype=future.dtype, device=future.device)
                future = torch.cat([future, pad], dim=1)
            if not bool((future.reshape(-1) != 0).any()):
                return None  # 全 pad → 交叉熵无有效位（避免 NaN）

            vocab = logits.size(-1)
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, vocab), future.reshape(-1), ignore_index=0)

            _val = float(loss.detach().item())
            self._mtp_loss_stats["steps"] = int(
                self._mtp_loss_stats.get("steps", 0)) + 1
            self._mtp_loss_stats["mtp_loss_sum"] = float(
                self._mtp_loss_stats.get("mtp_loss_sum", 0.0)) + _val
            self._mtp_loss_stats["last"] = _val
            self._mtp_loss_stats["enabled"] = True
            return loss

        except Exception as e:
            _logger.warning("MTP 损失计算失败（退化为标准训练）: %s", e)
            return None

    def _ensure_mtp_head(self, hidden: torch.Tensor) -> Optional[Any]:
        """[P348-P0B] MTP 头懒创建（按隐藏态维度/词表容量构造，训练态）。

        配置 unified_engine.mtp 声明 num_draft_tokens/num_heads；d_model 取自 e2e
        隐藏态维度，vocab_size 与 e2e 损失同源（core.concept_decoder.vocab_size）。
        首次前向构造后缓存于 self._mtp_head；其参数由 _discover_e2e_param_sources /
        _sync_lazy_optimizer_params 纳入统一优化器（防梯度白算）。
        L8：任一环节不可用返回 None（MTP 损失降级为不启用，不阻塞主训练）。
        """
        head = getattr(self, "_mtp_head", None)
        if head is not None:
            return head
        try:
            from whole_brain.inference.variants.mtp_heads import StandardMTPHead
            d_model = int(hidden.size(-1))
            vocab_size = self._resolve_mtp_vocab()
            if d_model <= 0 or vocab_size <= 0:
                return None
            head = StandardMTPHead(
                d_model=d_model,
                num_heads=max(1, int(getattr(self, "_mtp_num_heads", 8) or 8)),
                num_draft_tokens=max(1, int(self._mtp_num_draft_tokens)),
                vocab_size=vocab_size,
            )
            head = head.to(hidden.device)
            head.train()
            self._mtp_head = head
            self._mtp_loss_stats["enabled"] = True
            _logger.info(
                "MTP 头懒创建: d_model=%d, vocab=%d, k=%d, heads=%d",
                d_model, vocab_size, head.num_draft_tokens, head.num_heads)
            return head
        except Exception as e:
            _logger.warning("MTP 头创建失败（降级不启用 MTP 损失）: %s", e)
            return None

    def _resolve_mtp_vocab(self) -> int:
        """[P348-P0B] MTP 词表容量：与 e2e 损失同源（concept_decoder.vocab_size）。"""
        try:
            core = self._resolve_core()
            if core is not None:
                _v = int(getattr(getattr(core, "concept_decoder", None),
                                  "vocab_size", 0) or 0)
                if _v > 0:
                    return _v
        except Exception as e:
            _logger.debug("_resolve_mtp_vocab 操作失败: %s", e)
        try:
            from common.L1_0_definitions.config.vocab_config import (
                get_vocab_capacity,
            )
            return int(get_vocab_capacity())
        except Exception:  # noqa: BLE001 — L8
            return 0

    def get_mtp_stats(self) -> Dict[str, Any]:
        """获取 MTP 训练损失统计"""
        stats = dict(self._mtp_loss_stats)
        stats["loss_weight"] = self._mtp_loss_weight
        stats["num_draft_tokens"] = self._mtp_num_draft_tokens
        stats["head_registered"] = self._mtp_head is not None
        return stats
