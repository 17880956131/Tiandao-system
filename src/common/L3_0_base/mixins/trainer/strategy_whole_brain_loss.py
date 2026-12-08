"""
[P344] 全脑损失策略Mixin

把training_engine.py里的全脑梯度合并损失计算拆出来，
变成独立的可插拔策略。
"""

import logging
import os
from typing import Optional

import torch

_logger = logging.getLogger(__name__)


_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 5)))


def _diag_merge_log(tag: str, msg: str) -> None:
    """全脑梯度合并诊断日志（写盘 data/training_cache/gradient_merge_diag.log）。

    用于在完整装配下定位 `_compute_whole_brain_loss` 的降级路径
    （extra_feats 收集 / 全脑前向 / wb_loss 可用性）。
    L8：诊断失败仅静默跳过，绝不影响训练主流程。
    """
    try:
        import datetime
        _dir = os.path.join(_ROOT, "data", "cache")
        os.makedirs(_dir, exist_ok=True)
        _path = os.path.join(_dir, "gradient_merge_diag.log")
        _ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        with open(_path, "a", encoding="utf-8") as _f:
            _f.write(f"[{_ts}] {tag}: {msg}\n")
    except Exception as e:
        _logger.debug("_diag_merge_log 操作失败: %s", e)


class WholeBrainLossStrategyMixin:
    """[P344] 全脑损失策略Mixin

    提供功能：
    - _compute_whole_brain_loss()
    """

    def _compute_whole_brain_loss(self) -> Optional[torch.Tensor]:
        """[补丁35] 全脑前向 loss（复用 orchestrator._whole_brain_forward：
        BrainSoul.think 全脑信息流 + 深度特征融合 + 语义扩散投影层；
        backward 时梯度从 loss → logits → hidden_fused → 全脑 119 组件）。

        [2026-08-19 全脑梯度统一计算图] merge_into_language_graph=true 时，
        额外把 BrainTrainChain 可训练组件输出（collect_merge_features）注入
        融合通道——语言梯度贯穿全脑 39 组件（"语言梯度所有方向都可以使用"）。
        L8：无 orchestrator/全脑前向不可用/异常 → None（不阻塞核心训练）。
        """
        bt = self._orchestrator
        if bt is None or not hasattr(bt, "_whole_brain_forward"):
            return None
        try:
            from common.L4_0_engines.cognitive.realtime_training_data import (
                RealtimeTrainingData,
            )
            from common.L4_0_engines.training.whole_brain.vocab_growth_hook import (
                VocabGrowthHook,
            )
            # [2026-08-25 统一训练引擎·scope] 按 scope 选批：full→auto 全模态、
            # video→视频解复用批、image→视觉帧批、language→语料文本（该 scope 下
            # 本方法通常被 _use_whole_brain_step 关停，此处仍安全回退）。
            batch = RealtimeTrainingData.get_instance().next_batch_for_scope(self._scope())
            if not batch or not batch.get("text"):
                _diag_merge_log("wb_loss_skip", f"无批次/无 text scope={self._scope()}")
                return None
            text = batch["text"]
            vg = VocabGrowthHook.get_instance()
            # [2026-08-20 运行效率 XPU] 设备对齐：tokens 必须跟随全脑目标设备
            # （主链 e2e 已显式 device=dev 对齐；此处原 torch.tensor 默认 CPU，
            # CPU 下不暴露、XPU 下 lm_forward(tokens) 设备不匹配 → 全脑前向
            # 异常被吞 → wb_loss=None → 全脑协同在 XPU 退化（diag 实测）。
            tokens = torch.tensor([vg.tokenize(text)]).to(self._device)
            target = tokens.clone()
            _ctx_dev = self._device
            # [全脑梯度统一计算图] 配置驱动：merge_into_language_graph 开启时，
            # 由 orchestrator 在 soul.think **之后**内部收集 BrainTrainChain
            # 组件输出作为额外融合特征（collect_after_think，2026-08-20）——
            # 根治共享实例 inplace 图改写崩溃（think 前收集的图在 backward 前
            # 被 think 重跑改写 → "inplace modified" → 全脑步 None 死循环）。
            _collect_extra = False
            try:
                _wbc = self._wbc_config()
                _collect_extra = bool(_wbc.get("merge_into_language_graph", False))
            except Exception:  # noqa: BLE001 — L8
                _collect_extra = False
            try:
                _, _, wb_loss, _wb_state = bt._whole_brain_forward(
                    tokens, target,
                    sensory_ctx=self._batch_tensor(batch.get("vision")),
                    audio_ctx=self._batch_tensor(batch.get("audio")),
                    touch_ctx=self._batch_tensor(batch.get("touch")),
                    extra_feats=None,
                    collect_extra_feats=_collect_extra,
                )
                _diag_merge_log("wb_forward", f"wb_loss={wb_loss}")
            except Exception as e:  # noqa: BLE001 — L8
                _diag_merge_log("wb_forward_error", f"{type(e).__name__}: {e}")
                return None
            if isinstance(wb_loss, torch.Tensor) and wb_loss.requires_grad:
                return wb_loss
            _diag_merge_log("wb_loss_no_grad", "wb_loss 无 requires_grad 或非张量")
            return None
        except Exception as e:  # noqa: BLE001 — L8
            _logger.debug("全脑前向 loss 降级: %s", e)
            _diag_merge_log("wb_loss_outer_error", f"{type(e).__name__}: {e}")
            return None
