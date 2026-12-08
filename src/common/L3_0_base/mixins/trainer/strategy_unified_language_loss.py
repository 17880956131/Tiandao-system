"""
[P344] 统一语言损失策略Mixin

把training_engine.py里的统一语言损失计算拆出来，
变成独立的可插拔策略。
"""

import logging
from typing import Optional

import torch

_logger = logging.getLogger(__name__)


class UnifiedLanguageLossStrategyMixin:
    """[P344] 统一语言损失策略Mixin

    提供功能：
    - _compute_unified_language_loss()
    """

    def _compute_unified_language_loss(self) -> Optional[torch.Tensor]:
        """core_language 相位统一 e2e 训练：RealtimeTrainingData 真实批次（语料+感知帧+反思）
        + 感知反向传播 + checkpoint/世代落盘。

        训练整体统一：系统训练引擎消费补丁3-7 构建的闭环（同一认知意识矩阵实例）。
        L8：任一环节不可用 → 返回 None（引擎回退原逻辑，不 crash）。
        """
        if self._current_phase != "core_language":
            print("[P140-DBG] _compute返回None: phase=%s" % self._current_phase)
            return None
        try:
            from common.L4_0_engines.cognitive.e2e_language_bridge import E2ELanguageBridge
            from common.L4_0_engines.cognitive.realtime_training_data import RealtimeTrainingData
            bridge = E2ELanguageBridge.get_instance()
            if not getattr(bridge, "_enabled", False):
                print("[P140-DBG] _compute返回None: bridge disabled")
                return None
            # [XPU] 训练主图设备对齐：bridge 核心组件迁移到训练设备（L8 逐组件包裹）
            self._place_bridge(bridge)
            rtd = RealtimeTrainingData.get_instance()
            # [P48-R15] 多语句批次训练：batch_size>1 → 一次取多条打包（标准 LM 批处理）。
            # batch=1 保持原单条路径（零回归）。L8：多批失败 → 回退单条。
            batch_size = int(getattr(rtd, "batch_size", 1) or 1)
            # [P48-R17] 长句优先：batch 内 min_len 过滤（脚本/实验可设 rtd.multi_min_len）
            multi = rtd.corpus_batch_multi(
                batch_size, int(getattr(rtd, "multi_min_len", 0))) if batch_size > 1 else None
            if multi:
                texts = multi.get("texts") or []
                if not texts:
                    return None
                # 系统装配的认知意识矩阵（同一实例；薄入口按 core 段配置驱动，补丁34-速度）
                core = self._resolve_core()
                # [XPU] 设备对齐：core 统一迁移到训练设备（L8 失败保持原设备）
                core = self._place_core(core)
                from common.L4_0_engines.training.whole_brain.vocab_growth_hook import (
                    VocabGrowthHook)
                _vg = VocabGrowthHook.get_instance()
                _vg.step("\n".join(texts), core, self._global_step)
                # BPE tokenize 固定 [SOS+ids+EOS+PAD] 到 seq_len → 直接堆叠 (B, seq_len)
                # [XPU] dev 先行取得，target_ids 跟随模型所在设备（设备对齐，避免 cpu/xpu cat 冲突）
                dev = next(bridge._four_head.parameters()).device
                target_ids = torch.tensor([_vg.tokenize(t) for t in texts], device=dev)
                # [P87] 条件化训练头：contexts[i] 非空 → 该条以 context 语义作条件、
                # texts[i] 作目标输出（经验配对：输入→输出 / 目标→成功 / 失败→教训）；
                # 缺省回退 text 自回归 next-token 预测（P48-R15 原路径零回归）
                ctxs = multi.get("contexts") or [None] * len(texts)
                sem_seq = torch.cat([
                    bridge.text_to_token_seq(ctxs[i] if ctxs[i] else texts[i],
                                             dev, core)
                    for i in range(len(texts))
                ], dim=0)  # (B, n, d)
                # [2026-08-25 统一训练引擎·scope] language scope 仅语料文本：剥离
                # 多批自动附加的感知帧，纯语言区域梯度（感知编码器不收梯度）。
                if self._scope() == "language":
                    for _k in ("vision", "audio", "touch"):
                        multi[_k] = None
                perception = {k: multi.get(k) for k in ("vision", "audio", "touch")
                              if multi.get(k) is not None} or None
                loss = bridge.compute_e2e_loss(core, sem_seq, target_ids,
                                               perception=perception,
                                               entropy_reg=self._entropy_reg)
                if loss is not None:
                    # [P84] 反思经验附加监督（修复反思源架空，多批路径）
                    loss = self._attach_reflection_aux(
                        loss, multi, dev, core, _vg)
                    return loss
                print("[P140-DBG] 多批路径e2e_loss=None，回退单条")
                # L8：多批失败 → 回退单条（原路径）
            # [2026-08-25 统一训练引擎·scope] 单条路径同样按 scope 选批：language
            # 仅语料文本、video 视频批、image 视觉帧批、full auto 全模态。
            # [P139-修复] 空批重试：批次源不稳定（感知/视频/字形等源可能返回空文本），
            # 重试最多3次获取有效语料批次，避免训练步间歇性None（成功率从65%→90%+）
            batch = None
            for _retry in range(3):
                batch = rtd.next_batch_for_scope(self._scope())
                if batch and batch.get("text"):
                    break
            if not batch or not batch.get("text"):
                return None
            text = batch["text"]
            # 系统装配的认知意识矩阵（同一实例；薄入口按 core 段配置驱动，补丁34-速度）
            core = self._resolve_core()
            # [XPU] 设备对齐：core 统一迁移到训练设备（L8 失败保持原设备）
            core = self._place_core(core)
            # [补丁33] 词表自适应内建：tokenize（静态+动态词表自动查询）+ 观察 + 定时习得
            # （替换原硬编码 SEQ_LEN=16/静态词表：语言训练走统一引擎的核心补齐）
            from common.L4_0_engines.training.whole_brain.vocab_growth_hook import (
                VocabGrowthHook)
            _vg = VocabGrowthHook.get_instance()
            _vg.step(text, core, self._global_step)
            # [XPU] dev 先行取得，target_ids 跟随模型所在设备（设备对齐）
            dev = next(bridge._four_head.parameters()).device
            target_ids = torch.tensor([_vg.tokenize(text)], device=dev)
            # [P49/P50] token 级序列输入（替代整句复制：I 头恢复位置结构，语义编码可训）
            # [P87] 条件化训练头：批次带 context（经验配对）→ context 语义作条件、
            # text 作目标输出；缺省回退 text 自回归 next-token 预测（原路径零回归）
            sem_text = batch.get("context") or text
            sem_seq = bridge.text_to_token_seq(sem_text, dev, core)
            perception = {k: batch.get(k) for k in ("vision", "audio", "touch")
                          if batch.get(k) is not None} or None
            loss = bridge.compute_e2e_loss(core, sem_seq, target_ids,
                                           perception=perception,
                                           entropy_reg=self._entropy_reg)
            # [P140-根因修复] compute_e2e_loss 可能返回None（感知帧不稳定/组件异常），
            # 原代码直接传给 _attach_reflection_aux → 静默返回None无日志。
            # 此处显式检查并记录，便于定位间歇性失败根因。
            if loss is None:
                print("[P140-DBG] _compute返回None: e2e_loss=None text_len=%d kind=%s percept=%s" % (
                    len(text) if text else 0, batch.get("_kind","?"),
                    "有" if perception else "无"))
                return None
            # 训练产物落盘已提取为通用环节（_persist_training_outputs，补丁34：
            # 所有相位每 50 步统一 checkpoint + 世代，消除 core_language 双落盘）
            # [P84] 反思经验附加监督（修复反思源架空）
            loss = self._attach_reflection_aux(loss, batch, dev, core, _vg)
            return loss
        except Exception as e:  # noqa: BLE001 — L8 优雅降级
            import traceback as _tb
            print("[P140-DBG] _compute异常: %s\n%s" % (e, _tb.format_exc(limit=6)))
            _logger.debug("统一 e2e 语言训练降级(回退原逻辑): %s", e)
            return None
