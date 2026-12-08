# -*- coding: utf-8 -*-
"""CheckpointPersistMixin — 训练产物落盘 + post_checkpoint 清洗钩子

从 CheckpointMixin 拆分（P592 / P168 Mixin 拆分，单文件 <=500 行），负责：
- _persist_training_outputs：统一训练产物落盘（checkpoint + 世代快照，L8 降级）
- _trigger_post_checkpoint_cleansing：天阶清洗环 post_checkpoint 钩子（fail_soft）

依赖主类持有：_resolve_core() / _current_phase。
被 strategy_unified_step / training_step_mixin 经 self.* 调用，
主类经多继承（MRO）组合本 Mixin 即获得该能力。
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class CheckpointPersistMixin:
    """训练产物落盘 + post_checkpoint 清洗钩子 Mixin"""

    def _persist_training_outputs(self, loss_val: float,
                                  push_generation: bool = True) -> None:
        """[补丁34] 统一训练产物落盘：checkpoint + 世代快照（所有相位，L8 降级）。

        [P48-R20 世代定义整改]：世代=训练周期（epoch）末整体产物。
          - checkpoint：每 50 步瞬时快照（LanguageCheckpoint）
          - 世代：仅 push_generation=True 时落盘（引擎按 epoch_steps 触发），
            full + int8 量化（~40MB），不再每 50 步产生一个世代。
        从 core_language 专属落盘提取为通用环节（补丁6/4 复用不重造）。
        """
        try:
            from common.L4_0_engines.cognitive.e2e_language_bridge import E2ELanguageBridge
            bridge = E2ELanguageBridge.get_instance()
            if not bridge.is_enabled:
                return
            core = self._resolve_core()  # 同一实例/配置驱动（补丁34-速度）
            gs = None
            try:
                from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
                gs = ConsciousnessRegistry.get_instance().global_space
            except Exception as e:
                logger.warning("_persist_training_outputs 操作失败: %s", e)
            try:
                from common.L4_0_engines.cognitive.language_checkpoint import (
                    LanguageCheckpoint,
                )
                LanguageCheckpoint.get_instance().save_language_weights(
                    bridge=bridge, core=core, gs=gs, loss=float(loss_val))
            except Exception as _e:
                logger.debug("统一 checkpoint 落盘降级: %s", _e)
            # [P48-R20] 世代仅在 epoch 末落盘（push_generation 由引擎按 epoch_steps 触发）
            if push_generation:
                try:
                    from common.L2_0_tools.modeling.weights.training_generation import (
                        TrainingGenerationStack,
                    )
                    _tgs = TrainingGenerationStack.get_instance()
                    # [P807] push 时记录本世代生效的目标向量（loss_weight 查表行），
                    # 供相邻世代目标向量距离（认知损失度量）落盘审计；无配置行 → 空 dict。
                    _p807_vec = {}
                    try:
                        if hasattr(self, "_p807_current_target_vector"):
                            _p807_vec = self._p807_current_target_vector() or {}
                    except Exception:  # noqa: BLE001 — L8
                        _p807_vec = {}
                    # [P822] 进化驱动回路：epoch 末评估当前候选→set_fitness→pop 耗尽
                    # select_and_evolve；返回本代训练基因覆盖记录向量（kill switch 关
                    # →空 dict，沿用 P807 缺省，零回归）。L8 异常不阻断世代落盘。
                    try:
                        if hasattr(self, "_p822_on_epoch_end"):
                            _evo_vec = self._p822_on_epoch_end(float(loss_val))
                            if _evo_vec:
                                _p807_vec = _evo_vec
                    except Exception as _ee:  # noqa: BLE001
                        logger.debug("[P822] 进化步降级: %s", _ee)
                    _tgs.push_training_generation(
                        name=f"system_{self._current_phase}", loss=float(loss_val),
                        weights=_tgs.capture_training_outputs(
                            bridge=bridge, core=core, gs=gs),
                        metadata={"source": "WholeBrainTrainingEngine",
                                  "phase": self._current_phase,
                                  "p807_target_vector": _p807_vec})
                except Exception as _e:
                    logger.debug("统一世代落盘降级: %s", _e)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("统一产物落盘降级: %s", e)

    def _trigger_post_checkpoint_cleansing(self) -> None:
        """[2026-08-23 7.6-B] 天阶清洗环 post_checkpoint 钩子（fail_soft）

        c4_integration.yaml c4-tianjie-001 定义天阶 trigger_phase=post_checkpoint，
        即 checkpoint 落盘后做批量清洗（权重归一/过期清理/数据集拆分）。默认
        dry_run 仅扫描生成报告，不改动仓库。任一环节不可用（链未激活/扫描器未
        加载/执行异常）均降级跳过，不影响训练主流程。

        [2026-10-08 修复] dry_run 扫描会在超大权重目录树（21.6GB+ 海量文件）上
        逐个 getmtime，实测阻塞训练主线程 >10 分钟（py-spy 确认卡在 scanner
        _cleanup_old_refined_weights）。训练场景设 TIANDAO_SKIP_POST_CHECKPOINT_
        CLEANSING=1 直接跳过，避免训练被清洗环拖死。
        """
        import os
        if os.environ.get("TIANDAO_SKIP_POST_CHECKPOINT_CLEANSING") == "1":
            logger.debug("环境变量跳过 post_checkpoint 清洗（训练提速）")
            return
        try:
            from common.L5_1_system.whole_brain_system_init import get_c4_security_chain
            chain = get_c4_security_chain()
            if chain is None:
                logger.debug("C4SecurityChain 未激活，跳过清洗环")
                return
            result = chain.run_cleansing_scan(dry_run=True)
            logger.debug("清洗环结果: %s", result)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("清洗环 post_checkpoint 降级: %s", e)
