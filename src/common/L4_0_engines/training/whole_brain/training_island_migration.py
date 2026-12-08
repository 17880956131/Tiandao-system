# -*- coding: utf-8 -*-
"""
P151 训练孤岛治理 — 核心训练类迁移模块

将L2_0_tools/training下的核心训练类包装为TrainableComponent，
注册到ComponentRegistry，由WholeBrainTrainingEngine统一调度。

迁移状态（经接口甄别后）：
- LearnTrainer (L2_0_tools/training/learn_trainer.py) — 已真正接通 torch 计算图
  （compute_unified_loss + get_unified_params，手动构造 wrapper）
- SensorySelfSupervisedComponent — 已收编（P348-P2B）：去优化器化后实现
  train_step(batch, global_step)，由 bootstrap_adapter 注册进 ComponentRegistry，
  本模块不重复注册
- ModelTrainer — 跳过：接口为 train(model,data,config) 完整epoch，非单步组件
- DistillationComponent — 已收编（P348-P2B 批次2#3）：教师侧 produce_batch 外置为数据生产，学生侧 train_step(batch, global_step) 只做前向返回蒸馏 loss；删自建 _consciousness_optimizer 与两处 _orch._optimizer.step()，组件在 boot() 时自注册进 ComponentRegistry，本模块不重复注册
- MixedPrecisionTrainer — 跳过：需外部model+optimizer，是AMP包装器
- UnifiedMultimodalTrainer — 已合并进引擎（P348-P2B）：融合 / 联合损失 / 取数 / 对齐职责
  分别由 MultimodalPerceptionEngine、MultimodalJointLoss、MultimodalAcquirerStep、
  _multimodal_alignment_engine 覆盖（P146 不重复实现），冗余独立训练器已删除，本模块不注册

注：其余 3 个原 P151 候选经甄别后接口不匹配 TrainableComponent 契约，
    强行注册只会在 ComponentRegistry 制造 error/零-loss 空壳，故移除自动注册。
"""
from __future__ import annotations

import logging
from typing import Dict, Any

from common.L3_0_base.base.trainer.legacy_trainer_wrapper import (
    LegacyTrainerWrapper,
    wrap_and_register_legacy_trainers,
)
from common.L3_0_base.base.trainer.trainable_component import ComponentRegistry

_logger = logging.getLogger("TrainingIslandMigration")

# 已迁移的训练类注册表
_MIGRATED_TRAINERS: Dict[str, Any] = {}


def migrate_core_trainers() -> int:
    """迁移核心训练类到ComponentRegistry

    Returns:
        成功迁移的数量
    """
    global _MIGRATED_TRAINERS

    trainers_to_migrate = {}
    learning_rates = {}

    # 1. ModelTrainer — 不适合作为 TrainableComponent
    # 接口是 train(model, data, config) 完整 epoch 循环，无 train_step(batch)；
    # 内部自建 AdamW+独立 backward，是训练控制器而非自包含组件。
    try:
        from common.L2_0_tools.plugins.packages.trainer import ModelTrainer  # noqa: F401
        _logger.info("[P151] ModelTrainer 跳过: 接口为 train(model,data,config) 完整epoch，非单步组件")
    except Exception as e:
        _logger.debug("[P151] ModelTrainer不可用: %s", e)

    # 2. DistillationComponent — 已收编（P348-P2B 批次2#3）：
    # 教师侧 produce_batch(topic) 外置为数据生产（Ollama 网络请求不进训练图）；
    # 学生侧 train_step(batch, global_step) 只做前向返回蒸馏 loss；
    # 已删自建 _consciousness_optimizer 与两处 _orch._optimizer.step()（红线 8）。
    # 组件在 boot() 时自注册进 ComponentRegistry，本模块不重复注册。
    try:
        from common.L2_0_tools.training.distill_trainer import DistillationComponent  # noqa: F401
        _logger.info("[P151] DistillationComponent 已收编: 教师外置数据生产+学生 train_step，boot() 自注册")
    except Exception as e:
        _logger.debug("[P151] DistillationComponent不可用: %s", e)

    # 3. LearnTrainer — 手动构造 wrapper（唯一真正接通 torch 计算图的）
    # 旧接口 train_step(np.ndarray) 返回 float dict，无法直接接入统一优化器；
    # 改用 compute_unified_loss（torch loss）+ get_unified_params（encoder+predictor 参数）。
    try:
        from common.L2_0_tools.training.learn_trainer import LearnTrainer
        _lt = LearnTrainer()
        _lt_registry = ComponentRegistry.get_instance()
        if "learn_trainer" not in _lt_registry.get_all():
            _lt_wrapper = LegacyTrainerWrapper(
                name="learn_trainer",
                legacy_trainer=_lt,
                train_step_fn=lambda t, b, s: t.compute_unified_loss(b),
                get_params_fn=lambda t: t.get_unified_params(),
                learning_rate=1e-4,
            )
            _lt_registry.register(_lt_wrapper)
        _logger.info("[P151] 准备迁移: LearnTrainer (torch 计算图)")
    except Exception as e:
        _logger.debug("[P151] LearnTrainer不可用: %s", e)

    # 4. SensorySelfSupervisedComponent — 已收编为 TrainableComponent（P348-P2B）
    # 原"跳过"理由（私有 _train_step + 自建 optimizer）已随去优化器化改造失效；
    # 现由 bootstrap_adapter._bind_sensor_stack_post_init 注册进 ComponentRegistry，
    # 本模块不重复注册（避免与 bootstrap 双注册）。
    try:
        from common.L2_0_tools.training.sensory_self_supervised import SensorySelfSupervisedComponent  # noqa: F401
        _logger.info("[P151] SensorySelfSupervisedComponent 已收编: 注册职责移交 bootstrap_adapter (P348-P2B)")
    except Exception as e:
        _logger.debug("[P151] SensorySelfSupervisedComponent不可用: %s", e)

    # 5. MixedPrecisionTrainer — 不适合作为 TrainableComponent
    # __init__ 必须传入外部 model+optimizer+device，是 AMP 训练包装器而非可训练组件；
    # 无参构造直接失败，无法注册。
    try:
        from common.L2_0_tools.training.mixed.precision.trainer import MixedPrecisionTrainer  # noqa: F401
        _logger.info("[P151] MixedPrecisionTrainer 跳过: 需外部model+optimizer，是AMP包装器")
    except Exception as e:
        _logger.debug("[P151] MixedPrecisionTrainer不可用: %s", e)

    # 6. UnifiedMultimodalTrainer — 已合并进引擎（P348-P2B）
    # 原独立多模态训练器（视觉+语音+触觉 pipeline + 自建 optimizer + 内嵌 AMP）判定为重复实现：
    # 融合 / 联合损失 / 取数 / 对齐职责分别由 MultimodalPerceptionEngine、MultimodalJointLoss、
    # MultimodalAcquirerStep、WholeBrainTrainingEngine._multimodal_alignment_engine 覆盖（P146 不重复实现）。
    # 冗余实现已随批次 2 第 2 项删除，本模块不注册（避免与引擎侧重复）。

    # 批量注册
    registered = wrap_and_register_legacy_trainers(trainers_to_migrate, learning_rates)
    _MIGRATED_TRAINERS = trainers_to_migrate

    _logger.info("[P151] 核心训练类迁移完成: %d/%d 已注册",
                 registered, len(trainers_to_migrate))

    return registered


def get_migration_status() -> Dict[str, Any]:
    """获取迁移状态"""
    registry = ComponentRegistry.get_instance()
    all_components = registry.get_all()

    return {
        "total_attempted": len(_MIGRATED_TRAINERS),
        "registered": len(all_components),
        "registered_names": list(all_components.keys()),
        "migrated_trainers": list(_MIGRATED_TRAINERS.keys()),
    }


# 自动迁移（模块导入时执行）
try:
    migrate_core_trainers()
except Exception as e:
    _logger.debug("[P151] 自动迁移失败: %s", e)
