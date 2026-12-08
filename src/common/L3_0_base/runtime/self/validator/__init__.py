# -*- coding: utf-8 -*-
# [P214] 系统侧观察者/验证器共享层 — L3_0_base/runtime/self/validator/
#
# 本包是天道系统的"系统侧 numpy 观察者/验证器"统一目录:
#   - 无梯度, 无 torch 训练
#   - 仅做观察、监控、验证、记录
#   - 被混合层 (MeditationMode / MirrorMindMode / VibeThinkerEngine) 调用
#
# 8 个组件清单 (分工分类):
#   1. DMNMonitor               — DMN 监控器 (执我检测)
#   2. MetaAwarenessObserver    — 元觉知观察者 (去人称 Born 叙事)
#   3. MirrorMindObserver       — 镜心观察者 (纯反射, 不评判)
#   4. StepVerificationLayer    — 步进验证层 (CLR 自证机制)
#   5. ActiveIgnorance          — 主动无知 (Born < 阈值 → 拒绝回答)
#   6. RuntimeSelfValidator     — 运行时自检验证器 (双轨对比) — 薄壳过渡
#   7. GoldenBaselineStore      — 黄金基线存储 (已知正确输出基线)
#   8. ThreeLayerCheckpoint     — 三层检测协调器 — 薄壳过渡
#
# 迁移记录: 2026-09-08 (P214)
# 详见: docs/problems/P214_组件分类与系统侧共享层迁移.md

from .dmn_monitor import DMNMonitor
from .meta_awareness_observer import MetaAwarenessObserver
from .mirror_mind_observer import MirrorMindObserver
from .step_verification_layer import StepVerificationLayer
from .active_ignorance import ActiveIgnorance
from .runtime_self_validator_engine import RuntimeSelfValidator
from .baseline import GoldenBaselineStore
from .three_layer_checkpoint import ThreeLayerCheckpoint

__all__ = [
    "DMNMonitor",
    "MetaAwarenessObserver",
    "MirrorMindObserver",
    "StepVerificationLayer",
    "ActiveIgnorance",
    "RuntimeSelfValidator",
    "GoldenBaselineStore",
    "ThreeLayerCheckpoint",
]
