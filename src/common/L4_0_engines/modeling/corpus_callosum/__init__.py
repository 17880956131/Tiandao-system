# -*- coding: utf-8 -*-
"""
胼胝体机制 — 模型间通讯架构

借鉴大脑胼胝体连接左右半球的机制，实现模型间的信息传递、互补短板、整合输出。

核心组件:
- CorpusCallosum: 胼胝体核心，管理纤维束和半球
- Tract: 纤维束基类，定义信息传递的标准接口
- 12 条具体纤维束（VisualTract / AuditoryTract / SemanticTract / MotorTract
  / AttentionTract / MemoryTract / AffectTract / MetaCognitiveTract
  / SpikeTract / BuilderResultTract / ReviewerFeedbackTract
  / InferiorLongitudinalTract(下纵束，同侧长程联络纤维)）
- GateController: 三层门控控制器（输入/强度/时序）
- Hemisphere: 半球定义，代表一个参与通讯的模型

设计文档: docs/SYSTEM_TREE_ARCHITECTURE.md 第三章 3.3 节

与圆桌协议的区别:
- 圆桌协议: C4 系统间通讯（平等协商），位于 runtime/round_table/
- 胼胝体:   模型间通讯（信息整合），位于 engines/modeling/corpus_callosum/

用法:
    from common.L4_0_engines.modeling.corpus_callosum import (
        CorpusCallosum,
        Hemisphere,
        VisualTract,
        GateController,
    )

    cc = CorpusCallosum()
    left = Hemisphere("left", lateralization=["reasoning"])
    right = Hemisphere("right", lateralization=["vision"])
    cc.register_hemisphere("left", left)
    cc.register_hemisphere("right", right)
    result = cc.transmit("right", "left", data, "visual")
"""

from __future__ import annotations

from .base import CorpusCallosum, get_corpus_callosum
from .gating import (
    GateController,
    TIMING_BATCH,
    TIMING_DELAYED,
    TIMING_NOW,
)
from .hemisphere import Hemisphere, HemisphereStatus
from .tract import (
    AffectTract,
    AttentionTract,
    AuditoryTract,
    BuilderResultTract,
    DIRECTION_BIDIRECTIONAL,
    DIRECTION_LEFT_TO_RIGHT,
    DIRECTION_RIGHT_TO_LEFT,
    InferiorLongitudinalTract,
    MemoryTract,
    MetaCognitiveTract,
    MotorTract,
    ReviewerFeedbackTract,
    SemanticTract,
    SpikeTract,
    Tract,
    VisualTract,
    create_standard_tracts,
)

__all__ = [
    # 核心
    "CorpusCallosum",
    "get_corpus_callosum",
    # 半球
    "Hemisphere",
    "HemisphereStatus",
    # 纤维束基类
    "Tract",
    # 12 条具体纤维束
    "VisualTract",
    "AuditoryTract",
    "SemanticTract",
    "MotorTract",
    "AttentionTract",
    "MemoryTract",
    "AffectTract",
    "MetaCognitiveTract",
    "SpikeTract",
    "BuilderResultTract",
    "ReviewerFeedbackTract",
    "InferiorLongitudinalTract",
    "create_standard_tracts",
    # 方向常量
    "DIRECTION_BIDIRECTIONAL",
    "DIRECTION_LEFT_TO_RIGHT",
    "DIRECTION_RIGHT_TO_LEFT",
    # 门控
    "GateController",
    "TIMING_NOW",
    "TIMING_DELAYED",
    "TIMING_BATCH",
]
