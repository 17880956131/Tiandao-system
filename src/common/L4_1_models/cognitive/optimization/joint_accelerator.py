# -*- coding: utf-8 -*-
"""
联合加速器核心组件
实现马尔可夫链、认知矩阵、CPU分支预测的紧耦合
"""

from dataclasses import dataclass
import logging

from common.L1_0_definitions.types.modeling.joint_accelerator_types import BranchHint


logger = logging.getLogger(__name__)
