# -*- coding: utf-8 -*-
"""Shannon 输出验证器 — 类型定义（L1 定义层）

从 L4_0_engines.research.shannon.output.validator 下沉的纯数据类型，包含：
  - ValidationResult: 输出验证结果
"""
from __future__ import annotations

from dataclasses import dataclass


from common.L4_0_engines.desktop.services._types import ValidationResult


# 域前缀别名 — 消除与 self_validation_types 的命名歧义
ShannonValidationResult = ValidationResult
