# -*- coding: utf-8 -*-
"""Concept Label 数据类型定义 — L1 定义层版本

概念标签系统所需的核心数据类

[架构修复 2026-08-30] 原文件从 L4_0_engines/cognitive/integrations/bridges/concept/label
导入 ConceptLabels，形成 L1→L4 反向依赖，违反架构分层原则，
且导致 kg 模块导入变慢（1.8秒）。
现已将 ConceptLabels 下沉到 L1 types/concept/concept_labels.py，
本文件从 L1 本地导入，消除反向依赖。
"""
from __future__ import annotations

from common.L1_0_definitions.types.concept.concept_labels import ConceptLabels

from common.L1_0_definitions.types.programming_types import LearningEpisode


# 域前缀别名 — 消除与 programming_types 的命名歧义
ConceptLabelEpisode = LearningEpisode

__all__ = ["ConceptLabels", "LearningEpisode", "ConceptLabelEpisode"]
