# -*- coding: utf-8 -*-
"""因果推理 — 类型定义（L1 定义层）

从 L4_1_models.components.cognitive.causal.reasoning 下沉的纯数据类型，包含：
  - CausalGraph: 因果图结构
  - CausalRelation: 因果关系
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


from common.L4_1_models.reasoning.causal_inference import CausalGraph


from common.L4_1_models.reasoning._types import CausalRelation
