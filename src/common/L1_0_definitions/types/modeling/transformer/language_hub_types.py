# -*- coding: utf-8 -*-
"""语言中枢 — 类型定义（L1 定义层）

从 L4_1_models.transformer.variants.language_hub 下沉的纯数据类型，包含：
  - HubMode: 语言中枢工作模式枚举
  - HubOutput: 语言中枢输出
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional


class HubMode(Enum):
    LANGUAGE_TO_CONSCIOUSNESS = "lang_to_cog"
    CONSCIOUSNESS_TO_LANGUAGE = "cog_to_lang"
    LANGUAGE_TO_WORLD = "lang_to_world"
    WORLD_TO_LANGUAGE = "world_to_lang"
    FULL_INTEGRATION = "full"


@dataclass
class HubOutput:
    cls_embed: Any
    logits: Any
    consciousness_input: Any
    world_params: Any
    attention_weights: Optional[Any] = None
