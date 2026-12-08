r"""
意识涌现 — 自指涉模块

2. 自指涉 (SelfReferentialLoop)
   意识状态 → 调制注意力分布 → 改变感知编码 → 更新意识状态
   闭环: sensory → encode → consciousness → attention_gate → re_encode → delta_loss
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional


from common.L4_0_engines.cognitive.consciousness.variants.emergence import SelfReferentialLoop  # [P1-cleanup] 去重: 从 canonical 位置导入
