# -*- coding: utf-8 -*-
"""
slice_manager.py — 天道系统分片切片管理器 v1.0

功能:
  1. 分层加载 — 核心层(必须) vs 可选层(按需)
  2. 增量切片加载 — checkpoint 分成多个 shard，按需加载
  3. 内存自适应 — 根据可用内存决定加载多少层
  4. 热切换 — 不中断推理的情况下替换层
  5. 差分压缩 — 只保存和加载权重的变化(delta)

分片策略:
  shard_0_core:  embedding + lstm + lm_head + classifier  (必须, ~10MB)
  shard_1_attn:   attention_ensemble + sparse_attn         (可选, ~20MB)
  shard_2_moe:   moe (如启用)                           (可选, ~30MB)
  shard_3_ssm:   ssm (如启用)                            (可选, ~5MB)
  shard_4_vision: vision_encoder + audio_encoder          (可选, ~50MB)

使用:
  sm = SliceManager(model)
  sm.load_core()              # 只加载核心层
  sm.load_optional("moe")    # 按需加载 MoE
  sm.save_shard("core")      # 保存核心层切片
  delta = sm.compute_delta() # 计算权重变化量
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import copy
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
