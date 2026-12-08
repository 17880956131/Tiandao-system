# -*- coding: utf-8 -*-
"""参数精炼模块 — 分片 + 剪枝 + 量化 + 压缩 + 时间窗存储 + 渐进加载

子模块:
  shard.py         参数分片管理器 — 大权重→500MB小分片 + 按需加载
  pipeline.py      参数提纯流水线 — 分片→剪枝→量化→压缩 四阶段
  time/window.py   时间窗分片存储 — 按日/周/月归档 + 120GB自动分片
  chunk/loader.py  运行时渐进加载器 — 按需加载 + 后台精炼 + 热替换

闭环:
  实时学习 → 时间窗归档 (日/周/月)
        ↓
  500MB分片 × N → 渐进加载 (最多3片 1.5GB内存)
        ↓
  后台精炼 (空闲触发) → 剪枝→量化→压缩
        ↓
  精炼小版本热替换 → 下次加载自动使用

120GB大模型方案:
  compute_shard_plan(120, 500) → 246 chunks
  ProgressiveChunkLoader → 流式加载 3片/次 (1.5GB峰值)

传统 vs 天道:
  传统: safetensors 120GB单体 → 全量加载 → 需要 4×A100
  天道: 246个 .nshard 分片 → 渐进加载 → 消费级GPU可运行

用法:
  from common.L4_0_engines.infra.refine import (
      TimeWindowManager, compute_shard_plan,        # 时间窗分片
      ProgressiveChunkLoader,                       # 渐进加载
      RefinePipeline, RefineConfig,                 # 精炼流水线
      WeightSharder, ShardIndex,                    # 基础分片
  )

  # 120GB模型分片
  plan = compute_shard_plan(120, 500)   # → {chunks_needed: 246, ...}
  tw = TimeWindowManager("data/weights/time_shards", 500)
  tw.archive_large_model("llm_base", giant_weights_dict)

  # 运行时渐进加载
  loader = ProgressiveChunkLoader("data/weights/time_shards", "llm_base_import_20260606")
  for step in range(1000):
      chunk_id = step % loader.total_chunks   # 自动循环
      weights = loader.load_next(chunk_id)     # 自动释放旧片
      result = process(weights)

  # 实时学习每日归档
  tw.archive("vision", today_weights, source="realtime_learn")
  tw.archive("language", today_weights, window_type="daily")
"""

from .shard import WeightSharder, ShardIndex, ChunkMeta
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from .pipeline import RefinePipeline, RefineConfig, RefineReport
from .time.window import (TimeWindowManager, WindowMeta,
                            TimeChunkMeta as TimeChunkMeta2,
                            compute_shard_plan)
from .chunk.loader import ProgressiveChunkLoader

__all__ = [
    "WeightSharder", "ShardIndex", "ChunkMeta",
    "RefinePipeline", "RefineConfig", "RefineReport",
    "TimeWindowManager", "WindowMeta", "compute_shard_plan",
    "ProgressiveChunkLoader",
]

