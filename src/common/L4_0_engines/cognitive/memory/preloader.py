"""记忆预加载器 — 已降解为薄壳（兼容占位）

本模块为兼容占位层，无持久化数据加载逻辑。
真实实现由系统编排器统一管理。

整改记录：
  - 2026-07-XX: 标记为薄壳兼容层
"""
from common.L1_0_definitions.types.cognitive.memory_preloader_types import MemoryReport

from common.L5_0_core.memory.ops.preloader import MemoryPreloader
