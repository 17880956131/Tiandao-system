# -*- coding: utf-8 -*-
"""[P1038/P168] P362 数据缓冲读写 Mixin（从 training_step_mixin 抽取，≤500 行）。

职责：
- [P362] `write_to_data_buffer`：推理侧前向后把数据字典写入 DataBuffer 共享单例；
- [P362] `get_data_buffer_stats`：读取缓冲区统计（共享单例解析失败时回退实例缓存）。

依赖：
- 缓冲单例经 `whole_brain_data_buffer.get_shared_data_buffer()` 方法内局部 import 获取，避免循环导入；
- 状态 self._data_buffer 与主训练步/神经训练调度线程共享写入；本 Mixin 读取沿用
  `getattr(self, '_data_buffer', None)` 兜底，不改变既有共享语义；
- 不持有模型权重、不构成独立训练器/优化器。

创建时间：2026-11-18（P1038 规则 G 超长治理 P0 第三片抽取；纯结构搬迁，未改逻辑/签名/常量）。
"""
from typing import Any, Dict


class DataBufferP362Mixin:
    """P362 数据缓冲读写：共享单例写入 + 统计读取，纯数据通路。"""

    def write_to_data_buffer(self, data: Dict[str, Any]) -> bool:
        """[P362] 推理时写入数据到 DataBuffer

        推理侧每完成一个前向，调用此方法把数据存下来，
        训练时从缓冲区采样。

        Args:
            data: 数据字典（各种模态的张量/特征）

        Returns:
            是否写入成功
        """
        # [P644] 统一走模块级共享单例（与心跳 add / 采样 / P563 线程同一缓冲），不再 here fresh。
        try:
            from common.L4_0_engines.training.whole_brain.whole_brain_data_buffer import (
                get_shared_data_buffer
            )
            data_buffer = get_shared_data_buffer()
            self._data_buffer = data_buffer
        except Exception:
            return False

        return data_buffer.add(data)

    def get_data_buffer_stats(self) -> Dict[str, Any]:
        """[P362] 获取数据缓冲区统计（[P644] 统一解析到模块级共享单例，与写入/采样同一缓冲）。"""
        try:
            from common.L4_0_engines.training.whole_brain.whole_brain_data_buffer import (
                get_shared_data_buffer)
            data_buffer = get_shared_data_buffer()
            self._data_buffer = data_buffer
        except Exception:
            data_buffer = getattr(self, '_data_buffer', None)
        if data_buffer is None:
            return {"exists": False, "size": 0}
        stats = data_buffer.stats()
        stats["exists"] = True
        return stats
