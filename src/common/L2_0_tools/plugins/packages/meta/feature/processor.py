#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
元学习特征包 - 切片链处理器
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

from typing import Dict, List, Any, Callable
import time



class SliceChainProcessor(ToolBase):
    """切片链处理器"""

    def __init__(self):
        self.chains: Dict[str, List[Any]] = {}
        self.processing_history: List[Dict[str, Any]] = []

    def create_chain(self, chain_id: str):
        """
        创建切片链

        Args:
          chain_id: 链ID
        """
        if chain_id not in self.chains:
            self.chains[chain_id] = []

    def add_to_chain(self, chain_id: str, slice_obj: Any):
        """
        添加切片到链

        Args:
          chain_id: 链ID
          slice_obj: 切片对象
        """
        if chain_id not in self.chains:
            self.chains[chain_id] = []

        # 按时间戳排序插入
        self.chains[chain_id].append(slice_obj)
        self.chains[chain_id].sort(key=lambda x: x.timestamp)

    def process_chain(self, chain_id: str,
                      processor: Callable[[List[Any]], Any]) -> Any:
        """
        处理切片链

        Args:
          chain_id: 链ID
          processor: 处理器函数

        Returns:
          处理结果
        """
        if chain_id not in self.chains or not self.chains[chain_id]:
            return None

        result = processor(self.chains[chain_id])

        self.processing_history.append({
            'timestamp': time.time(),
            'chain_id': chain_id,
            'n_slices': len(self.chains[chain_id]),
            'result_type': type(result).__name__
        })

        return result

    def merge_chains(self, chain_ids: List[str],
                     merge_strategy: str = 'concatenate') -> List[Any]:
        """
        合并多个切片链

        Args:
          chain_ids: 链ID列表
          merge_strategy: 合并策略 ('concatenate', 'interleave')

        Returns:
          合并后的切片列表
        """
        all_slices = []

        for chain_id in chain_ids:
            if chain_id in self.chains:
                all_slices.extend(self.chains[chain_id])

        if merge_strategy == 'concatenate':
            return sorted(all_slices, key=lambda x: x.timestamp)
        elif merge_strategy == 'interleave':
            # 交替合并
            chains = [self.chains[chain_id]
                      for chain_id in chain_ids if chain_id in self.chains]
            merged = []
            max_len = max(len(c) for c in chains)

            for i in range(max_len):
                for chain in chains:
                    if i < len(chain):
                        merged.append(chain[i])

            return merged
        else:
            return all_slices

    def get_chain_stats(self, chain_id: str) -> Dict[str, Any]:
        """
        获取链统计信息

        Args:
          chain_id: 链ID

        Returns:
          统计信息
        """
        if chain_id not in self.chains:
            return {}

        slices = self.chains[chain_id]

        return {
            'chain_id': chain_id,
            'n_slices': len(slices),
            'first_timestamp': slices[0].timestamp if slices else None,
            'last_timestamp': slices[-1].timestamp if slices else None,
            'time_span': slices[-1].timestamp - slices[0].timestamp if len(slices) >= 2 else 0
        }

    def clear_chain(self, chain_id: str):
        """清除指定链"""
        if chain_id in self.chains:
            self.chains[chain_id] = []

    def clear_all_chains(self):
        """清除所有链"""
        self.chains.clear()

    def get_all_chains(self) -> Dict[str, List[Any]]:
        """获取所有链"""
        return {k: v.copy() for k, v in self.chains.items()}
