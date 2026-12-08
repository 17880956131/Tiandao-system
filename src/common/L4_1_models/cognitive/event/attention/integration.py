#!/usr/bin/env python3
from common.L4_1_models.cognitive.historical.time.axis import SpatialTemporalIndex
# -*- coding: utf-8 -*-

"""
事件系统与自注意力模块集成
实现事件系统与自注意力模块的联动,提升事件处理和认知能力
"""
from common.L3_0_base import BaseModule

import time
import torch
from typing import Dict, Any, List

from ._types import EventAttentionResult

# v2.0: 配置驱动工厂，消除硬编码变体接线
from common.L4_1_models.attention.factory import get_attention_class
import logging
_logger = logging.getLogger(__name__)
try:
    UnifiedAttention = get_attention_class("unified_attention")
except Exception as e:
    _logger.warning("integration 执行失败: %s", e)
    UnifiedAttention = None

class EventAttentionIntegrator(BaseModule):
    """事件系统与自注意力模块集成器"""

    def __init__(self, attention_model):
        """初始化事件注意力集成器"""
        self.attention_model = attention_model
        self.event_embeddings = {}
        self.embedding_dim = 512  # 默认嵌入维度

    def event_to_embedding(self, event) -> torch.Tensor:
        """将事件转换为嵌入向量"""

        if event.event_id in self.event_embeddings:
            return self.event_embeddings[event.event_id]

        # 构建事件特征向量
        # 时间特征
        year_embedding = torch.tensor([event.year / 2000.0], dtype=torch.float32)

        # 空间特征
        coord = event.get_coordinates()
        spatial_embedding = torch.tensor([coord.x / 100.0, coord.y / 100.0, coord.z / 1000.0], dtype=torch.float32)

        # 文本特征(简单的长度特征)
        text_embedding = torch.tensor([
            len(event.name) / 50.0,
            len(event.description) / 200.0,
            len(event.impact) / 300.0
        ], dtype=torch.float32)

        # 组合特征
        embedding = torch.cat([year_embedding, spatial_embedding, text_embedding])

        # 扩展到固定维度
        if len(embedding) < self.embedding_dim:
            padding = torch.zeros(self.embedding_dim - len(embedding), dtype=torch.float32)
            embedding = torch.cat([embedding, padding])
        elif len(embedding) > self.embedding_dim:
            embedding = embedding[:self.embedding_dim]

        # 归一化
        embedding = embedding / (torch.norm(embedding) + 1e-8)

        # 缓存嵌入
        self.event_embeddings[event.event_id] = embedding

        return embedding

    def process_events(self, events, query_event=None) -> EventAttentionResult:
        """使用自注意力处理事件"""
        start_time = time.time()

        # 转换事件为嵌入向量
        event_embeddings = []
        for event in events:
            embedding = self.event_to_embedding(event)
            event_embeddings.append(embedding)

        # 构建输入张量
        if event_embeddings:
            input_tensor = torch.stack(event_embeddings).unsqueeze(0)  # [batch_size=1, seq_len, embedding_dim]
        else:
            return EventAttentionResult(
                attended_events=[],
                attention_weights=torch.tensor([]),
                context_vector=torch.tensor([]),
                processing_time=time.time() - start_time
            )

        # 如果有查询事件,构建查询向量
        if query_event:
            query_embedding = self.event_to_embedding(query_event).unsqueeze(0).unsqueeze(0)  # [1, 1, embedding_dim]
        else:
            query_embedding = input_tensor

        # 使用注意力模型处理
        if hasattr(self.attention_model, 'forward'):
            # PyTorch模型
            try:
                if hasattr(self.attention_model, 'unified_attention'):
                    # 统一注意力机制
                    output, attention_weights = self.attention_model.unified_attention(
                        query_embedding, input_tensor, input_tensor
                    )
                elif hasattr(self.attention_model, 'attention'):
                    # 优化的四头注意力
                    output, attention_weights = self.attention_model.attention(
                        query_embedding, input_tensor, input_tensor
                    )
                else:
                    # 通用注意力模型
                    output, attention_weights = self.attention_model(
                        query_embedding, input_tensor, input_tensor
                    )
            except Exception as e:
                _logger.warning("process_events 执行失败: %s", e)
                # 如果模型调用失败,使用简单的注意力计算
                attention_weights = self._simple_attention(query_embedding, input_tensor)
                output = torch.matmul(attention_weights, input_tensor)
        else:
            # 非PyTorch模型,使用简单的注意力计算
            attention_weights = self._simple_attention(query_embedding, input_tensor)
            output = torch.matmul(attention_weights, input_tensor)

        # 提取上下文向量
        context_vector = output.squeeze(0).mean(dim=0)

        # 按注意力权重排序事件
        if attention_weights.dim() > 2:
            attention_weights = attention_weights.squeeze(0).mean(dim=0)
        sorted_indices = torch.argsort(attention_weights, descending=True)
        attended_events = [events[i.item()] for i in sorted_indices]

        processing_time = time.time() - start_time

        return EventAttentionResult(
            attended_events=attended_events,
            attention_weights=attention_weights,
            context_vector=context_vector,
            processing_time=processing_time
        )

    def _simple_attention(self, query, key) -> torch.Tensor:
        """简单的注意力计算"""
        # 点积注意力
        scores = torch.matmul(query, key.transpose(1, 2))
        attention_weights = torch.softmax(scores, dim=-1)
        return attention_weights

    def clear_cache(self):
        """清除嵌入缓存"""
        self.event_embeddings.clear()

class EventSystemWithAttention(BaseModule):
    """带注意力机制的事件系统"""

    def __init__(self, event_axis, attention_model):
        """初始化带注意力机制的事件系统"""
        self.event_axis = event_axis
        self.attention_integrator = EventAttentionIntegrator(attention_model)

    def get_relevant_events(self, query_event=None, top_k=10) -> List:
        """获取与查询事件相关的事件"""
        # 获取所有事件
        all_events = self.event_axis.historical_events

        # 使用注意力机制处理
        result = self.attention_integrator.process_events(all_events, query_event)

        # 返回前k个相关事件
        return result.attended_events[:top_k]

    def get_events_by_context(self, context_vector, top_k=10) -> List:
        """根据上下文向量获取相关事件"""
        # 获取所有事件
        all_events = self.event_axis.historical_events

        # 计算每个事件与上下文向量的相似度
        similarities = []
        for event in all_events:
            event_embedding = self.attention_integrator.event_to_embedding(event)
            similarity = torch.dot(context_vector, event_embedding).item()
            similarities.append((event, similarity))

        # 按相似度排序
        similarities.sort(key=lambda x: x[1], reverse=True)

        # 返回前k个相关事件
        return [event for event, similarity in similarities[:top_k]]

    def process_event_stream(self, event_stream, window_size=50) -> List[EventAttentionResult]:
        """处理事件流"""
        results = []

        # 滑动窗口处理
        for i in range(0, len(event_stream), window_size):
            window = event_stream[i:i+window_size]
            result = self.attention_integrator.process_events(window)
            results.append(result)

        return results

    def get_event_context(self, event_id) -> torch.Tensor:
        """获取事件的上下文向量"""
        event = self.event_axis.get_event_by_id(event_id)
        if not event:
            return torch.tensor([])

        # 获取相关事件
        relevant_events = self.get_relevant_events(event, top_k=10)

        # 处理相关事件
        result = self.attention_integrator.process_events(relevant_events, event)

        return result.context_vector

    def detect_event_clusters(self, threshold=0.5) -> List[List]:
        """检测事件簇"""
        all_events = self.event_axis.historical_events
        clusters = []
        processed = set()

        for i, event in enumerate(all_events):
            if i in processed:
                continue

            # 获取与当前事件相关的事件
            relevant_events = self.get_relevant_events(event, top_k=20)

            # 构建簇
            cluster = []
            for j, rel_event in enumerate(relevant_events):
                event_idx = next((k for k, e in enumerate(all_events) if e.event_id == rel_event.event_id), -1)
                if event_idx != -1 and event_idx not in processed:
                    cluster.append(rel_event)
                    processed.add(event_idx)

            if len(cluster) > 1:
                clusters.append(cluster)

        return clusters

    def predict_event_trends(self, lookahead=5) -> List[Dict[str, Any]]:
        """预测事件趋势"""
        # 获取最近的事件
        recent_events = sorted(self.event_axis.historical_events, key=lambda e: e.year, reverse=True)[:50]

        # 处理最近事件
        result = self.attention_integrator.process_events(recent_events)

        # 基于上下文向量预测趋势
        trends = []
        context_vector = result.context_vector

        # 生成预测事件
        for i in range(lookahead):
            # 找到与上下文向量最相似的事件
            similar_events = self.get_events_by_context(context_vector, top_k=5)

            if similar_events:
                # 基于最相似的事件生成预测
                base_event = similar_events[0]
                predicted_event = {
                    "year": base_event.year + i + 1,
                    "name": f"Predicted Event {i+1}: {base_event.name}",
                    "description": f"Predicted based on: {base_event.description}",
                    "similarity": torch.dot(context_vector, self.attention_integrator.event_to_embedding(base_event)).item()
                }
                trends.append(predicted_event)

        return trends

# 测试函数
def test_event_attention_integration():
    """测试事件系统与自注意力模块的集成"""
    print("=== 测试事件系统与自注意力模块集成 ===")

    # 导入历史认知时代轴

    # 创建历史认知时代轴
    axis = SpatialTemporalIndex()

    # 导入自注意力模型
    try:
        if UnifiedAttention is None:
            raise ImportError("UnifiedAttention 不可用")
        # 创建自注意力模型
        attention_model = UnifiedAttention(d_model=512, num_heads=4)
        print("使用 UnifiedAttention 模型")
    except ImportError as e:
        _logger.debug("test_event_attention_integration 执行失败: %s", e)
        # 如果没有自注意力模型,使用简单的注意力计算
        class SimpleAttentionIntegration(BaseModule):
            def __call__(self, query, key, value):
                scores = torch.matmul(query, key.transpose(1, 2))
                attention_weights = torch.softmax(scores, dim=-1)
                output = torch.matmul(attention_weights, value)
                return output, attention_weights

        attention_model = SimpleAttentionIntegration()
        print("使用简单注意力模型")

    # 创建带注意力机制的事件系统
    event_system = EventSystemWithAttention(axis, attention_model)

    # 测试获取相关事件
    print("\n测试获取相关事件:")
    if axis.historical_events:
        test_event = axis.historical_events[0]
        relevant_events = event_system.get_relevant_events(test_event, top_k=5)
        print(f"与 '{test_event.name}' 相关的事件:")
        for i, event in enumerate(relevant_events):
            print(f"{i+1}. {event.name} ({event.year})")

    # 测试事件簇检测
    print("\n测试事件簇检测:")
    clusters = event_system.detect_event_clusters()
    print(f"检测到 {len(clusters)} 个事件簇:")
    for i, cluster in enumerate(clusters):
        print(f"簇 {i+1} ({len(cluster)} 个事件):")
        for event in cluster[:3]:  # 只显示前3个事件
            print(f"  - {event.name} ({event.year})")
        if len(cluster) > 3:
            print(f"  ... 等 {len(cluster) - 3} 个事件")

    # 测试事件趋势预测
    print("\n测试事件趋势预测:")
    trends = event_system.predict_event_trends(lookahead=3)
    print("预测的事件趋势:")
    for i, trend in enumerate(trends):
        print(f"{i+1}. {trend['name']} (年份: {trend['year']}, 相似度: {trend['similarity']:.4f})")

    # 测试事件流处理
    print("\n测试事件流处理:")
    if axis.historical_events:
        event_stream = axis.historical_events[:20]
        results = event_system.process_event_stream(event_stream, window_size=10)
        print(f"处理了 {len(results)} 个窗口,平均处理时间: {sum(r.processing_time for r in results) / len(results):.4f}s")

    print("\n=== 测试完成 ===")

if __name__ == "__main__":
    # 添加项目根目录到Python路径
    import os
    import sys
    src_path = os.path.join(os.path.dirname(__file__), '..', '..', '..')

    test_event_attention_integration()
