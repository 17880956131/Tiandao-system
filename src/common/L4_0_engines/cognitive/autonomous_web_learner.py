# -*- coding: utf-8 -*-
"""
P123 自主联网学习服务 - Autonomous Web Learning Service

完整闭环：
1. 知识缺口检测 → 生成查询关键词
2. 系统层联网查询（web_gateway + RealWebFetcher）
3. 模型评估信息价值（InfoValueEstimator）
4. 高价值信息加权训练
5. 低价值信息遗忘
6. 训练后信息增益回填，更新评分

使用方式：
    from common.L4_0_engines.cognitive.autonomous_web_learner import AutonomousWebLearner

    learner = AutonomousWebLearner(model)
    result = learner.learn_topic("深度学习")  # 自主学习一个主题
    print(result)
"""
from __future__ import annotations

import torch
import numpy as np
import logging
import time
from typing import Dict, List, Optional, Any, Tuple

from .info_value_adapter import WholeBrainInfoValueAdapter
from .info_value_estimator import InfoValueScore

logger = logging.getLogger("AutonomousWebLearner")


class AutonomousWebLearner:
    """自主联网学习服务

    把系统层联网、模型价值评估、全脑模型训练接成完整闭环。
    """

    def __init__(self,
                 model,
                 tokenizer=None,
                 learn_threshold: float = 0.35,
                 base_lr: float = 1e-3,
                 device: str = "cpu",
                 max_results_per_query: int = 5,
                 max_train_per_cycle: int = 3,
                 # 学习行为调度配置（非网络限流）
                 enabled: bool = True,
                 min_interval_seconds: int = 60,
                 # 系统侧限流配置（透传给ZeroDepWebFetcher）
                 daily_budget_gb: float = 5.0,
                 max_queries_per_minute: int = 20,
                 max_queries_per_hour: int = 200):
        self.model = model
        self.device = device
        self.max_results_per_query = max_results_per_query
        self.max_train_per_cycle = max_train_per_cycle

        # 学习行为调度（模型侧独有）
        self.enabled = enabled
        self.min_interval_seconds = min_interval_seconds
        self._last_learn_time: float = 0.0

        # 系统侧限流配置（透传，不重复实现）
        self._system_budget_gb = daily_budget_gb
        self._system_max_per_min = max_queries_per_minute
        self._system_max_per_hour = max_queries_per_hour

        # 信息价值评估适配器
        self.adapter = WholeBrainInfoValueAdapter(
            model=model,
            tokenizer=tokenizer,
            learn_threshold=learn_threshold,
            base_lr=base_lr,
            device=device,
        )

        # 联网网关（懒加载）
        self._gateway = None
        self._fetcher = None

        # 学习历史
        self._learned_topics: List[str] = []
        self._cycle_count = 0

        # 统计
        self._stats = {
            'total_queries': 0,
            'total_fetched': 0,
            'total_accepted': 0,
            'total_forgotten': 0,
            'total_trained': 0,
            'avg_score': 0.0,
            'rate_limited': 0,
            'budget_exceeded': 0,
        }

    def _check_learn_schedule(self) -> Tuple[bool, str]:
        """学习行为调度检查（模型侧独有，非网络限流）

        只检查：总开关、学习间隔
        字节级流量预算和QPS由系统侧ZeroDepWebFetcher负责

        Returns:
            (是否允许, 原因)
        """
        now = time.time()

        # 1. 总开关
        if not self.enabled:
            return False, "自主学习已关闭"

        # 2. 学习间隔检查（学习行为调度，不是网络限流）
        if now - self._last_learn_time < self.min_interval_seconds:
            wait = self.min_interval_seconds - (now - self._last_learn_time)
            return False, f"学习间隔不足，还需等待{wait:.0f}秒"

        return True, "允许"

    def _record_learn_time(self):
        """记录一次学习时间"""
        self._last_learn_time = time.time()

    def get_traffic_status(self) -> Dict[str, Any]:
        """获取流量使用状态（查询系统侧ZeroDepWebFetcher）"""
        # 查询系统侧流量状态
        system_status = {}
        if self._fetcher is not None and hasattr(self._fetcher, 'get_traffic_status'):
            system_status = self._fetcher.get_traffic_status()

        return {
            'enabled': self.enabled,
            'min_interval_seconds': self.min_interval_seconds,
            'system_side': system_status,  # 字节级流量由系统侧负责
            'learn_schedule': {
                'last_learn_time': self._last_learn_time,
                'min_interval': self.min_interval_seconds,
            },
        }

    def _init_web_gateway(self) -> bool:
        """初始化联网后端（优先用零依赖必应HTML获取器）"""
        if self._gateway is not None:
            return True

        try:
            # 优先用零依赖网页获取器（国内可直接访问，无需API密钥）
            from common.L4_0_engines.cognitive.zero_dep_web_fetcher import ZeroDepWebFetcher
            self._fetcher = ZeroDepWebFetcher(
                timeout=15,
                max_results=5,
                daily_budget_bytes=int(self._system_budget_gb * 1024**3),
                max_queries_per_minute=self._system_max_per_min,
                max_queries_per_hour=self._system_max_per_hour,
            )
            self._gateway = self._fetcher  # 统一接口
            logger.info("零依赖网页获取器初始化成功（必应HTML）")
            return True
        except Exception as e:
            logger.warning(f"零依赖获取器初始化失败: {e}")

        # 降级：尝试原有web_gateway
        try:
            from common.L3_0_base.models_cognitive.web_fetcher.gateway import WebGateway
            from common.L3_0_base.models_cognitive.web_fetcher.real import RealWebFetcher
            self._gateway = WebGateway.get_instance()
            self._fetcher = RealWebFetcher()
            self._gateway.set_fetch_backend(self._fetcher.fetch)
            logger.info("原有web_gateway初始化成功")
            return True
        except Exception as e:
            logger.warning(f"web_gateway初始化失败: {e}")
            return False

    def search_web(self, query: str) -> List[Dict[str, Any]]:
        """系统层联网查询

        Returns:
            搜索结果列表，每个包含 title, content, url
        """
        # 限流检查
        allowed, reason = self._check_learn_schedule()
        if not allowed:
            logger.warning(f"限流拦截: {reason}")
            return []

        if not self._init_web_gateway():
            logger.warning("联网不可用，返回空结果")
            return []

        try:
            # 记录请求前的流量
            bytes_before = 0
            if hasattr(self._fetcher, '_stats'):
                bytes_before = self._fetcher._stats.get('bytes_received', 0)

            # ZeroDepWebFetcher 直接返回列表
            if hasattr(self._gateway, 'search'):
                items = self._gateway.search(query)
                self._stats['total_queries'] += 1
                self._stats['total_fetched'] += len(items)

                # 记录流量
                if hasattr(self._fetcher, '_stats'):
                    bytes_after = self._fetcher._stats.get('bytes_received', 0)
                    bytes_used = bytes_after - bytes_before
                    self._record_learn_time()

                logger.info(f"查询 '{query}' 返回 {len(items)} 条结果")
                return items

            # 原有web_gateway返回dict
            result = self._gateway.fetch(query)
            self._stats['total_queries'] += 1

            items = []
            if result.get('summary'):
                items.append({
                    'title': query,
                    'content': result['summary'],
                    'url': result.get('urls', [''])[0] if result.get('urls') else '',
                    'source': result.get('source', 'web'),
                    'from_cache': result.get('from_cache', False),
                })

            snippets = result.get('snippets', [])
            for i, snippet in enumerate(snippets[:self.max_results_per_query]):
                if isinstance(snippet, dict):
                    items.append({
                        'title': snippet.get('title', f'{query}_{i}'),
                        'content': snippet.get('text', snippet.get('snippet', '')),
                        'url': snippet.get('url', ''),
                        'source': 'web',
                    })
                elif isinstance(snippet, str):
                    items.append({
                        'title': f'{query}_{i}',
                        'content': snippet,
                        'url': '',
                        'source': 'web',
                    })

            self._stats['total_fetched'] += len(items)
            self._record_request(0)  # web_gateway的流量统计方式不同
            logger.info(f"查询 '{query}' 返回 {len(items)} 条结果")
            return items

        except Exception as e:
            logger.warning(f"联网查询失败: {e}")
            return []

    def evaluate_and_filter(self,
                            items: List[Dict[str, Any]],
                            base_utility: float = 0.6) -> List[InfoValueScore]:
        """模型评估信息价值并筛选

        Args:
            items: 联网获取的信息列表
            base_utility: 基础实用性评分

        Returns:
            按价值降序排列的评分列表
        """
        texts = [item.get('content', item.get('title', '')) for item in items]
        utilities = [base_utility] * len(texts)

        scores = self.adapter.ingest_texts(texts, utilities)

        accepted = sum(1 for s in scores if s.should_learn)
        self._stats['total_accepted'] += accepted
        self._stats['total_forgotten'] += len(scores) - accepted

        return scores

    def train_on_valuable(self,
                          scores: List[InfoValueScore],
                          optimizer: Optional[torch.optim.Optimizer] = None) -> List[Dict[str, Any]]:
        """训练高价值信息

        Args:
            scores: 信息价值评分列表
            optimizer: 优化器（None则自动创建）

        Returns:
            训练结果列表
        """
        if optimizer is None:
            optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)

        results = []
        trained = 0
        for score in scores:
            if not score.should_learn:
                continue
            if trained >= self.max_train_per_cycle:
                break

            result = self.adapter.train_on_score(score, optimizer)
            results.append(result)
            if result.get('status') == 'trained':
                trained += 1

        self._stats['total_trained'] += trained
        return results

    def learn_topic(self,
                    topic: str,
                    optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, Any]:
        """自主学习一个主题（完整闭环）

        Args:
            topic: 学习主题/关键词
            optimizer: 优化器

        Returns:
            学习结果统计
        """
        start_time = time.time()
        self._cycle_count += 1

        logger.info(f"=== 开始自主学习: {topic} ===")

        # 1. 系统层联网查询
        items = self.search_web(topic)
        if not items:
            return {
                'topic': topic,
                'status': 'no_results',
                'message': '联网查询无结果或网络不可用',
                'cycle': self._cycle_count,
            }

        # 2. 模型评估价值
        scores = self.evaluate_and_filter(items)
        accepted = [s for s in scores if s.should_learn]
        forgotten = [s for s in scores if not s.should_learn]

        # 3. 训练高价值信息
        train_results = self.train_on_valuable(scores, optimizer)

        # 4. 更新统计
        if scores:
            avg_score = np.mean([s.total_score for s in scores])
            self._stats['avg_score'] = (
                0.9 * self._stats['avg_score'] + 0.1 * avg_score
            )

        # 5. 记录学习历史
        self._learned_topics.append(topic)

        elapsed = time.time() - start_time

        result = {
            'topic': topic,
            'status': 'completed',
            'cycle': self._cycle_count,
            'elapsed_seconds': round(elapsed, 2),
            'fetched': len(items),
            'accepted': len(accepted),
            'forgotten': len(forgotten),
            'trained': len([r for r in train_results if r.get('status') == 'trained']),
            'avg_score': round(float(np.mean([s.total_score for s in scores])), 3) if scores else 0,
            'top_valuable': [
                {'score': round(s.total_score, 3), 'text': s.text[:50]}
                for s in scores[:3]
            ],
            'train_losses': [r.get('loss', 0) for r in train_results if r.get('status') == 'trained'],
        }

        logger.info(
            f"学习完成: 获取{result['fetched']}条, "
            f"接受{result['accepted']}条, 遗忘{result['forgotten']}条, "
            f"训练{result['trained']}条, 耗时{elapsed:.1f}s"
        )

        return result

    def detect_knowledge_gaps(self, top_n: int = 5) -> List[str]:
        """检测知识缺口，驱动主动探索

        基于：
        1. 高预测误差的领域
        2. 低频出现的概念
        3. 已学习主题的相关延伸
        """
        # 简化实现：从已学习主题生成延伸查询
        if not self._learned_topics:
            return ['人工智能', '机器学习', '深度学习']

        # 基于最近学习的主题生成延伸
        recent = self._learned_topics[-3:]
        extensions = []
        for topic in recent:
            extensions.append(f'{topic} 原理')
            extensions.append(f'{topic} 应用')
            extensions.append(f'{topic} 最新进展')

        return extensions[:top_n]

    def autonomous_cycle(self,
                         optimizer: Optional[torch.optim.Optimizer] = None,
                         max_topics: int = 3) -> List[Dict[str, Any]]:
        """执行一次完整的自主学习循环

        1. 检测知识缺口
        2. 对每个缺口主题执行learn_topic
        3. 返回所有结果
        """
        gaps = self.detect_knowledge_gaps(max_topics)
        results = []

        for topic in gaps[:max_topics]:
            result = self.learn_topic(topic, optimizer)
            results.append(result)

        return results

    def get_stats(self) -> Dict[str, Any]:
        """获取学习服务统计"""
        return {
            **self._stats,
            'cycle_count': self._cycle_count,
            'learned_topics': self._learned_topics[-10:],
            'adapter_stats': self.adapter.get_stats(),
        }
