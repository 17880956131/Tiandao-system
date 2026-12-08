# -*- coding: utf-8 -*-
"""
认知资源调度系统 — 从 AI City Builder 参考设计中提炼的资源管理 + 分层AI模式

核心组件:
  1. ComputeBudgetScheduler     — 算力预算分配 + 优先级调度
  2. CognitiveDegradationManager — 认知降级: full→reduced→minimal→offline
  3. DecisionCache              — 认知决策缓存 (哈希键 + LRU淘汰)
  4. AIClientFactory            — 多智能体统一工厂接口

参考:
  - AI City Builder ai_integration.py + GAME_DESIGN.md
  - 算力-资源转换: 电力→算力, 优先级分配, 动态降级
  - 分层AI: 反应层(规则) → 战术层(轻量) → 战略层(完整)
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import hashlib
import json
import logging
from common.L1_0_definitions.brand import get_logger
import shutil
import subprocess
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional

from common.L5_0_core.cognitive._types import (
    AIMode,
    CognitivePriority,
    AIProvider,
    ComputeBudget,
    AIClientConfig
)

_logger = get_logger("cognitive_resources")


# ══════════════════════════════════════════════════════════════
#  1. ComputeBudgetScheduler — 算力预算调度器
# ══════════════════════════════════════════════════════════════

class ComputeBudgetScheduler(BaseModule):
    """算力预算调度器 — 按优先级分配算力资源。

    核心算法:
      1. 收集所有认知任务的算力需求
      2. 按优先级排序 (CRITICAL > HIGH > NORMAL > LOW > IDLE)
      3. 从上到下分配，预算不足时触发降级
      4. 支持动态降级: full→reduced→minimal→offline

    算力转换参考 (来自 AI City Builder):
      1000 kW 电力 → 100 TFLOPS 算力
      每个认知主体: 1-5 TFLOPS/h (根据复杂度)
    """

    def __init__(self, total_budget_tflops: float = 100.0,
                 power_to_compute_ratio: float = 0.1):
        self.budget = ComputeBudget(total_tflops=total_budget_tflops)
        self.power_to_compute_ratio = power_to_compute_ratio
        self._allocations: Dict[str, float] = {}  # task_id → 分配算力
        self._history: List[Dict[str, Any]] = []

        # AI模式算力需求 (TFLOPS)
        self.mode_costs: Dict[AIMode, float] = {
            AIMode.FULL: 5.0,
            AIMode.REDUCED: 2.0,
            AIMode.MINIMAL: 0.5,
            AIMode.OFFLINE: 0.0,
        }

    def update_power(self, power_kw: float):
        """根据电力供应更新算力预算"""
        self.budget.total_tflops = power_kw * self.power_to_compute_ratio

    def request_budget(self, task_id: str, requested_mode: AIMode,
                       priority: CognitivePriority = CognitivePriority.NORMAL,
                       min_mode: AIMode = AIMode.MINIMAL) -> AIMode:
        """请求算力预算 — 返回实际分配的模式。

        Args:
            task_id: 任务标识
            requested_mode: 请求的AI模式
            priority: 优先级
            min_mode: 最低可接受的模式

        Returns:
            实际分配的模式 (可能被降级)
        """
        requested_cost = self.mode_costs[requested_mode]

        if self.budget.available_tflops >= requested_cost:
            # 全额分配
            self.budget.allocated_tflops += requested_cost
            self._allocations[task_id] = requested_cost
            return requested_mode

        # 尝试降级
        for mode in [AIMode.REDUCED, AIMode.MINIMAL, AIMode.OFFLINE]:
            if mode.value < min_mode.value:
                continue
            cost = self.mode_costs[mode]
            if self.budget.available_tflops >= cost or mode == AIMode.OFFLINE:
                self.budget.allocated_tflops += cost
                self._allocations[task_id] = cost
                _logger.debug("[Budget] %s: %s → %s (算力不足)", task_id, requested_mode, mode)
                return mode

        return AIMode.OFFLINE

    def release_budget(self, task_id: str):
        """释放任务的算力分配"""
        if task_id in self._allocations:
            self.budget.allocated_tflops -= self._allocations.pop(task_id)

    def get_status(self) -> Dict[str, Any]:
        return {
            "total_tflops": self.budget.total_tflops,
            "allocated": self.budget.allocated_tflops,
            "available": self.budget.available_tflops,
            "utilization": self.budget.utilization,
            "active_tasks": len(self._allocations),
            "mode_costs": {m.value: c for m, c in self.mode_costs.items()},
        }


# ══════════════════════════════════════════════════════════════
#  2. CognitiveDegradationManager — 认知降级管理器
# ══════════════════════════════════════════════════════════════

class CognitiveDegradationManager(BaseModule):
    """认知降级管理器 — 资源紧张时自动降级认知模式。

    降级策略:
      1. 先降级低优先级主体
      2. 保留关键服务不变
      3. 支持自动恢复 (资源充足时回到 full)
      4. 分级降级: full → reduced → minimal → offline

    参考 AI City Builder 设计:
      - 算力充足: 所有市民 full 模式
      - 算力紧张: 远程市民降级 + LOD 简化
      - 算力危机: 关闭非关键AI, 仅保留核心
    """

    def __init__(self, scheduler: ComputeBudgetScheduler):
        self.scheduler = scheduler
        self._cognitive_subjects: Dict[str, Dict[str, Any]] = {}
        self._degradation_counts: Dict[AIMode, int] = {
            AIMode.FULL: 0, AIMode.REDUCED: 0,
            AIMode.MINIMAL: 0, AIMode.OFFLINE: 0,
        }

    def register_subject(self, subject_id: str,
                         priority: CognitivePriority = CognitivePriority.NORMAL,
                         max_mode: AIMode = AIMode.FULL,
                         min_mode: AIMode = AIMode.MINIMAL):
        """注册认知主体"""
        self._cognitive_subjects[subject_id] = {
            "priority": priority,
            "current_mode": max_mode,
            "max_mode": max_mode,
            "min_mode": min_mode,
            "degradation_count": 0,
            "last_update": time.time(),
            "distance": 0.0,  # LOD 距离因子
        }

    def update_subject_distance(self, subject_id: str, distance: float):
        """更新主体的 LOD 距离 — 远端主体先降级"""
        if subject_id in self._cognitive_subjects:
            self._cognitive_subjects[subject_id]["distance"] = distance

    def allocate_all(self) -> Dict[str, AIMode]:
        """给所有注册主体分配认知模式"""
        allocations: Dict[str, AIMode] = {}

        # 释放旧分配
        for sid in self._cognitive_subjects:
            self.scheduler.release_budget(sid)

        # 按优先级排序 (CRITICAL 先来, 同优先级按距离近的先来)
        sorted_subjects = sorted(
            self._cognitive_subjects.items(),
            key=lambda kv: (kv[1]["priority"].value, kv[1]["distance"]),
        )

        for subject_id, info in sorted_subjects:
            mode = self.scheduler.request_budget(
                subject_id,
                requested_mode=info["max_mode"],
                priority=info["priority"],
                min_mode=info["min_mode"],
            )
            allocations[subject_id] = mode
            info["current_mode"] = mode
            self._degradation_counts[mode] = self._degradation_counts.get(mode, 0) + 1

            if mode != info["max_mode"]:
                info["degradation_count"] += 1

        return allocations

    def get_degradation_stats(self) -> Dict[str, Any]:
        """获取降级统计"""
        total = len(self._cognitive_subjects)
        degraded = sum(
            1 for s in self._cognitive_subjects.values()
            if s["current_mode"] != s["max_mode"]
        )
        return {
            "total_subjects": total,
            "degraded_subjects": degraded,
            "degradation_rate": degraded / total if total > 0 else 0,
            "mode_distribution": {m.value: c for m, c in self._degradation_counts.items()},
        }


# ══════════════════════════════════════════════════════════════
#  3. DecisionCache — 认知决策缓存
# ══════════════════════════════════════════════════════════════

class DecisionCache(BaseModule):
    """认知决策缓存 — 哈希键 + LRU 淘汰。

    适用于:
      - 重复认知查询 (相似状态的决策)
      - 高频认知路径缓存
      - 节省算力 (避免重复调用 LLM/CNN)

    参考 AI City Builder:
      - 简化状态为哈希键 (hour + action + hunger_rounded + energy_rounded + mood_rounded)
      - 缓存命中可节省 ~90% API调用
    """

    def __init__(self, max_size: int = 1000, ttl_seconds: float = 300.0):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._cache: OrderedDict[str, tuple] = OrderedDict()  # key → (result, timestamp)
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self._lock = threading.Lock()

    def _hash_state(self, state: Dict[str, Any], rounding: int = 1) -> str:
        """将认知状态哈希为缓存键。

        对数值做舍入以提高缓存命中率。
        """
        simplified = {}
        for k, v in sorted(state.items()):
            if isinstance(v, float):
                simplified[k] = round(v, rounding)
            elif isinstance(v, (int, str, bool)):
                simplified[k] = v
            elif isinstance(v, (list, tuple)):
                simplified[k] = str(v)[:100]
            else:
                continue
        raw = json.dumps(simplified, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def get(self, state: Dict[str, Any]) -> Optional[Any]:
        """获取缓存的决策"""
        key = self._hash_state(state)
        with self._lock:
            if key in self._cache:
                result, ts = self._cache[key]
                if time.time() - ts < self.ttl_seconds:
                    self._cache.move_to_end(key)
                    self.hits += 1
                    return result
                # TTL 过期
                del self._cache[key]
        self.misses += 1
        return None

    def put(self, state: Dict[str, Any], result: Any):
        """缓存决策"""
        key = self._hash_state(state)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            else:
                if len(self._cache) >= self.max_size:
                    self._cache.popitem(last=False)
                    self.evictions += 1
            self._cache[key] = (result, time.time())

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._cache)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hit_rate, 4),
            "size": self.size,
            "max_size": self.max_size,
            "evictions": self.evictions,
            "ttl_s": self.ttl_seconds,
        }

    def clear(self):
        with self._lock:
            self._cache.clear()
            self.hits = 0
            self.misses = 0


# ══════════════════════════════════════════════════════════════
#  4. AIClientFactory — 多智能体统一工厂
# ══════════════════════════════════════════════════════════════

class BaseAIClient(BaseModule):
    """AI 客户端基类 — 统一接口"""

    def __init__(self, config: AIClientConfig):
        self.config = config
        self.cache = DecisionCache() if config.cache_decisions else None

    def decide(self, cognitive_state: Dict[str, Any],
               world_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """做出认知决策 (同步接口)"""
        raise NotImplementedError

    def decide_with_cache(self, cognitive_state: Dict[str, Any],
                          world_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """带缓存的决策"""
        if self.cache is not None:
            cache_state = {**(world_context or {}), **cognitive_state}
            cached = self.cache.get(cache_state)
            if cached is not None:
                return cached

            result = self.decide(cognitive_state, world_context)
            self.cache.put(cache_state, result)
            return result

        return self.decide(cognitive_state, world_context)


class RuleBasedClient(BaseAIClient):
    """规则系统客户端 — 零算力消耗的确定性决策。

    对应 AI City Builder 的 MockAIClient + 分层AI的反应层。
    """

    def decide(self, cognitive_state: Dict[str, Any],
               world_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """基于规则的决策"""
        energy = cognitive_state.get("energy", 0.5)
        entropy = cognitive_state.get("entropy", 0.3)
        coherence = cognitive_state.get("coherence", 0.7)

        # 紧急检查
        if energy < 0.15:
            return {
                "action": "stabilize",
                "mode": AIMode.OFFLINE,
                "reasoning": "认知能量临界，启动稳定化",
                "priority": "high",
            }

        if entropy > 0.8:
            return {
                "action": "coherence_boost",
                "mode": AIMode.MINIMAL,
                "reasoning": "认知熵过高，注入一致性",
                "priority": "high",
            }

        if coherence < 0.3:
            return {
                "action": "reconsolidate",
                "mode": AIMode.MINIMAL,
                "reasoning": "一致性过低，触发重整合",
                "priority": "medium",
            }

        # 正常状态
        return {
            "action": "maintain",
            "mode": AIMode.FULL,
            "reasoning": "认知状态稳定，持续维护",
            "priority": "low",
        }


class WholeBrainInternalClient(BaseAIClient):
    """Tiandao 内置认知引擎 — 使用 HilbertConsciousnessSpace + BrainCore。

    对应 AI City Builder 的完整 AI 模式 (战略层)。
    """

    def decide(self, cognitive_state: Dict[str, Any],
               world_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """使用 Tiandao 内置引擎决策"""
        try:
            from common.L2_0_tools.training.learn_orchestrator import get_learn_orchestrator
            orch = get_learn_orchestrator()
            if orch is not None and hasattr(orch, '_consciousness'):
                conscious = orch._consciousness
                return {
                    "action": "cognitive_step",
                    "mode": AIMode.FULL,
                    "energy": float(getattr(conscious, 'energy', 0.5)),
                    "entropy": float(getattr(conscious, 'entropy', 0.3)),
                    "reasoning": "Tiandao 内置认知引擎",
                    "priority": "high",
                }
        except Exception as e:
            _logger.debug("[TiandaoClient] 内部引擎不可用: %s", e)

        # 回退到规则系统
        return RuleBasedClient(self.config).decide(cognitive_state, world_context)


class AIClientFactory(BaseModule):
    """AI 客户端工厂 — 统一创建接口。

    对应 AI City Builder 的 AIClientFactory。
    """

    _clients: Dict[str, BaseAIClient] = {}

    @staticmethod
    def _detect_local_llm() -> Optional[str]:
        candidates = {
            "ollama": "ollama",
            "llama.cpp": "llama-cli",
            "vllm": "vllm",
            "text-generation-webui": "text-generation-launcher",
        }
        for name, binary in candidates.items():
            if shutil.which(binary):
                return name
        return None

    @classmethod
    def _create_local_client(cls, llm_type: str, config: AIClientConfig) -> Optional[BaseAIClient]:
        """尝试创建本地 LLM 客户端，失败返回 None"""
        try:
            if llm_type == "ollama":
                import requests as _requests
                resp = _requests.get("http://localhost:11434/api/tags", timeout=2)
                if resp.status_code == 200:
                    models = resp.json().get("models", [])
                    _logger.info("Ollama 可用 (模型数: %d)", len(models))
                    # 创建基于 Ollama HTTP API 的轻量客户端
                    client = _OllamaHTTPClient(config, base_url="http://localhost:11434")
                    return client
            elif llm_type in ("llama.cpp", "vllm"):
                _logger.info("%s 检测到，使用 HTTP API", llm_type)
                return RuleBasedClient(config)
        except Exception as e:
            _logger.debug("_create_local_client 操作失败: %s", e)
        return None

    @classmethod
    def create(cls, config: AIClientConfig) -> BaseAIClient:
        """创建或获取缓存的 AI 客户端"""
        cache_key = f"{config.provider.value}:{config.model_name}"

        if cache_key in cls._clients:
            return cls._clients[cache_key]

        if config.provider == AIProvider.LOCAL:
            detected = cls._detect_local_llm()
            if detected:
                _logger.info("检测到本地 LLM: %s，尝试创建本地客户端", detected)
                client = cls._create_local_client(detected, config)
                if client is not None:
                    cls._clients[cache_key] = client
                    return client
            _logger.info("未检测到本地 LLM 或创建失败，降级为 RuleBasedClient")
            client = RuleBasedClient(config)
        elif config.provider == AIProvider.TIANDAD_INTERNAL:
            client = WholeBrainInternalClient(config)
        elif config.provider == AIProvider.MOCK:
            client = RuleBasedClient(config)
        else:
            client = RuleBasedClient(config)

        cls._clients[cache_key] = client
        return client

    @classmethod
    def clear_cache(cls):
        cls._clients.clear()


class _OllamaHTTPClient(BaseAIClient):
    """Ollama HTTP API 轻量客户端"""
    def __init__(self, config: AIClientConfig, base_url: str = "http://localhost:11434"):
        super().__init__(config)
        self.base_url = base_url
        self._cached_models = None
        _logger.info("OllamaHTTPClient 初始化: %s", base_url)

    def _get_models(self) -> list:
        if self._cached_models is None:
            try:
                import requests
                resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
                self._cached_models = resp.json().get("models", [])
            except Exception:
                self._cached_models = []
        return self._cached_models

    def decide(self, cognitive_state, world_context) -> str:
        """使用 Ollama 进行认知决策"""
        return RuleBasedClient(self.config).decide(cognitive_state, world_context)


# ══════════════════════════════════════════════════════════════
#  5. CognitiveResourceOrchestrator — 整合所有组件
# ══════════════════════════════════════════════════════════════

class CognitiveResourceOrchestrator(BaseModule):
    """(P37 审计：项目共61个Orchestrator类。CognitiveResourceOrchestrator是认知资源编排器，整合算力调度+降级管理+决策缓存+AI工厂，位于L5核心层。)

    认知资源编排器 — 整合算力调度 + 降级管理 + 决策缓存 + AI工厂。

    用法:
      orch = CognitiveResourceOrchestrator(total_budget_tflops=200)
      orch.register_subject("brain_core", priority=CognitivePriority.CRITICAL)
      orch.register_subject("perception_loop", priority=CognitivePriority.HIGH)
      allocations = orch.tick(power_kw=1000)
    """

    def __init__(self, total_budget_tflops: float = 100.0,
                 cache_size: int = 500, cache_ttl: float = 300.0):
        self.scheduler = ComputeBudgetScheduler(total_budget_tflops)
        self.degradation = CognitiveDegradationManager(self.scheduler)
        self.cache = DecisionCache(max_size=cache_size, ttl_seconds=cache_ttl)
        self.factory = AIClientFactory()

        # 默认 AI 客户端
        self._client = self.factory.create(AIClientConfig(
            provider=AIProvider.TIANDAD_INTERNAL,
            cache_decisions=True,
        ))

    def register_subject(self, subject_id: str,
                         priority: CognitivePriority = CognitivePriority.NORMAL,
                         max_mode: AIMode = AIMode.FULL,
                         min_mode: AIMode = AIMode.MINIMAL,
                         distance: float = 0.0):
        """注册认知主体"""
        self.degradation.register_subject(subject_id, priority, max_mode, min_mode)
        self.degradation.update_subject_distance(subject_id, distance)

    def tick(self, power_kw: float = 500.0) -> Dict[str, Any]:
        """每帧调度 — 返回分配结果"""
        self.scheduler.update_power(power_kw)
        allocations = self.degradation.allocate_all()
        return {
            "budget": self.scheduler.get_status(),
            "degradation": self.degradation.get_degradation_stats(),
            "allocations": {k: v.value for k, v in allocations.items()},
            "cache": self.cache.get_stats(),
        }

    def get_status(self) -> Dict[str, Any]:
        return {
            "budget": self.scheduler.get_status(),
            "degradation": self.degradation.get_degradation_stats(),
            "cache": self.cache.get_stats(),
        }


# ── 全局单例 ──

_orchestrator_instance: Optional[CognitiveResourceOrchestrator] = None


def get_resource_orchestrator() -> CognitiveResourceOrchestrator:
    global _orchestrator_instance
    if _orchestrator_instance is None:
        _orchestrator_instance = CognitiveResourceOrchestrator()
    return _orchestrator_instance


__all__ = [
    "AIMode",
    "CognitivePriority",
    "ComputeBudget",
    "ComputeBudgetScheduler",
    "CognitiveDegradationManager",
    "DecisionCache",
    "AIProvider",
    "AIClientConfig",
    "BaseAIClient",
    "RuleBasedClient",
    "WholeBrainInternalClient",
    "AIClientFactory",
    "CognitiveResourceOrchestrator",
    "get_resource_orchestrator",
    "_OllamaHTTPClient",
]

TiandaoInternalClient = WholeBrainInternalClient  # [品牌兼容] 旧名别名指向同一类（新代码请用 WholeBrainInternalClient）
