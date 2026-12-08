# -*- coding: utf-8 -*-
"""
教师意识注入器 — 配置驱动，委托 UnifiedPipelineEngine 执行

不硬编码管道步骤。教师查询→语义脉冲编码→脑液微循环→矩阵演化→
Hilbert态矢→意识涌现→变化度量，全部由 configs/model/cognitive/cognitive_matrix_assembly.yaml
§information_flow.teacher_injection 中的配置驱动。

金字塔位置: L2 工具层 — 教师适配器（查询Ollama） + 管道引擎（配置驱动执行）
"""

from __future__ import annotations

import logging
import time
import threading
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
import numpy as np

from common.L3_0_base import BaseModule

logger = logging.getLogger("TeacherConsciousnessInjector")


@dataclass
class InjectionResultConsciousnessInjector:
    topic: str
    efficacy: float = 0.0
    efficacy_level: str = "neutral"
    spike_count: int = 0
    delta_phi: float = 0.0
    delta_coherence: float = 0.0
    delta_awakening: float = 0.0
    elapsed_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class SessionReport:
    topic_count: int = 0
    total_efficacy: float = 0.0
    positive_count: int = 0
    neutral_count: int = 0
    negative_count: int = 0
    best_topic: str = ""
    best_efficacy: float = -999.0
    results: List[InjectionResultConsciousnessInjector] = field(default_factory=list)

    @property
    def avg_efficacy(self) -> float:
        return self.total_efficacy / max(1, self.topic_count)


class TeacherConsciousnessInjector(BaseModule):
    """
    教师意识注入器（配置驱动版本）

    不硬编码管道步骤。注入流程由 cognitive_matrix_assembly.yaml
    §information_flow.teacher_injection 配置驱动，委托 UnifiedPipelineEngine 执行。

    职责：
      1. 查询教师模型（Ollama API）
      2. 将语义嵌入作为 input_data 传入 UnifiedPipelineEngine
      3. 管道引擎按配置中的7个阶段依次执行
      4. 收集意识变化度量作为教学反馈
    """

    _tiandao_meta = {
        "name": "teacher_consciousness_injector",
        "brain_region": "prefrontal_cortex",
        "brain_function": "前额叶 — 教师意识注入编排（配置驱动）",
        "capabilities": ["teacher_orchestration", "consciousness_injection",
                         "teaching_feedback", "pipeline_delegation"],
        "call_site": "output_post",
        "call_method": "inject_topic",
        "call_interval": 1,
        "priority": 90,
        "pyramid_direction": "down",
        "target_system": "consciousness_system",
        "trainable": False,
        "auto_wire": ["bind_spike_encoder:semantic_spike_encoder",
                      "bind_metrics:consciousness_change_metrics"],
    }

    def __init__(self,
                 pipeline_engine=None,
                 config_path: str = "configs/model/cognitive/cognitive_matrix_assembly.yaml"):
        super().__init__(name="TeacherConsciousnessInjector")

        # 外部组件（依赖注入，不硬编码创建）
        self._teacher_adapter = None
        self._spike_encoder = None
        self._metrics = None
        self._brain_fluid = None
        self._hilbert_space = None

        # 管道引擎（配置驱动，不硬编码步骤）
        self._pipeline = pipeline_engine
        self._config_path = config_path
        self._injection_config: Dict[str, Any] = {}

        # 统计
        self._inject_count: int = 0

    # ── 依赖注入（不硬编码组件创建） ──

    def bind_spike_encoder(self, encoder):
        """注入语义脉冲编码器（由外部组装器调用）"""
        self._spike_encoder = encoder

    def bind_metrics(self, metrics):
        """注入意识变化度量器（由外部组装器调用）"""
        self._metrics = metrics

    def bind_brain_fluid(self, brain_fluid):
        """注入脑液编排器"""
        self._brain_fluid = brain_fluid

    def bind_hilbert_space(self, hilbert_space):
        """注入希尔伯特意识空间"""
        self._hilbert_space = hilbert_space

    def set_teacher(self, teacher_adapter, model_name: str = ""):
        """注入教师适配器"""
        self._teacher_adapter = teacher_adapter

    def set_pipeline_engine(self, engine):
        """注入管道引擎"""
        self._pipeline = engine

    # ── 配置驱动注入 ──

    def _get_pipeline(self):
        """惰性获取管道引擎并加载 teacher_injection 配置"""
        if self._pipeline is None:
            from common.L4_0_engines.pipelines.unified_pipeline_engine import (
                UnifiedPipelineEngine
            )
            config_path = self._config_path
            # P327 路由优先：默认装配路径优先经配置路由解析，失败回退 L8 旧路径
            if config_path == "configs/model/cognitive/cognitive_matrix_assembly.yaml":
                try:
                    from common.L3_0_base.config.config_router import get_config_path
                    routed = get_config_path("cognitive_matrix_assembly", required=False)
                    if routed:
                        config_path = routed
                except Exception as e:
                    logger.warning("_get_pipeline 操作失败: %s", e)
            self._pipeline = UnifiedPipelineEngine(config_path=config_path)
            # 加载 teacher_injection 配置段
            try:
                import yaml
                with open(config_path, "r", encoding="utf-8") as f:
                    config = yaml.safe_load(f) or {}
                info_flow = config.get("information_flow", {})
                self._injection_config = info_flow.get("teacher_injection", {})
                logger.debug("加载 teacher_injection 配置: %d 阶段",
                             len(self._injection_config.get("stages", [])))
            except Exception as e:
                logger.warning("_get_pipeline 操作失败: %s", e)
        return self._pipeline

    def _ensure_deps(self):
        """惰性确保依赖（不硬编码创建，尝试从已绑定的组件获取）"""
        # 不自动创建 — 全部由外部注入
        if self._pipeline is None:
            self._get_pipeline()

    # ── 单主题注入（配置驱动） ──

    def inject_topic(self, topic: str) -> InjectionResultConsciousnessInjector:
        """
        对单个主题执行注入（配置驱动，委托给 UnifiedPipelineEngine）

        pipeline 会根据 teacher_injection 配置中的7个阶段依次执行。
        阶段间通过 pipeline._hooks 注入具体组件调用。
        """
        t0 = time.time()
        self._ensure_deps()

        # 1. 教师查询（不在管道引擎中，因为它是外部IO）
        sem_dict = self._query_teacher(topic)
        if sem_dict is None:
            return InjectionResultConsciousnessInjector(topic=topic)

        # 2. 教学前快照
        self._metrics.snapshot_before() if self._metrics else None

        # 3. 构建 input_data 传给管道引擎
        #    管道引擎按 teacher_injection 配置驱动各阶段
        input_data = {
            "topic": topic,
            "semantic_embedding": sem_dict.get("embedding"),
            "concepts": sem_dict.get("concepts", [topic]),
            "confidence": sem_dict.get("confidence", 1.0),
            "_spike_encoder": self._spike_encoder,
            "_brain_fluid": self._brain_fluid,
            "_hilbert_space": self._hilbert_space,
        }

        # 4. 配置驱动：管道引擎执行 teacher_injection 流程
        #    通过钩子注入具体组件（不硬编码调用顺序）
        engine = self._get_pipeline()
        engine.set_mode("runtime")

        # 注册管道钩子（组件调用委托给钩子，不硬编码步骤）
        if self._spike_encoder:
            engine.set_hook("encode_semantic_spike",
                            lambda state: self._execute_semantic_spike(state))
        if self._brain_fluid:
            engine.set_hook("brain_fluid_tick",
                            lambda state: self._execute_brain_fluid(state))
        if self._hilbert_space:
            engine.set_hook("hilbert_evolve",
                            lambda state: self._execute_hilbert(state))

        # 管道引擎执行配置中的阶段
        context = {
            "topic": topic,
            "teacher_confidence": sem_dict.get("confidence", 1.0),
        }
        stage_results = engine.run(input_data, context)

        # 5. 教学后快照 + 变化量计算
        delta_phi = delta_coherence = delta_awakening = 0.0
        efficacy = 0.0
        efficacy_level = "neutral"
        if self._metrics:
            self._metrics.snapshot_after()
            delta = self._metrics.compute_delta()
            efficacy = delta.teaching_efficacy
            efficacy_level = delta.efficacy_level
            delta_phi = delta.delta_phi
            delta_coherence = delta.delta_coherence
            delta_awakening = delta.delta_awakening

        # 6. 收集结果
        spike_count = stage_results.get("spike_count", 0)

        self._inject_count += 1
        result = InjectionResultConsciousnessInjector(
            topic=topic,
            efficacy=efficacy,
            efficacy_level=efficacy_level,
            spike_count=spike_count,
            delta_phi=delta_phi,
            delta_coherence=delta_coherence,
            delta_awakening=delta_awakening,
            elapsed_ms=(time.time() - t0) * 1000,
        )

        logger.info(
            "注入 #%d [%s]: 效果=%.4f [%s] (%.0fms)",
            self._inject_count, topic, efficacy, efficacy_level, result.elapsed_ms
        )
        return result

    # ── 管道钩子实现（每个钩子调用一个共享层组件，不硬编码步骤顺序） ──

    def _execute_semantic_spike(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """语义脉冲编码钩子"""
        sem_embed = state.get("semantic_embedding")
        if sem_embed is None or self._spike_encoder is None:
            return {}
        spikes, rates = self._spike_encoder.encode(sem_embed)
        state["spikes"] = spikes
        state["firing_rates"] = rates
        return {"spike_count": int(spikes.sum()), "firing_rate_mean": float(rates.mean())}

    def _execute_brain_fluid(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """脑液微循环钩子"""
        spikes = state.get("spikes")
        if spikes is None or self._brain_fluid is None:
            return {}
        try:
            result = self._brain_fluid.tick(spikes)
            state["brain_fluid_result"] = result
            return {"liquid_v_mean": float(result.get("liquid_v_mean", 0.0))}
        except Exception as e:
            logger.debug("脑液tick失败: %s", e)
            return {}

    def _execute_hilbert(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """希尔伯特演化钩子"""
        if self._hilbert_space is None:
            return {}
        try:
            matrix_state = state.get("matrix_state")
            if matrix_state is not None:
                import torch
                t = torch.tensor(matrix_state, dtype=torch.float64)
                _ = self._hilbert_space.forward(t)
            return {"hilbert_evolved": True}
        except Exception as e:
            logger.debug("Hilbert演化失败: %s", e)
            return {}

    # ── 批量教学会话 ──

    def run_session(self, topics: List[str]) -> SessionReport:
        """运行批量教学会话（配置驱动，每个主题调用inject_topic）"""
        report = SessionReport()
        for topic in topics:
            result = self.inject_topic(topic)
            report.results.append(result)
            report.topic_count += 1
            report.total_efficacy += result.efficacy
            if result.efficacy_level == "positive":
                report.positive_count += 1
            elif result.efficacy_level == "negative":
                report.negative_count += 1
            else:
                report.neutral_count += 1
            if result.efficacy > report.best_efficacy:
                report.best_efficacy = result.efficacy
                report.best_topic = topic
        logger.info("会话: %d主题 avg=%.4f +%d -%d =%d",
                     report.topic_count, report.avg_efficacy,
                     report.positive_count, report.negative_count, report.neutral_count)
        return report

    # ── 查询教师 ──

    def _query_teacher(self, topic: str) -> Optional[Dict[str, Any]]:
        if self._teacher_adapter is not None:
            try:
                response = self._teacher_adapter.generate(f"请解释：{topic}")
                embedding = None
                if hasattr(self._teacher_adapter, 'generate_embedding'):
                    embedding = self._teacher_adapter.generate_embedding(topic)
                return {
                    "response": response,
                    "embedding": np.array(embedding, dtype=np.float32) if embedding else None,
                    "concepts": [topic],
                    "confidence": 1.0,
                }
            except Exception as e:
                logger.debug("教师查询失败: %s", e)
        # 伪教师回退
        np.random.seed(hash(topic) % (2**31))
        emb = np.random.randn(768).astype(np.float32) * 0.05
        emb[hash(topic) % 768] = 1.0
        return {"response": f"[伪] {topic}", "embedding": emb, "concepts": [topic], "confidence": 0.3}

    def get_stats(self) -> Dict[str, Any]:
        return {"inject_count": self._inject_count}


def create_teacher_consciousness_injector(
    brain_fluid=None, hilbert_space=None
) -> TeacherConsciousnessInjector:
    return TeacherConsciousnessInjector()
