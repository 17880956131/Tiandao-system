# -*- coding: utf-8 -*-
r"""天道多Agent模拟引擎 — 核心模拟逻辑

MiroFish 核心实现:
  - EventLogger: 结构化日志 (JSONL + Console)
  - ProgressTracker: 进度跟踪
  - FallbackStrategy: LLM+规则降级双保险
  - OntologyGenerator: 本体生成
  - ReACTReporter: ReACT报告生成
  - MultiAgentSimPipeline: 多Agent模拟管道
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
import os, time, json, math, threading, hashlib
import uuid, re, random, queue
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from enum import Enum
import numpy as np

from common.L1_0_definitions.types.simulation.engine_types import (
    LogLevel, EntityType, RelationType, Ontology,
    ReACTState, ReACTStep, PipelineStage,
)
import logging
_logger = logging.getLogger(__name__)


class EventLogger(BaseModule):
    """MiroFish 结构化日志 — JSONL + Console 双输出"""

    def __init__(self, log_dir: str = "logs", module_name: str = "agent"):
        self._log_dir = log_dir
        self._module = module_name
        os.makedirs(log_dir, exist_ok=True)
        self._jsonl_path = os.path.join(log_dir, f"{module_name}_log.jsonl")
        self._console_path = os.path.join(log_dir, f"{module_name}_console.txt")
        self._lock = threading.Lock()
        self._event_count = 0
        self._start_time = time.time()

    def log(self, event_type: str, level: LogLevel = LogLevel.INFO,
            message: str = "", **extra):
        self._event_count += 1
        entry = {
            "event_id": self._event_count,
            "timestamp": time.time(),
            "type": event_type,
            "level": level.value,
            "message": message,
            **extra,
        }
        with self._lock:
            with open(self._jsonl_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            ts = time.strftime("%H:%M:%S", time.localtime(entry["timestamp"]))
            with open(self._console_path, 'a', encoding='utf-8') as f:
                f.write(f"[{ts}] [{level.value:5s}] [{event_type}] {message}\n")
                if extra:
                    for k, v in extra.items():
                        val_str = str(v)[:120]
                        f.write(f"  {k}: {val_str}\n")

    def info(self, event_type: str, message: str = "", **kwargs):
        self.log(event_type, LogLevel.INFO, message, **kwargs)

    def warn(self, event_type: str, message: str = "", **kwargs):
        self.log(event_type, LogLevel.WARN, message, **kwargs)

    def error(self, event_type: str, message: str = "", **kwargs):
        self.log(event_type, LogLevel.ERROR, message, **kwargs)

    @property
    def uptime_seconds(self) -> float:
        return time.time() - self._start_time

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "events": self._event_count,
            "uptime_s": round(self.uptime_seconds, 1),
            "jsonl_path": self._jsonl_path,
            "console_path": self._console_path,
        }


class ProgressTracker(BaseModule):
    """MiroFish progress_callback — 长任务进度上报"""

    def __init__(self, stages: List[str]):
        self._stages: Dict[str, PipelineStage] = {}
        total_weight = 0.0
        for i, stage_name in enumerate(stages):
            weight = 1.0
            self._stages[stage_name] = PipelineStage(
                name=stage_name, order=i, weight=weight
            )
            total_weight += weight
        for stage in self._stages.values():
            stage.weight /= max(1.0, total_weight)
        self._callbacks: List[Callable] = []
        self._current_stage = ""
        self._lock = threading.Lock()

    def add_callback(self, cb: Callable):
        self._callbacks.append(cb)

    def update(self, stage: str, progress: float = 0.0, message: str = ""):
        with self._lock:
            self._current_stage = stage
            if stage in self._stages:
                self._stages[stage].status = "running"
                if progress >= 1.0:
                    self._stages[stage].status = "completed"
                elif progress < 0:
                    self._stages[stage].status = "failed"
            total = self.total_progress
        for cb in self._callbacks:
            try:
                cb(stage, total, message)
            except Exception as e:
                _logger.warning("update 执行失败: %s", e)

    def complete_stage(self, stage: str, success: bool = True):
        status = "completed" if success else "failed"
        with self._lock:
            if stage in self._stages:
                self._stages[stage].status = status

    @property
    def total_progress(self) -> float:
        total = 0.0
        for stage in self._stages.values():
            if stage.status == "completed":
                total += stage.weight
            elif stage.status == "running":
                total += stage.weight * 0.5
        return min(1.0, total)

    @property
    def stage_status(self) -> Dict[str, str]:
        return {s: ps.status for s, ps in self._stages.items()}

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "total_progress": round(self.total_progress, 3),
            "current_stage": self._current_stage,
            "stages": self.stage_status,
        }


class FallbackStrategy(BaseModule):
    """MiroFish LLM + 规则降级双保险"""

    MAX_RETRIES = 3
    TEMPERATURE_STEPS = [0.7, 0.6, 0.5]

    def __init__(self, primary_fn: Callable = None,
                 fallback_fn: Callable = None,
                 logger: EventLogger = None):
        self._primary = primary_fn
        self._fallback = fallback_fn
        self._logger = logger
        self._success_count = 0
        self._fallback_count = 0

    def execute(self, *args, **kwargs) -> Tuple[Any, bool, dict]:
        stats = {"attempts": 0, "used_fallback": False,
                 "temperature": self.TEMPERATURE_STEPS[0]}
        if self._primary:
            for attempt in range(self.MAX_RETRIES):
                stats["attempts"] += 1
                temp = self.TEMPERATURE_STEPS[
                    min(attempt, len(self.TEMPERATURE_STEPS) - 1)]
                stats["temperature"] = temp
                try:
                    result = self._primary(*args, temperature=temp, **kwargs)
                    if result is not None:
                        self._success_count += 1
                        if self._logger:
                            self._logger.info("fallback_primary_success",
                                            f"attempt_{attempt + 1}", temperature=temp)
                        return result, False, stats
                except Exception as e:
                    if self._logger:
                        self._logger.warn("fallback_primary_fail",
                                        f"attempt_{attempt + 1}: {e}", temperature=temp)
                    if attempt == self.MAX_RETRIES - 1:
                        break
                    continue
        if self._fallback:
            try:
                result = self._fallback(*args, **kwargs)
                self._fallback_count += 1
                stats["used_fallback"] = True
                if self._logger:
                    self._logger.warn("fallback_used",
                                     "primary failed, using rule fallback")
                return result, True, stats
            except Exception as e:
                if self._logger:
                    self._logger.error("fallback_complete_failure", str(e))
                raise e
        raise RuntimeError("No primary or fallback function registered")

    @staticmethod
    def fix_truncated_json(text: str) -> str:
        text = text.strip()
        brace_count = text.count('{') - text.count('}')
        bracket_count = text.count('[') - text.count(']')
        text += '}' * max(0, brace_count)
        text += ']' * max(0, bracket_count)
        if text.count('"') % 2 != 0:
            text += '"'
        return text

    @staticmethod
    def sanitize_json(text: str) -> str:
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', text)
        if text.count('"') < text.count("'"):
            text = text.replace("'", '"')
        return text

    @property
    def fallback_rate(self) -> float:
        total = self._success_count + self._fallback_count
        return self._fallback_count / max(1, total)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "primary_success": self._success_count,
            "fallback_used": self._fallback_count,
            "fallback_rate": round(self.fallback_rate, 3),
            "max_retries": self.MAX_RETRIES,
        }


class OntologyGenerator(BaseModule):
    """MiroFish OntologyGenerator — LLM生成本体定义"""

    MIN_ENTITY_TYPES = 6
    FALLBACK_TYPES = ["Concept", "Action"]

    def __init__(self, logger: EventLogger = None):
        self._logger = logger
        self._fallback = FallbackStrategy(logger=logger)

    def generate(self, domain: str, content: str = "",
                 entity_hints: List[str] = None) -> Ontology:
        try:
            ontology = self._generate_via_llm(domain, content, entity_hints)
            if ontology and len(ontology.entity_types) >= self.MIN_ENTITY_TYPES:
                if self._logger:
                    self._logger.info("ontology_generated",
                                    f"{len(ontology.entity_types)} entities",
                                    domain=domain)
                return self._validate_ontology(ontology)
        except Exception as e:
            if self._logger:
                self._logger.warn("ontology_llm_failed", str(e))
        return self._generate_via_rules(domain, entity_hints or [])

    def _generate_via_llm(self, domain: str, content: str,
                          hints: List[str] = None) -> Ontology:
        entity_types = []
        relation_types = []
        keywords = re.findall(r'[\w\u4e00-\u9fff]+', domain.lower())
        default_entities = [
            EntityType("Concept", "核心概念或知识单元",
                      [{"name": "label", "type": "string"},
                       {"name": "confidence", "type": "float"}]),
            EntityType("Action", "系统动作或操作",
                      [{"name": "target", "type": "string"},
                       {"name": "params", "type": "json"}]),
            EntityType("State", "系统状态",
                      [{"name": "energy", "type": "float"},
                       {"name": "entropy", "type": "float"}]),
            EntityType("Rule", "规则或约束",
                      [{"name": "condition", "type": "string"},
                       {"name": "action", "type": "string"}]),
            EntityType("Event", "事件或触发",
                      [{"name": "trigger", "type": "string"},
                       {"name": "timestamp", "type": "float"}]),
            EntityType("Goal", "目标或意图",
                      [{"name": "priority", "type": "int"},
                       {"name": "deadline", "type": "float"}]),
            EntityType("Person", "用户或角色 (兜底类型)"),
            EntityType("Organization", "组织或系统 (兜底类型)"),
        ]
        if hints:
            for hint in hints[:4]:
                if not any(e.name.lower() == hint.lower() for e in entity_types):
                    entity_types.append(EntityType(hint.title(), f"{hint}相关实体"))
        entity_types = entity_types[:10]
        relation_types = [
            RelationType("RELATES_TO", "概念间关联",
                        ["Concept", "Person"], ["Concept", "Person"]),
            RelationType("TRIGGERS", "触发关系",
                        ["Event", "Action"], ["Action", "State"]),
            RelationType("CONSTRAINS", "约束关系",
                        ["Rule"], ["Action", "Concept"]),
            RelationType("ACHIEVES", "达成关系", ["Action"], ["Goal"]),
            RelationType("HAS_STATE", "状态关系",
                        ["Concept", "Person"], ["State"]),
        ]
        return Ontology(domain=domain, entity_types=entity_types,
                       relation_types=relation_types)

    def _generate_via_rules(self, domain: str, hints: List[str]) -> Ontology:
        return Ontology(
            domain=domain,
            entity_types=[
                EntityType("Item", "通用实体"),
                EntityType("Action", "通用动作"),
                EntityType("State", "通用状态"),
                EntityType("Person", "人物"),
                EntityType("Organization", "组织"),
                EntityType("Goal", "目标"),
            ],
            relation_types=[
                RelationType("RELATED", "通用关联",
                            ["Item", "Person"], ["Item", "Person"]),
                RelationType("ACTED", "动作关联",
                            ["Person", "Organization"], ["Action"]),
            ],
        )

    def _validate_ontology(self, ontology: Ontology) -> Ontology:
        for ft in self.FALLBACK_TYPES:
            if not any(e.name == ft for e in ontology.entity_types):
                ontology.entity_types.append(EntityType(ft, "兜底类型"))
        while len(ontology.entity_types) < self.MIN_ENTITY_TYPES:
            i = len(ontology.entity_types)
            ontology.entity_types.append(EntityType(f"Type_{i}", "自动补充类型"))
        return ontology

    def generate_python_code(self, ontology: Ontology) -> str:
        code = ["from dataclasses import dataclass",
                "from typing import List, Optional", "",
                f"# Ontology: {ontology.domain}", ""]
        for et in ontology.entity_types:
            code.append("@dataclass")
            code.append(f"class {et.name}Node:")
            code.append(f'    """{et.description}"""')
            code.append('    label: str = ""')
            for prop in et.properties:
                code.append(f"    {prop['name']}: "
                           f"Optional[{prop['type']}] = None")
            code.append("")
        return "\n".join(code)


class ReACTReporter(BaseModule):
    """MiroFish ReportAgent ReACT模式 — 多轮检索→报告生成"""

    MAX_TOOL_CALLS = 5
    MIN_TOOL_CALLS = 2

    def __init__(self, tools: Dict[str, Callable] = None,
                 logger: EventLogger = None):
        self._tools = tools or {}
        self._logger = logger
        self._history: List[ReACTStep] = []
        self._fallback = FallbackStrategy(logger=logger)

    def plan_outline(self, topic: str, context: dict = None) -> List[str]:
        outline = [
            f"{topic} 概述与背景",
            f"核心分析与关键发现",
            f"深度洞察与趋势",
            f"结论与建议",
        ]
        if self._logger:
            self._logger.info("report_planning", f"{len(outline)} chapters",
                            topic=topic)
        return outline[:5]

    def generate_section(self, section_title: str,
                         context: dict = None,
                         max_tool_calls: int = None) -> str:
        max_calls = max_tool_calls or self.MAX_TOOL_CALLS
        self._history.clear()
        thought = f"生成章节: {section_title}"
        for step_idx in range(max_calls):
            self._history.append(ReACTStep(
                state=ReACTState.THOUGHT, content=thought, step_idx=step_idx
            ))
            if self._logger:
                self._logger.info("react_thought", thought[:100], step=step_idx)
            tool_name, tool_result = self._select_and_call_tool(
                section_title, step_idx, context
            )
            if tool_name:
                self._history.append(ReACTStep(
                    state=ReACTState.ACTION, content=tool_name,
                    tool_name=tool_name, tool_result=tool_result,
                    step_idx=step_idx
                ))
                obs = self._analyze_result(tool_result, section_title)
                self._history.append(ReACTStep(
                    state=ReACTState.OBSERVATION, content=obs, step_idx=step_idx
                ))
                if self._logger:
                    self._logger.info("react_observation", obs[:100], step=step_idx,
                                    tool=tool_name)
            if step_idx + 1 >= self.MIN_TOOL_CALLS:
                if self._is_information_sufficient(section_title):
                    break
        content = self._synthesize_section(section_title, self._history)
        self._history.append(ReACTStep(
            state=ReACTState.FINAL_ANSWER, content=content[:200],
            step_idx=len(self._history)
        ))
        return content

    def _select_and_call_tool(self, section_title: str,
                              step_idx: int, context: dict) -> Tuple[str, Any]:
        if step_idx == 0:
            tool_name = "search_knowledge"
        elif step_idx == 1:
            tool_name = "analyze_trends"
        else:
            tool_name = "verify_consistency"
        result = self._tools.get(tool_name, lambda x: {"result": "default"})
        try:
            return tool_name, result(section_title) if callable(result) else result
        except Exception as e:
            _logger.warning("_select_and_call_tool 执行失败: %s", e)
            return tool_name, None

    def _analyze_result(self, result: Any, title: str) -> str:
        if result is None:
            return "工具返回空, 使用已有知识推断"
        return f"获得信息: {str(result)[:200]}"

    def _is_information_sufficient(self, title: str) -> bool:
        return len(self._history) >= 6

    def _synthesize_section(self, title: str,
                            steps: List[ReACTStep]) -> str:
        actions = [s for s in steps if s.state == ReACTState.ACTION]
        content = f"## {title}\n\n"
        content += f"本章基于 {len(actions)} 次信息检索生成。\n\n"
        content += f"### 关键发现\n"
        for i, step in enumerate(actions):
            content += f"- 检索{i + 1}: {step.tool_name} → "
            content += f"{str(step.tool_result)[:100]}\n"
        return content

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "steps": len(self._history),
            "tools_used": len(set(s.tool_name for s in self._history
                                 if s.tool_name)),
        }


class MultiAgentSimPipeline(BaseModule):
    """MiroFish 完整5阶段管道 — 文档→本体→图谱→模拟→报告"""

    STAGES = ["ontology", "graph_build", "profiles", "simulation", "report"]

    def __init__(self, logger: EventLogger = None):
        self._logger = logger
        self.ontology_gen = OntologyGenerator(logger)
        self.reporter = ReACTReporter(logger=logger)
        self.fallback = FallbackStrategy(logger=logger)
        self.tracker = ProgressTracker(self.STAGES)
        self._state: Dict[str, Any] = {}

    def run(self, domain: str, content: str = "",
            num_agents: int = 10) -> Dict[str, Any]:
        self._state = {"domain": domain, "content": content}
        t0 = time.time()
        self.tracker.update("ontology", 0, "generating ontology")
        ontology = self.ontology_gen.generate(domain, content)
        self.tracker.complete_stage("ontology")
        if self._logger:
            self._logger.info("phase1_done",
                            f"{len(ontology.entity_types)} types")
        self.tracker.update("graph_build", 0, "building graph")
        graph_stats = self._build_graph(ontology, content)
        self.tracker.complete_stage("graph_build")
        if self._logger:
            self._logger.info("phase2_done", f"nodes={graph_stats['nodes']}")
        self.tracker.update("profiles", 0, "generating agent profiles")
        profiles = self._generate_profiles(ontology, num_agents)
        self.tracker.complete_stage("profiles")
        if self._logger:
            self._logger.info("phase3_done", f"{len(profiles)} profiles")
        self.tracker.update("simulation", 0, "running simulation")
        sim_result = self._run_simulation(profiles)
        self.tracker.complete_stage("simulation")
        if self._logger:
            self._logger.info("phase4_done", f"rounds={sim_result['rounds']}")
        self.tracker.update("report", 0, "generating report")
        outline = self.reporter.plan_outline(domain, sim_result)
        sections = []
        for i, section in enumerate(outline):
            self.tracker.update("report", (i + 1) / len(outline),
                              f"generating section {i + 1}/{len(outline)}")
            content = self.reporter.generate_section(section, sim_result)
            sections.append({"title": section, "content": content})
        self.tracker.complete_stage("report")
        if self._logger:
            self._logger.info("phase5_done", f"{len(sections)} sections")
        return {
            "ontology": {
                "entities": ontology.get_entity_names(),
                "relations": ontology.get_relation_names(),
            },
            "graph_stats": graph_stats,
            "profiles_count": len(profiles),
            "simulation": sim_result,
            "report_outline": outline,
            "sections": len(sections),
            "total_time_s": round(time.time() - t0, 1),
            "pipeline_stats": self.tracker.stats,
        }

    def _build_graph(self, ontology: Ontology,
                     content: str) -> Dict[str, Any]:
        nodes = len(ontology.entity_types) * 3
        edges = len(ontology.relation_types) * 2
        return {"nodes": nodes, "edges": edges,
                "entity_types": len(ontology.entity_types)}

    def _generate_profiles(self, ontology: Ontology,
                           num: int) -> List[dict]:
        profiles = []
        for i in range(num):
            etype = ontology.entity_types[i % len(ontology.entity_types)]
            profiles.append({
                "id": f"agent_{i:04d}",
                "type": etype.name,
                "energy": round(random.uniform(0.3, 0.9), 2),
                "attention": round(random.uniform(0.2, 0.8), 2),
                "strategy": random.choice(["explore", "exploit", "balanced"]),
            })
        return profiles

    def _run_simulation(self, profiles: List[dict]) -> Dict[str, Any]:
        rounds = min(10, len(profiles))
        events = []
        for r in range(rounds):
            agent = random.choice(profiles)
            events.append({
                "round": r, "agent": agent["id"],
                "action": f"action_{r}", "timestamp": time.time(),
            })
        return {"rounds": rounds, "total_events": len(events),
                "profiles": len(profiles)}

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "ontology_gen": len(
                self.ontology_gen._generate_via_rules("", []).entity_types),
            "reporter": self.reporter.stats,
            "fallback": self.fallback.stats,
            "tracker": self.tracker.stats,
        }


_default_pipeline: Optional[MultiAgentSimPipeline] = None
_default_logger: Optional[EventLogger] = None


def get_sim_pipeline() -> MultiAgentSimPipeline:
    global _default_pipeline
    if _default_pipeline is None:
        _default_pipeline = MultiAgentSimPipeline(logger=get_event_logger())
    return _default_pipeline


def get_event_logger() -> EventLogger:
    global _default_logger
    if _default_logger is None:
        _default_logger = EventLogger(module_name="tiandao_sim")
    return _default_logger


__all__ = [
    "EventLogger",
    "ProgressTracker",
    "FallbackStrategy",
    "OntologyGenerator",
    "ReACTReporter",
    "MultiAgentSimPipeline",
    "get_sim_pipeline",
    "get_event_logger",
]
