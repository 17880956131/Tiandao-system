# -*- coding: utf-8 -*-
"""
环境好奇心学习器 EnvironmentalCuriosityLearner v2.0

双轨知识获取架构:
  轨1 - 知识图谱(本地/第一人称): 已知概念快速查询, 作为模型背景提示信息
  轨2 - 联网查询(自主/虚拟屏): 模型主动发起未知事物查询, 通过虚拟屏"阅读"学习

工作流程:
  1. 环境感知 → 提取视觉特征
  2. 知识图谱本地查询 → 第一人称提示注入(已知事物快速识别)
  3. 未知事物检测 → 评估新颖度
  4. 联网自主查询 → 虚拟屏呈现搜索结果 → 模型"阅读"理解
  5. 概念学习 → 注入Hilbert认知空间
  6. 知识图谱更新 → 形成本地知识积累闭环

设计原则:
  - 系统归系统(感知/检测/搜索), 模型归模型(概念学习/训练注入)
  - 双轨协同: KG快查 + 联网深度学习
  - 虚拟屏隐喻: 联网结果如同模型面前的屏幕, 模型主动"查看"并学习
"""


from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import time
import logging
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field

import numpy as np

from common.L3_0_base import BaseModule

_logger = logging.getLogger("EnvCuriosityLearner")


@dataclass
class UnknownEntity:
    """检测到的未知实体"""
    entity_id: str
    visual_signature: np.ndarray
    confidence: float
    first_seen: float
    query_count: int = 0
    learned: bool = False
    name_guess: str = ""
    kg_checked: bool = False
    kg_match: str = ""


@dataclass
class LearnedConcept:
    """已学习的概念"""
    name: str
    attributes: List[Tuple[str, str, float]] = field(default_factory=list)
    learned_at: float = 0.0
    source: str = "web"
    hilbert_registered: bool = False
    kg_updated: bool = False


@dataclass
class VirtualScreenPage:
    """虚拟屏页面 — 模拟模型"看到"的搜索结果页面"""
    query: str
    title: str = ""
    summary: str = ""
    urls: List[str] = field(default_factory=list)
    snippets: List[str] = field(default_factory=list)
    source: str = "none"
    viewed: bool = False
    view_duration: float = 0.0
    timestamp: float = 0.0


class FirstPersonHinter:
    """
    第一人称提示生成器 — 从知识图谱提取背景信息, 作为模型的"我知道..."

    模拟第一人称视角的知识提示:
      - "我看到了XX, 它是一种YY"
      - "根据我的知识, XX具有ZZ属性"
      - "这个东西我不太确定, 需要进一步了解"
    """

    def __init__(self, kg: Any = None):
        self._kg = kg
        self._hint_cache: Dict[str, str] = {}
        self._cache_ttl = 300.0

    def set_kg(self, kg: Any) -> None:
        self._kg = kg

    def generate_hint(self, concept_name: str,
                      confidence: float = 0.5) -> Optional[str]:
        """
        生成第一人称知识提示

        Args:
            concept_name: 概念名称
            confidence: 识别置信度

        Returns:
            第一人称提示文本, None 表示无匹配知识
        """
        if self._kg is None or not concept_name:
            return None

        cache_key = f"{concept_name}:{confidence:.2f}"
        now = time.time()
        cached = self._hint_cache.get(cache_key)
        if cached and (now - cached[1]) < self._cache_ttl:
            return cached[0]

        try:
            kg_result = self._kg.query(concept_name)
            if not kg_result or kg_result.get("status") != "success":
                return None

            results = kg_result.get("results", [])
            if not results:
                return None

            best_match = results[0]
            if best_match.get("match_type") == "exact_node":
                hint = self._format_exact_hint(best_match, confidence)
            else:
                hint = self._format_fuzzy_hint(best_match, confidence)

            if hint:
                self._hint_cache[cache_key] = (hint, now)

            return hint

        except Exception as e:
            _logger.debug("第一人称提示生成失败: %s", e)
            return None

    def _format_exact_hint(self, node_data: Dict, confidence: float) -> str:
        """格式化精确匹配的第一人称提示"""
        node_id = node_data.get("id", "")
        attrs = node_data.get("attributes", {})
        edges = node_data.get("edges", [])

        # 兼容两种格式：1) attrs本身含label  2) attrs是空dict但node_id即为label
        label = attrs.get("label", node_id) if isinstance(attrs, dict) else node_id
        description = ""
        if isinstance(attrs, dict):
            description = attrs.get("描述", attrs.get("description", attrs.get("value", "")))
            if not description:
                # 从属性中拼接简短描述
                desc_parts = []
                for k, v in attrs.items():
                    if k in ("label", "type", "source", "learned_at", "learned_from",
                             "first_detected", "confidence"):
                        continue
                    if isinstance(v, (str, int, float)) and str(v).strip():
                        desc_parts.append(f"{k}={str(v)[:30]}")
                    elif isinstance(v, dict) and "value" in v:
                        desc_parts.append(f"{k}={str(v['value'])[:30]}")
                if desc_parts:
                    description = "，".join(desc_parts[:3])

        parts = [f"我认识这个——{label}"]

        if description:
            parts.append(f"据我所知，{description[:80]}")

        if edges:
            rel_count = len(edges)
            parts.append(f"它和{rel_count}个事物有关联")

        if confidence < 0.7:
            parts.append("不过我有点不确定，再看看")

        return "。".join(parts) + "。"

    def _format_fuzzy_hint(self, node_data: Dict, confidence: float) -> str:
        """格式化模糊匹配的第一人称提示"""
        node_id = node_data.get("id", "")
        attrs = node_data.get("attributes", {})
        label = attrs.get("label", node_id) if isinstance(attrs, dict) else node_id

        parts = [f"这看起来有点像{label}"]

        # 尝试提取描述
        if isinstance(attrs, dict):
            desc = attrs.get("描述", attrs.get("description", ""))
            if desc:
                parts.append(f"好像是{str(desc)[:50]}")

        if confidence < 0.5:
            parts.append("但我不太确定")
        else:
            parts.append("可能是吧")

        return "，".join(parts) + "。"

    def batch_hints(self, concepts: List[str],
                    confidences: Dict[str, float] | None = None) -> List[str]:
        """批量生成多个概念的第一人称提示"""
        hints = []
        for concept in concepts:
            conf = confidences.get(concept, 0.5) if confidences else 0.5
            hint = self.generate_hint(concept, conf)
            if hint:
                hints.append(hint)
        return hints


class KnowledgeGraphIntegrator:
    """
    知识图谱集成器 — 双向同步: 读取提示 + 写入更新

    职责:
      - 从KG读取已知概念，生成第一人称提示
      - 将联网学到的新概念写入KG
      - 维护概念之间的关系
    """

    def __init__(self, kg: Any = None):
        self._kg = kg
        self._updates_count = 0
        self._last_sync = 0.0

    def set_kg(self, kg: Any) -> None:
        self._kg = kg

    def is_available(self) -> bool:
        return self._kg is not None

    def lookup(self, query: str) -> Optional[Dict]:
        """查询知识图谱"""
        if self._kg is None:
            return None
        try:
            result = self._kg.query(query)
            if result and result.get("status") == "success":
                return result
            return None
        except Exception as e:
            _logger.debug("KG查询失败: %s", e)
            return None

    def get_related_concepts(self, concept: str,
                             max_depth: int = 1) -> List[str]:
        """获取相关概念列表"""
        if self._kg is None:
            return []
        try:
            edges = self._kg.get_edges(concept)
            related = set()
            for src, tgt, rel, attrs in edges:
                if src != concept:
                    related.add(src)
                if tgt != concept:
                    related.add(tgt)
            return list(related)[:10]
        except Exception as e:
            _logger.warning("get_related_concepts 执行失败: %s", e)
            return []

    def add_concept(self, name: str, attributes: Dict[str, Any],
                    source: str = "web_learned") -> bool:
        """添加新概念到知识图谱"""
        if self._kg is None or not name:
            return False
        try:
            attributes["source"] = source
            attributes["learned_at"] = time.time()
            self._kg.add_entity(name, attributes)
            self._updates_count += 1
            self._last_sync = time.time()
            _logger.debug("KG新增概念: %s", name)
            return True
        except Exception as e:
            _logger.debug("KG添加概念失败: %s", e)
            return False

    def add_relation(self, source: str, relation: str, target: str) -> bool:
        """添加概念关系"""
        if self._kg is None:
            return False
        try:
            self._kg.add_relation(source, relation, target)
            self._updates_count += 1
            return True
        except Exception as e:
            _logger.warning("add_relation 执行失败: %s", e)
            return False

    def update_from_learned(self, concept_name: str,
                            attributes: List[Tuple[str, str, float]],
                            source: str = "web") -> bool:
        """
        从学习结果更新知识图谱

        将EnvironmentalCuriosityLearner学到的概念同步到KG
        """
        if self._kg is None or not concept_name:
            return False

        try:
            attr_dict = {}
            for attr_name, attr_value, conf in attributes:
                attr_dict[attr_name] = {
                    "value": attr_value,
                    "confidence": conf,
                }
            attr_dict["learned_from"] = source
            attr_dict["first_detected"] = time.time()

            self._kg.add_entity(concept_name, attr_dict)
            self._updates_count += 1
            self._last_sync = time.time()
            return True
        except Exception as e:
            _logger.debug("KG从学习结果更新失败: %s", e)
            return False

    def get_stats(self) -> Dict[str, Any]:
        """获取KG集成状态"""
        if self._kg is None:
            return {"available": False}
        try:
            status = self._kg.get_status()
            return {
                "available": True,
                "nodes": status.get("node_count", 0),
                "edges": status.get("edge_count", 0),
                "updates_made": self._updates_count,
                "last_sync": self._last_sync,
            }
        except Exception as e:
            _logger.debug("get_stats 执行失败: %s", e)
            return {"available": True, "updates_made": self._updates_count}


# ── Mixin 导入 (在 dataclass 定义之后, 避免循环导入) ──
from .environment_learner_reasoning import EnvironmentLearnerReasoningMixin


class EnvironmentalCuriosityLearner(EnvironmentLearnerReasoningMixin, BaseModule):
    """
    环境好奇心学习引擎 v2.0 — 双轨知识获取

    依赖组件（通过 set_dependencies 注入）:
      - environment_sensor: EnvironmentSensor 实例
      - hilbert_space: HilbertConsciousnessSpace 实例
      - concept_projector: ConceptProjector 实例
      - web_fetcher: RealWebFetcher 实例
      - curiosity_engine: CuriosityEngine 实例（可选）
      - knowledge_graph: KnowledgeGraph 实例（本地知识）
    """

    def __init__(self, min_novelty: float = 0.3,
                 query_cooldown: float = 60.0,
                 max_learned_concepts: int = 100,
                 kg_update_enabled: bool = True,
                 active_exploration: bool = False,
                 explore_interval: int = 50):
        super().__init__(name='EnvCuriosityLearner')
        self.min_novelty = min_novelty
        self.query_cooldown = query_cooldown
        self.max_learned_concepts = max_learned_concepts
        self.kg_update_enabled = kg_update_enabled
        self.active_exploration = active_exploration
        self.explore_interval = explore_interval

        self._env_sensor = None
        self._hilbert = None
        self._concept_projector = None
        self._web_fetcher = None
        self._curiosity_engine = None
        self._kg = None
        # [P877] 训练侧神经概念图 ConceptGraphIntegration（独立于存储型 _kg，不替换 _kg）
        self._concept_graph = None

        self._hinter = FirstPersonHinter()
        self._kg_integrator = KnowledgeGraphIntegrator()

        self._unknown_entities: Dict[str, UnknownEntity] = {}
        self._learned_concepts: Dict[str, LearnedConcept] = {}
        self._last_query_time: Dict[str, float] = {}

        self._virtual_screen_history: List[VirtualScreenPage] = []
        self._max_screen_history = 20

        self._step_count = 0
        self._learn_count = 0
        self._query_count = 0
        self._kg_hint_count = 0
        self._active_explore_count = 0
        self._kg_save_interval = 10  # 每10步自动保存KG到磁盘
        self._kg_save_path = str(PROJECT_ROOT / "data/knowledge/knowledge_graph.json")

        self._exploration_topics = [
            "人工智能", "机器学习", "神经网络", "深度学习",
            "认知科学", "意识理论", "大脑结构", "学习机制",
            "知识图谱", "自然语言处理", "计算机视觉", "强化学习",
        ]
        self._explore_topic_idx = 0

    # ── 依赖注入 ──────────────────────────────────────────────

    def set_dependencies(self, *,
                         environment_sensor: Any = None,
                         hilbert_space: Any = None,
                         concept_projector: Any = None,
                         web_fetcher: Any = None,
                         curiosity_engine: Any = None,
                         knowledge_graph: Any = None,
                         concept_graph: Any = None) -> None:
        """注入依赖组件（配置驱动的接线方式）

        [P877] concept_graph = 训练侧神经概念图 ConceptGraphIntegration（已加载
        orchestrator_unified 概念嵌入）；与存储型 knowledge_graph(_kg) 并存，互不替换。
        """
        if environment_sensor is not None:
            self._env_sensor = environment_sensor
        if hilbert_space is not None:
            self._hilbert = hilbert_space
        if concept_projector is not None:
            self._concept_projector = concept_projector
        if web_fetcher is not None:
            self._web_fetcher = web_fetcher
        if curiosity_engine is not None:
            self._curiosity_engine = curiosity_engine
        if knowledge_graph is not None:
            self._kg = knowledge_graph
            self._hinter.set_kg(knowledge_graph)
            self._kg_integrator.set_kg(knowledge_graph)
        if concept_graph is not None:
            self._concept_graph = concept_graph

    def get_concept_graph(self) -> Any:
        """[P877] 暴露训练侧神经概念图实例（消费端读取概念嵌入用，未注入返回 None）。"""
        return self._concept_graph

    # ── 核心循环 ──────────────────────────────────────────────

    def step(self) -> Dict[str, Any]:
        """
        执行一步环境好奇心学习（推理优先双轨架构）

        流程:
          1. 环境感知 → 视觉特征
          2. KG本地查询 → 第一人称提示（已知事物）
          3. 未知检测 → 新颖度评估
          4. ★先推理★ → 内部生成假设理解 → 评估推理置信度
          5. 推理置信度高 → 跳过联网, 直接学习
             推理置信度低 → 联网验证 → 对比差异 → 学习
          6. KG更新 → 知识积累闭环
        """
        self._step_count += 1
        report = {
            "step": self._step_count,
            "unknown_detected": 0,
            "kg_hints_generated": 0,
            "new_queries": 0,
            "new_learned": 0,
            "kg_updated": 0,
            "learned_total": len(self._learned_concepts),
            "virtual_screen_pages": len(self._virtual_screen_history),
            # 推理优先机制统计
            "reasoning_triggered": 0,
            "web_skipped": 0,
            "web_verified": 0,
            "avg_match_score": 0.0,
            "avg_learning_gain": 0.0,
        }

        if self._env_sensor is None:
            return report

        try:
            env_concepts = self._env_sensor.sense()
            frame = getattr(self._env_sensor, '_last_visual', None)
        except Exception as e:
            _logger.debug("环境感知失败: %s", e)
            return report

        if frame is None:
            return report

        visual_sig = self._extract_visual_signature(frame)

        # === 轨1: 知识图谱本地查询 → 第一人称提示 ===
        kg_hints = self._generate_kg_hints(env_concepts)
        report["kg_hints_generated"] = len(kg_hints)
        if kg_hints:
            self._kg_hint_count += len(kg_hints)
            report["first_person_hints"] = kg_hints[:3]

        # === 新颖度评估 ===
        novelty_score, known_concepts = self._assess_novelty(
            visual_sig, env_concepts
        )
        report["novelty_score"] = novelty_score

        # === 学习触发: 高新颖度 OR 主动探索模式 ===
        triggered = False
        trigger_type = ""

        if novelty_score >= self.min_novelty:
            triggered = True
            trigger_type = "novelty"
        elif self.active_exploration and (self._step_count % self.explore_interval == 0):
            triggered = True
            trigger_type = "active_exploration"
            self._active_explore_count += 1
            report["active_exploration"] = True

        if not triggered:
            return report

        entity_id = self._make_entity_id(visual_sig)
        now = time.time()

        if entity_id not in self._unknown_entities:
            self._unknown_entities[entity_id] = UnknownEntity(
                entity_id=entity_id,
                visual_signature=visual_sig,
                confidence=novelty_score,
                first_seen=now,
            )
            report["unknown_detected"] = 1
            _logger.debug("发现未知实体: %s (新颖度=%.2f, 触发=%s)", entity_id[:8], novelty_score, trigger_type)

        entity = self._unknown_entities[entity_id]

        # === 轨2: 联网自主查询 + 虚拟屏查看 + 学习注入 ===
        if not entity.learned and self._can_query(entity_id):
            query_result = self._query_and_learn_virtual_screen(
                entity, visual_sig, env_concepts, trigger_type=trigger_type
            )
            if query_result:
                report["new_queries"] = 1
                report["new_learned"] = 1 if query_result.get("learned", False) else 0
                if query_result.get("kg_updated", False):
                    report["kg_updated"] = 1
                # 推理优先统计
                report["reasoning_triggered"] = 1
                if query_result.get("skipped_web", False):
                    report["web_skipped"] = 1
                if query_result.get("web_verified", False):
                    report["web_verified"] = 1
                report["avg_match_score"] = query_result.get("verification_match_score", 0.0)
                report["avg_learning_gain"] = query_result.get("learning_gain", 0.0)
                self._query_count += 1
                if query_result.get("learned", False):
                    self._learn_count += 1

        # 定期保存KG到磁盘（防止学习成果丢失）
        if self._step_count % self._kg_save_interval == 0 and self._kg is not None:
            try:
                if hasattr(self._kg, 'save_to_file'):
                    self._kg.save_to_file(self._kg_save_path)
                    report["kg_saved"] = True
            except Exception as e:
                _logger.debug("KG自动保存失败: %s", e)

        return report

    # ── 轨1: 知识图谱第一人称提示 ─────────────────────────────

    def _generate_kg_hints(self, env_concepts: Dict[str, float]) -> List[str]:
        """
        从环境概念生成第一人称知识提示

        这是"我知道..."的背景知识注入，让模型在第一人称视角下
        快速识别已知事物，减少不必要的联网查询
        """
        if not self._kg_integrator.is_available() or not env_concepts:
            return []

        top_concepts = sorted(
            env_concepts.items(), key=lambda x: -x[1]
        )[:5]

        hints = []
        for concept, weight in top_concepts:
            if weight < 0.3:
                continue
            hint = self._hinter.generate_hint(concept, weight)
            if hint:
                hints.append(hint)

        return hints

    # ── 视觉特征提取 ──────────────────────────────────────────

    def _extract_visual_signature(self, frame: np.ndarray) -> np.ndarray:
        """从图像提取紧凑的视觉签名（用于未知物体识别）"""
        try:
            if len(frame.shape) == 3:
                small = frame[::8, ::8, :]
                if small.max() > 1.0:
                    small = small / 255.0
                color_hist = np.array([
                    small[..., 0].mean(),
                    small[..., 1].mean(),
                    small[..., 2].mean(),
                    small[..., 0].std(),
                    small[..., 1].std(),
                    small[..., 2].std(),
                ])
                brightness = small.mean()
                contrast = small.std()
                return np.concatenate([color_hist, [brightness, contrast]])
            return np.zeros(8, dtype=np.float32)
        except Exception as e:
            _logger.warning("_extract_visual_signature 执行失败: %s", e)
            return np.zeros(8, dtype=np.float32)

    # ── 新颖性评估 ────────────────────────────────────────────

    def _assess_novelty(self, visual_sig: np.ndarray,
                        env_concepts: Dict[str, float]
                        ) -> Tuple[float, List[str]]:
        """
        评估当前感知的新颖性

        结合三方面:
        1. 视觉签名与已知概念的匹配度
        2. Hilbert 空间中已知概念的覆盖程度
        3. 知识图谱中是否有匹配（有匹配则降低新颖度）
        """
        known_concepts: List[str] = []
        if self._hilbert is not None:
            try:
                basis = getattr(self._hilbert, '_basis', {})
                known_concepts = list(basis.keys())
            except Exception as e:
                _logger.warning("_assess_novelty 执行失败: %s", e)

        novelty = 0.0
        visual_novelty = float(np.abs(visual_sig - 0.5).mean() * 2.0)
        novelty += visual_novelty * 0.3

        kg_match_bonus = 0.0
        if self._kg_integrator.is_available() and env_concepts:
            for concept, weight in env_concepts.items():
                if weight > 0.4:
                    kg_result = self._kg_integrator.lookup(concept)
                    if kg_result and kg_result.get("count", 0) > 0:
                        kg_match_bonus += weight * 0.2
        novelty -= kg_match_bonus
        novelty = max(0.0, novelty)

        if self._curiosity_engine is not None:
            try:
                entropy = len(env_concepts) / 20.0
                state = self._curiosity_engine.compute(env_concepts, entropy)
                novelty += state.novelty_score * 0.7
            except Exception as e:
                _logger.warning("_assess_novelty 执行失败: %s", e)
                if env_concepts:
                    top_confs = sorted(env_concepts.values(), reverse=True)[:3]
                    coverage = sum(top_confs) / max(len(top_confs), 1)
                    novelty += (1.0 - min(1.0, coverage)) * 0.7
                else:
                    novelty += 0.5
        else:
            if env_concepts:
                top_confs = sorted(env_concepts.values(), reverse=True)[:3]
                coverage = sum(top_confs) / max(len(top_confs), 1)
                novelty += (1.0 - min(1.0, coverage)) * 0.7
            else:
                novelty += 0.5

        novelty = min(1.0, novelty)
        return novelty, known_concepts

    # ── 实体识别与去重 ────────────────────────────────────────

    def _make_entity_id(self, visual_sig: np.ndarray) -> str:
        """根据视觉签名生成实体 ID（用于去重）"""
        sig_hash = hash(tuple(visual_sig.round(2)))
        return f"entity_{abs(sig_hash):010d}"

    def _can_query(self, entity_id: str) -> bool:
        """检查是否可以发起联网查询（冷却时间、最大数量限制）"""
        now = time.time()
        last = self._last_query_time.get(entity_id, 0)
        if now - last < self.query_cooldown:
            return False
        if len(self._learned_concepts) >= self.max_learned_concepts:
            return False
        return True

    # ── 虚拟屏访问接口 ────────────────────────────────────────

    def get_virtual_screen(self, n: int = 5) -> List[Dict[str, Any]]:
        """获取最近的虚拟屏页面（供外部查看）"""
        recent = self._virtual_screen_history[-n:] if self._virtual_screen_history else []
        return [
            {
                "query": p.query,
                "title": p.title,
                "summary": p.summary[:200] if p.summary else "",
                "source": p.source,
                "viewed": p.viewed,
                "timestamp": p.timestamp,
            }
            for p in recent
        ]

    def get_first_person_hints(self, query: str,
                               confidence: float = 0.5) -> Optional[str]:
        """
        公开接口: 获取第一人称知识提示

        供认知循环/意识层调用，提供"我知道..."的背景信息
        """
        return self._hinter.generate_hint(query, confidence)

    # ── 状态报告 ──────────────────────────────────────────────

    def report(self) -> Dict[str, Any]:
        """返回学习器状态报告"""
        kg_stats = self._kg_integrator.get_stats()
        return {
            "steps": self._step_count,
            "unknown_detected_total": len(self._unknown_entities),
            "queries_total": self._query_count,
            "learned_total": self._learn_count,
            "kg_hint_total": self._kg_hint_count,
            "active_explore_total": self._active_explore_count,
            "exploration_topic_idx": self._explore_topic_idx,
            "learned_concepts": list(self._learned_concepts.keys()),
            "unknown_active": sum(
                1 for e in self._unknown_entities.values()
                if not e.learned
            ),
            "virtual_screen_pages": len(self._virtual_screen_history),
            "knowledge_graph": kg_stats,
            "dependencies": {
                "env_sensor": self._env_sensor is not None,
                "hilbert": self._hilbert is not None,
                "concept_projector": self._concept_projector is not None,
                "web_fetcher": self._web_fetcher is not None,
                "curiosity_engine": self._curiosity_engine is not None,
                "knowledge_graph": self._kg is not None,
                "concept_graph": self._concept_graph is not None,
            },
        }


__all__ = [
    "EnvironmentalCuriosityLearner",
    "UnknownEntity",
    "LearnedConcept",
    "VirtualScreenPage",
    "FirstPersonHinter",
    "KnowledgeGraphIntegrator",
]


if __name__ == "__main__":
    print("═" * 60)
    print("  EnvironmentalCuriosityLearner v2.0 测试")
    print("  双轨架构: KG本地提示 + 联网虚拟屏学习")
    print("═" * 60)

    learner = EnvironmentalCuriosityLearner(
        min_novelty=0.2, query_cooldown=0.0
    )

    from common.L3_0_base.models_cognitive.web_fetcher.real import RealWebFetcher
    from common.L4_0_engines.cognitive.concepts.concept_projector import ConceptProjector
    from common.L3_0_base.models_cognitive.kg.graph import KnowledgeGraph

    web = RealWebFetcher(max_results=3, timeout=5.0)
    cp = ConceptProjector()
    kg = KnowledgeGraph()

    kg.add_entity("苹果", {
        "label": "苹果",
        "描述": "一种常见的水果，红色或绿色，富含维生素C",
        "类型": "水果",
    })
    kg.add_relation("苹果", "是一种", "水果")
    kg.add_relation("苹果", "富含", "维生素C")

    learner.set_dependencies(
        web_fetcher=web,
        concept_projector=cp,
        knowledge_graph=kg,
    )

    print(f"\n  依赖状态: {learner.report()['dependencies']}")
    print(f"  KG状态: {learner.report()['knowledge_graph']}")

    print("\n  ── 测试第一人称提示 ──")
    hint = learner.get_first_person_hints("苹果", 0.8)
    if hint:
        print(f"  ✓ 第一人称提示: {hint}")
    else:
        print("  ✗ 未生成提示")

    print("\n  ── 模拟视觉输入 ──")
    import numpy as np
    for i in range(3):
        sig = np.random.rand(8).astype(np.float32)
        env = {"亮": 0.7, "运动": 0.3, "苹果": 0.6}
        nov, known = learner._assess_novelty(sig, env)
        print(f"  帧{i+1}: 新颖度={nov:.2f}")

    print(f"\n  报告: {learner.report()}")
    print("  测试完成 ✓")

