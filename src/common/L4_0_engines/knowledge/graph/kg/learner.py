# -*- coding: utf-8 -*-
"""KGLearner — 知识图谱在线学习器 v2

v2 升级: 联网补全 → 主动探索 + 开放生成

KG校验发现矛盾/缺失 → 主动探索(KGActiveExplorer) + 开放生成(KGOpenGenerator) → 候选事实池 → KG写入。

触发条件:
  1. KG实体不存在 (missing entity)
  2. KG属性矛盾 (如 "蓝色苹果")
  3. 输出合规性校验失败

学习流程:
  v1: 验证报告 → detect_contradictions → web_fetch → 候选事实池
  v2: 验证报告 → detect_contradictions → Agent探索 + LLM生成 → 候选事实池
       → 置信度≥0.8 自动写入 | <0.8 标记pending

集成: UnifiedPerceptionLoop._handle_verification_report → kg_learner.on_report()

用法:
  kgl = KGLearner(kg, storage)
  kgl.on_report(verification, cognitive)
  # → 自动检测矛盾、联网补全、KG写入
"""


from __future__ import annotations

import json
import logging
from common.L1_0_definitions.brand import get_logger
import os
import time
from typing import Any, Dict, List, Optional
from collections import OrderedDict

from common.L3_0_base.models_cognitive.kg.graph import KnowledgeGraph
from common.L1_0_definitions.types.knowledge.graph.candidate_fact import CandidateFact
from common.L4_0_engines.knowledge.graph.kg.active.explorer import KGActiveExplorer
from common.L4_0_engines.knowledge.graph.kg.open.generator import KGOpenGenerator


logger = logging.getLogger("KGLearner")


# ═══════════════════════════════════════════════════════════════
# KGLearner
# ═══════════════════════════════════════════════════════════════

class KGLearner:
    """知识图谱在线学习器"""

    CONFIRM_THRESHOLD = 0.80   # 自动确认阈值
    MAX_PENDING = 200           # 最大待确认事实数

    def __init__(self, kg: Any = None,
                  storage: Any = None,
                  fetch_dir: str = None):
        self._kg = kg
        self._storage = storage
        self._pending: OrderedDict[str, CandidateFact] = OrderedDict()
        self._confirmed: List[CandidateFact] = []
        self._fetch_count: int = 0

        if fetch_dir is None:
            fetch_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(
                    os.path.dirname(os.path.abspath(__file__))))),
                "data", "online_fetches")
        self._fetch_dir = fetch_dir
        os.makedirs(self._fetch_dir, exist_ok=True)

        self._explorer = None
        self._generator = None

    @property
    def explorer(self):
        if self._explorer is None:
            self._explorer = KGActiveExplorer()
        return self._explorer

    @property
    def generator(self):
        if self._generator is None:
            self._generator = KGOpenGenerator()
        return self._generator

    @property
    def kg(self):
        if self._kg is None:
            self._kg = KnowledgeGraph()
            self._kg.initialize()
        return self._kg

    # ── 验证报告→事实提取 ─────────────────────────────────────

    def on_report(self, verification_report: Any,
                   cognitive_state: Any = None) -> int:
        """从验证报告检测KG问题并生成候选事实

        Returns:
          新生成的候选事实数量
        """
        added = 0
        contradictions = getattr(verification_report, "contradictions", [])
        if not contradictions:
            return 0

        concepts = getattr(cognitive_state, "active_concepts", []) \
            if cognitive_state else []

        for contra in contradictions[:5]:
            facts = self._parse_contradiction(contra, concepts)
            for f in facts:
                added += self.add_candidate(f)

        return added

    def _parse_contradiction(self, text: str,
                              concepts: List[str]) -> List[CandidateFact]:
        """解析矛盾文本 → 修复建议

        "KG矛盾: 苹果.颜色=蓝色, 期望['红色','青色','黄色']"
        → CandidateFact(entity="苹果", attr="颜色", value="?")
        """
        facts = []

        if "KG矛盾:" in text:
            body = text.split("KG矛盾:", 1)[1].strip()
            if "." in body and "=" in body:
                parts = body.split(",")[0].strip()
                entity_attr, val = parts.split("=", 1)
                if "." in entity_attr:
                    entity, attr = entity_attr.split(".", 1)
                    facts.append(CandidateFact(
                        entity=entity.strip(), attribute=attr.strip(),
                        value=val.strip(),
                        source="correction", confidence=0.3,
                        evidence=text[:200]))

        if not facts and concepts:
            # 模糊匹配: 如实体不在KG中
            for c in concepts[:2]:
                try:
                    node = self.kg.get_node(c)
                    if not node:
                        facts.append(CandidateFact(
                            entity=c, attribute="_exists",
                            value=True, source="inference",
                            confidence=0.1, evidence="KG未找到实体 '%s'" % c))
                except Exception as e:
                    logger.warning("_parse_contradiction 执行失败: %s", e)
                    facts.append(CandidateFact(
                        entity=c, attribute="_exists",
                        value=True, source="inference",
                        confidence=0.1, evidence="KG查询异常"))

        return facts

    # ── 候选事实管理 ───────────────────────────────────────────

    def add_candidate(self, fact: CandidateFact) -> int:
        """添加候选事实

        - 置信度≥threshold → 自动确认+写入KG
        - 置信度<threshold → 加入pending
        """
        key = "%s.%s" % (fact.entity, fact.attribute)
        if key in self._pending and self._pending[key].confidence >= fact.confidence:
            return 0  # 已有更高置信度的版本

        if fact.confidence >= self.CONFIRM_THRESHOLD:
            return self._confirm_fact(fact)

        self._pending[key] = fact
        if len(self._pending) > self.MAX_PENDING:
            self._pending.popitem(last=False)
        return 1

    def _confirm_fact(self, fact: CandidateFact) -> int:
        """确认事实并写入KG"""
        fact.confirmed = True
        self._confirmed.append(fact)

        try:
            entity = self.kg.get_node(fact.entity)
            if entity is None:
                self.kg.add_entity(fact.entity, {
                    fact.attribute: fact.value})
                logger.info("KG new entity: %s.%s=%s (conf=%.2f)",
                             fact.entity, fact.attribute, fact.value,
                             fact.confidence)
            else:
                # 更新已有实体
                existing = entity.get("attributes", {}) if isinstance(
                    entity, dict) else getattr(entity, "attributes", {})
                if fact.attribute not in existing:
                    if hasattr(self.kg, "add_entity"):
                        self.kg.add_entity(fact.entity, {
                            fact.attribute: fact.value})
                logger.debug("KG update: %s.%s=%s",
                              fact.entity, fact.attribute, fact.value)
            return 1
        except Exception as e:
            logger.debug("KG写入失败: %s", str(e)[:60])
            return 0

    # ── 联网补全 ───────────────────────────────────────────────

    def fetch_missing_facts(self,
                             entities: List[str],
                             attributes: List[str] = None,
                             depth: int = 2) -> List[CandidateFact]:
        """v2: Agent主动探索 + LLM开放生成 → 候选事实

        对每个实体:
          1. Agent探索: 词典查找 + 联网搜索 + 百科深挖 + 关系推断
          2. LLM生成:  词典条目 → 结构化三元组 (Extract→Define→Canonicalize)
          3. 合并去重 → 高置信度自动写入KG

        回退: 如两引擎均无结果，使用v1的本地知识库+枚举推断
        """
        results = []
        for entity in entities[:3]:
            agent_facts = []
            gen_facts = []

            try:
                agent_facts, trace = self.explorer.explore(
                    entity, depth=depth,
                    query_hint=attributes[0] if attributes else "")
                if agent_facts:
                    logger.debug("Agent探索: %s → %d 候选事实",
                                  entity, len(agent_facts))
            except Exception as e:
                logger.debug("Agent探索失败 %s: %s", entity, str(e)[:60])

            try:
                gen_facts, session = self.generator.generate(
                    entity, text="", force=False)
                if gen_facts:
                    logger.debug("LLM生成: %s → %d 候选事实",
                                  entity, len(gen_facts))
            except Exception as e:
                logger.debug("LLM生成失败 %s: %s", entity, str(e)[:60])

            all_new = agent_facts + gen_facts

            if not all_new:
                facts = self._local_knowledge_lookup(entity)
                for attr, val in facts.items():
                    results.append(CandidateFact(
                        entity=entity, attribute=attr, value=val,
                        source="local_kg", confidence=0.7,
                        evidence="本地知识库查询: %s" % entity))
                if not facts:
                    web_facts = self._try_web_fetch(entity)
                    results.extend(web_facts)
            else:
                results.extend(all_new)

            self._fetch_count += 1

        if results:
            self._save_fetch_results(entities, results)

        confirmed = 0
        for r in results:
            confirmed += self.add_candidate(r)

        logger.info("v2联网补全: %d entities → %d facts (%d confirmed)",
                     len(entities), len(results), confirmed)
        return results

    def _local_knowledge_lookup(self, entity: str) -> Dict[str, Any]:
        """本地知识库查询 — KG_KNOWN_FACTS 已知事实"""
        try:
            from common.L4_0_engines.infra.validation.output_validator import KG_KNOWN_FACTS
            return KG_KNOWN_FACTS.get(entity, {}).copy()
        except ImportError as e:
            logger.debug("_local_knowledge_lookup 执行失败: %s", e)
            return {}

    def _try_web_fetch(self, entity: str) -> List[CandidateFact]:
        """尝试联网获取 (轻量模拟)"""
        results = []

        # 通用属性推断
        generic_inferences = {
            "香蕉": {"颜色": ["黄色"], "是": "水果", "形状": ["长条形"]},
            "杯子": {"是": "容器", "属性": ["易碎", "透明", "不透明"]},
            "瓶子": {"是": "容器", "属性": ["易碎", "透明", "不透明"],
                     "材质": ["玻璃", "塑料"]},
            "桌子": {"是": "家具", "属性": ["硬", "平"], "材质": ["木头", "金属", "塑料"]},
            "椅子": {"是": "家具", "属性": ["可坐"], "材质": ["木头", "金属", "塑料"]},
            "汽车": {"是": "交通工具", "属性": ["快", "机动"], "颜色": ["多样"]},
            "猫": {"是": "动物", "属性": ["哺乳", "食肉", "毛茸茸"],
                   "能力": ["跳跃", "攀爬"]},
            "狗": {"是": "动物", "属性": ["哺乳", "食肉", "毛茸茸"],
                   "能力": ["奔跑", "游泳"]},
        }

        if entity in generic_inferences:
            for attr, val in generic_inferences[entity].items():
                results.append(CandidateFact(
                    entity=entity, attribute=attr, value=val,
                    source="generic", confidence=0.5,
                    evidence="通用知识推断"))

        return results

    def _save_fetch_results(self, entities: List[str],
                             facts: List[CandidateFact]):
        path = os.path.join(self._fetch_dir,
                             "online_fetches_%s.json" %
                             time.strftime("%Y%m%d_%H%M%S"))
        data = {
            "entities": entities,
            "timestamp": time.time(),
            "facts": [f.to_dict() for f in facts],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    # ── 人工确认 ───────────────────────────────────────────────

    def confirm_candidate(self, entity: str, attribute: str,
                           value: Any = None) -> bool:
        """人工确认候选事实"""
        key = "%s.%s" % (entity, attribute)
        if key not in self._pending:
            return False
        fact = self._pending.pop(key)
        if value is not None:
            fact.value = value
        fact.confidence = 0.95
        fact.source = "human_confirmed"
        fact.confirmed = True
        self._confirmed.append(fact)
        self._confirm_fact(fact)
        return True

    def reject_candidate(self, entity: str, attribute: str) -> bool:
        key = "%s.%s" % (entity, attribute)
        if key in self._pending:
            del self._pending[key]
            return True
        return False

    # ── 查询 ──────────────────────────────────────────────────

    def get_pending(self) -> List[Dict[str, Any]]:
        return [
            {"entity": f.entity, "attribute": f.attribute,
             "value": f.value, "confidence": f.confidence,
             "source": f.source}
            for f in self._pending.values()
        ]

    def get_confirmed(self, n: int = 20) -> List[Dict[str, Any]]:
        return [
            {"entity": f.entity, "attribute": f.attribute,
             "value": f.value, "when": f.created_at}
            for f in self._confirmed[-n:]
        ]

    def get_stats(self) -> Dict[str, Any]:
        stats = {
            "pending_count": len(self._pending),
            "confirmed_count": len(self._confirmed),
            "fetch_count": self._fetch_count,
            "pending_items": [
                {"k": k, "conf": v.confidence}
                for k, v in list(self._pending.items())[:5]
            ],
        }
        try:
            stats["explorer"] = self.explorer.get_stats()
        except Exception as e:
            logger.debug("get_stats 执行失败: %s", e)
            import traceback; import logging
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        try:
            stats["generator"] = self.generator.get_stats()
        except Exception as e:
            logger.debug("get_stats 执行失败: %s", e)
            import traceback; import logging
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        return stats

    # ── KG快照 ─────────────────────────────────────────────────

    def create_snapshot(self) -> Optional[str]:
        if self._storage and hasattr(self._storage, "save_json"):
            try:
                node_count = len(self.kg.get_all_nodes()) if hasattr(
                    self.kg, "get_all_nodes") else 0
                data = {"timestamp": time.time(),
                         "confirmed_count": len(self._confirmed),
                         "node_count": node_count}
                return self._storage.save_json(
                    "kg_snapshots", "kg_state", data, versioned=True)
            except Exception as e:
                logger.debug("KG快照失败: %s", str(e)[:60])
        return None


__all__ = ["KGLearner", "CandidateFact"]
