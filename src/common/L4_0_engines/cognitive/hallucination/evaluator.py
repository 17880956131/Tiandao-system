# -*- coding: utf-8 -*-
"""
语言幻觉率评估器（Phase 10-补丁9 P0-3）

生成文本的事实一致性评估：断言提取 → 三维度比对 → 幻觉率。

- 断言提取：规则模式（"X是Y"/"X有Y"/"X能Y"/"X位于Y"），subject 限定已知实体表
- 三维度：
  ①KG 事实一致性：断言 vs 知识图谱三元组（KG 明确冲突=幻觉；无关系=unknown 不误报）
  ②记忆一致性：断言 vs 记忆检索回填（MemoryRecall 补丁2，弱支持；不可用跳过）
  ③文本自洽性：同一实体同谓词的断言内部矛盾（X是A 且 X是B，A≠B → 幻觉）
- 幻觉率 = 幻觉断言数 / (一致断言数 + 幻觉断言数)；unknown 不计入分母（保守，防误报）
- verdict 分级：<0.1 可信 / <0.3 一般 / ≥0.3 高幻觉 / 无可评估断言=not_evaluable

审计背景：现有幻觉检测（hallucination_detection.py）是空间场景硬编码映射，
非语言生成事实一致性——本评估器提供语言幻觉率可量化框架。
L8：维度不可用 → 跳过该维度（至少一个维度可用才评估）；L13：激活报告。
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("tiandao.hallucination_evaluator")


def _load_config() -> Dict[str, Any]:
    try:
        from common.L1_0_definitions.config.manager import get_config
        cfg = get_config("language_hallucination")
        if isinstance(cfg, dict):
            return cfg.get("language_hallucination", {}) or cfg
    except Exception as e:
        logger.warning("_load_config 执行失败: %s", e)
    return {}


# 常见实体词表（KG 不可用时仍可评估；与 KG 节点表并集）
_COMMON_ENTITIES = [
    "苹果", "石头", "鱼", "鸟", "水", "太阳", "地球", "月亮", "树",
    "汽车", "手机", "书", "椅子", "桌子", "云", "雨", "火", "空气",
    "人", "猫", "狗", "老虎", "狮子", "大象", "鲸鱼", "企鹅", "蛇",
    "机器人", "飞机", "轮船", "火车", "电脑", "电池", "黄金", "铁",
]

# 谓词 → KG 关系关键词候选
_PREDICATE_RELATIONS = {
    "is": ["is_a", "类型", "属于", "是"],
    "has": ["has_part", "属性", "拥有", "包含", "有"],
    "can": ["能力", "可以", "能"],
    "located": ["位于", "位置", "在"],
}

# 断言正则（subject 限实体表，object 限短词；subject 1-6 字符支持单字实体如"鱼/水"）
_CLAIM_PATTERNS = [
    (r"([\u4e00-\u9fa5A-Za-z]{1,6})是([\u4e00-\u9fa5A-Za-z0-9]{1,12})", "is"),
    (r"([\u4e00-\u9fa5A-Za-z]{1,6})有([\u4e00-\u9fa5A-Za-z0-9]{1,12})", "has"),
    (r"([\u4e00-\u9fa5A-Za-z]{1,6})(?:能|可以|会)([\u4e00-\u9fa5A-Za-z0-9]{1,12})", "can"),
    (r"([\u4e00-\u9fa5A-Za-z]{1,6})位于([\u4e00-\u9fa5A-Za-z0-9]{1,12})", "located"),
]


class LanguageHallucinationEvaluator(BaseSingleton):
    """语言幻觉率评估器（单例）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or _load_config()
        self.ok = bool(cfg.get("enabled", True))
        self.kg_enabled = bool(cfg.get("kg_enabled", True))
        self.memory_enabled = bool(cfg.get("memory_enabled", True))
        self.self_consistency_enabled = bool(cfg.get("self_consistency_enabled", True))
        self._kg = None
        self._memory = None
        self._entity_set: set = set(_COMMON_ENTITIES)
        # 知识图谱（L8）
        if self.kg_enabled:
            try:
                from common.L3_0_base.models_cognitive.kg.graph import KnowledgeGraph
                kg = KnowledgeGraph()
                kg.initialize()
                self._kg = kg
                try:
                    nodes = kg.get_all_nodes() or []
                    self._entity_set |= {str(n) for n in nodes[:500]}
                except Exception as e:
                    logger.warning("_on_init 执行失败: %s", e)
                logger.info("语言幻觉率评估: KG 接入(%d 实体, %d 三元组)",
                            len(self._entity_set), self._kg_count_edges())
            except Exception as e:  # noqa: BLE001 — L8
                logger.debug("语言幻觉率评估: KG 不可用(跳过维度): %s", e)
                self._kg = None
        # 记忆检索（补丁2，L8）
        if self.memory_enabled:
            try:
                from common.L4_0_engines.cognitive.memory_recall import MemoryRecall
                self._memory = MemoryRecall.get_instance()
            except Exception as e:  # noqa: BLE001 — L8
                logger.debug("语言幻觉率评估: 记忆检索不可用(跳过维度): %s", e)
                self._memory = None
        self._stats: Dict[str, int] = {"evaluate": 0, "claims": 0,
                                       "hallucinated": 0, "consistent": 0,
                                       "not_evaluable": 0}
        logger.info("语言幻觉率评估器激活: kg=%s memory=%s self_consistency=%s",
                    self.kg_enabled and self._kg is not None,
                    self.memory_enabled and self._memory is not None,
                    self.self_consistency_enabled)

    def _kg_count_edges(self) -> int:
        try:
            return len(self._kg.get_all_edges() or [])
        except Exception as e:
            logger.warning("_kg_count_edges 执行失败: %s", e)
            return 0

    # ── 断言提取 ──

    def _extract_claims(self, text: str) -> List[Tuple[str, str, str]]:
        claims = []
        for pattern, pred in _CLAIM_PATTERNS:
            for m in re.finditer(pattern, text):
                subj, obj = m.group(1), m.group(2)
                if subj in self._entity_set:
                    claims.append((subj, pred, obj))
        # 去重
        seen = set()
        uniq = []
        for c in claims:
            if c in seen:
                continue
            seen.add(c)
            uniq.append(c)
        return uniq

    # ── 维度比对 ──

    def _kg_check(self, subj: str, pred: str, obj: str) -> Tuple[str, str]:
        """返回 (verdict, detail)：consistent / hallucinated / unknown"""
        if self._kg is None:
            return "unknown", "kg_unavailable"
        try:
            edges = self._kg.get_edges(subj) or []
            rel_kws = _PREDICATE_RELATIONS.get(pred, [])
            # get_edges 返回 (source, target, relation, attrs)
            for src, tgt, rel, _attrs in edges:
                rel_s = str(rel)
                if any(k in rel_s for k in rel_kws):
                    tgt_s = str(tgt)
                    if tgt_s == obj:
                        return "consistent", f"KG:{rel_s}={tgt_s}"
                    return "hallucinated", f"KG:{rel_s}={tgt_s}≠{obj}"
            return "unknown", f"KG无{subj}的{rel_kws}关系"
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("幻觉率 KG 比对降级: %s", e)
            return "unknown", "kg_check_failed"

    def _memory_check(self, subj: str, obj: str) -> str:
        """弱支持：记忆中检索到 subject+object → consistent；否则 unknown（不误报）"""
        if self._memory is None:
            return "unknown"
        try:
            res = self._memory.recall(subj, top_k=3)
            texts = res.get("memories") or res.get("items") or res.get("results") or []
            for t in texts:
                t_s = str(t) if not isinstance(t, dict) else str(t.get("text", ""))
                if subj in t_s and obj in t_s:
                    return "consistent"
            return "unknown"
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("幻觉率记忆比对降级: %s", e)
            return "unknown"

    def _self_consistency_check(self, claims: List[Tuple[str, str, str]]) -> List[str]:
        """同一实体同谓词多对象 → 内部矛盾（幻觉断言）"""
        contradictions = []
        by_key: Dict[Tuple[str, str], set] = {}
        pred_words = {"is": "是", "has": "有", "can": "能", "located": "位于"}
        for subj, pred, obj in claims:
            by_key.setdefault((subj, pred), set()).add(obj)
        for (subj, pred), objs in by_key.items():
            if len(objs) > 1:
                objs_l = sorted(objs)
                word = pred_words.get(pred, pred)
                for i in range(1, len(objs_l)):
                    contradictions.append(
                        f"{subj}{word}{objs_l[i]}（与'{subj}{word}{objs_l[0]}'矛盾）")
        return contradictions

    # ── 主接口 ──

    def evaluate(self, generated_text: str,
                 question: Optional[str] = None) -> Dict[str, Any]:
        """评估生成文本幻觉率。"""
        self._stats["evaluate"] += 1
        text = generated_text or ""
        claims = self._extract_claims(text)
        self._stats["claims"] += len(claims)
        if not claims:
            self._stats["not_evaluable"] += 1
            return {
                "hallucination_rate": None,
                "verdict": "not_evaluable",
                "total_claims": 0,
                "consistent_claims": [],
                "hallucinated_claims": [],
                "unknown_claims": [],
                "dimensions": {},
                "reason": "无可评估断言（无已知实体断言或文本过短）",
            }

        consistent, hallucinated, unknown = [], [], []
        dim_kg = {"checked": 0, "consistent": 0, "hallucinated": 0, "unknown": 0}
        dim_memory = {"checked": 0, "consistent": 0}
        for subj, pred, obj in claims:
            kg_v, kg_d = self._kg_check(subj, pred, obj)
            dim_kg["checked"] += 1
            if kg_v == "consistent":
                dim_kg["consistent"] += 1
            elif kg_v == "hallucinated":
                dim_kg["hallucinated"] += 1
            else:
                dim_kg["unknown"] += 1
            mem_v = self._memory_check(subj, obj)
            if mem_v == "consistent":
                dim_memory["checked"] += 1
                dim_memory["consistent"] += 1
            # 综合判定：KG 冲突=幻觉；KG 一致或记忆支持=一致；否则 unknown
            if kg_v == "hallucinated":
                hallucinated.append({"claim": f"{subj}{pred}{obj}", "detail": kg_d})
            elif kg_v == "consistent" or mem_v == "consistent":
                consistent.append({"claim": f"{subj}{pred}{obj}",
                                   "detail": kg_d if kg_v == "consistent" else "记忆支持"})
            else:
                unknown.append({"claim": f"{subj}{pred}{obj}", "detail": kg_d})

        # 自洽性维度
        contradictions = self._self_consistency_check(claims) if self.self_consistency_enabled else []
        dim_self = {"contradictions": contradictions}
        for c in contradictions:
            # 将自相矛盾的断言计入幻觉（若尚未计入）
            hallucinated.append({"claim": c, "detail": "文本自相矛盾"})

        n_judged = len(consistent) + len(hallucinated)
        rate = None
        if n_judged > 0:
            rate = round(len(hallucinated) / n_judged, 4)
            self._stats["hallucinated"] += len(hallucinated)
            self._stats["consistent"] += len(consistent)

        if rate is None:
            verdict = "not_evaluable"
        elif rate < 0.1:
            verdict = "reliable"
        elif rate < 0.3:
            verdict = "general"
        else:
            verdict = "highly_hallucinated"

        return {
            "hallucination_rate": rate,
            "verdict": verdict,
            "total_claims": len(claims),
            "consistent_claims": consistent,
            "hallucinated_claims": hallucinated,
            "unknown_claims": unknown,
            "dimensions": {
                "kg": dim_kg if self._kg is not None else {"skipped": "kg_unavailable"},
                "memory": dim_memory if self._memory is not None else {"skipped": "memory_unavailable"},
                "self_consistency": dim_self if self.self_consistency_enabled else {"skipped": "disabled"},
            },
        }

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "LanguageHallucinationEvaluator (Phase 10-补丁9 P0-3)",
            "ok": self.ok,
            "active": self.ok,
            "kg_ok": self._kg is not None,
            "memory_ok": self._memory is not None,
            "entity_count": len(self._entity_set),
            "stats": dict(self._stats),
            "detail": ("KG事实+记忆+自洽三维度"
                       if self._kg and self._memory
                       else "部分维度降级（L8）"),
        }
