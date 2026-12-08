# -*- coding: utf-8 -*-
"""
P47 统一价值吸收决策器（Value Absorber）——四层门编排

用户讨论固化：运行时产生的数据记忆"由谁来选有价值的部分"——
不是单一"自然选择"，而是**四层可审计机制共同选择**：

  门1 感知质量 validity   —— 数据真实/有效（非空/非纯 simulated 标注）
  门2 意义幻觉 meaning    —— 可理解/非幻觉（复用 HallucinationKanJudge，未训练 L8 跳过）
  门3 规律验证 regularity —— 符合世界规律（KG 实体命中率；KG 不可用 L8 跳过）
  门4 演化记忆 evidence  —— 值得保留（复用 P43 证据链：note_id/error 完整度）

汇总：absorb = 门1 且 (门2 过或跳过) 且 (门3 过或跳过) 且 (门4 过或跳过)。
默认 enabled=false（零回归：不过滤，next_batch 原行为不变）。
判定全程记录分数/原因/统计（L13 报告），吸收/淘汰可追溯（"为什么这条被吸收/被拒"）。

接入（realtime_training_data.py ≤5 行）：next_batch reflection 档取数后经
ValueAbsorber 判定，不通过则跳过该源（继续下一档/mock），L8 降级原路径。
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

logger = logging.getLogger("ValueAbsorber")


def _load_config() -> Dict[str, Any]:
    try:
        import yaml
        path = ""
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            path = _get_cfg("value_absorber", required=False) or ""
        except Exception as e:  # noqa: BLE001 — L8 路由不可用时回退直取
            logger.debug("_load_config 执行失败: %s", e)
            path = ""
        if not path:
            root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))
            path = os.path.join(root, "configs", "cognitive", "value_absorber.yaml")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("value_absorber", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("价值吸收配置读取失败(用缺省): %s", str(e)[:80])
    return {}


class ValueAbsorber:
    """统一价值吸收决策器（P47）— 四层门编排，配置驱动 + L8 + 审计"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.enabled = bool(cfg.get("enabled", False))
        self.threshold = float(cfg.get("threshold", 0.5))
        gates = cfg.get("gates", {}) or {}
        self.gates = {
            "validity": bool(gates.get("validity", True)),
            "meaning": bool(gates.get("meaning", True)),
            "regularity": bool(gates.get("regularity", True)),
            "evidence": bool(gates.get("evidence", True)),
        }
        self._stats = {"absorbed": 0, "rejected": 0, "skipped": 0}
        self.failed_reason: Optional[str] = None
        if not self.enabled:
            self.failed_reason = "value_absorber.enabled=false（默认关，零回归）"
        self.ok = True

    # ── 门1 感知质量：数据真实/有效 ──────────────────────────────────

    def _gate_validity(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        src = str(batch.get("_source", ""))
        text = batch.get("text") or ""
        if src == "none":
            return {"pass": False, "score": 0.0, "reason": "empty_source"}
        if not str(text).strip():
            return {"pass": False, "score": 0.1, "reason": "empty_text"}
        # 纯 simulated 标注（mock 兜底）不视为"真实有价值数据"（真实优先语义）
        if batch.get("_simulated") is True and src != "perception":
            return {"pass": False, "score": 0.2, "reason": "simulated_only"}
        return {"pass": True, "score": 1.0, "reason": "valid"}

    # ── 门2 意义幻觉：复用 HallucinationKanJudge（未训练/异常 → L8 跳过）──

    def _gate_meaning(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        try:
            from common.L4_0_engines.cognitive.hallucination_kan import (
                HallucinationKanJudge,
            )
            judge = HallucinationKanJudge()
            text = str(batch.get("text") or "")
            if not text.strip():
                return {"pass": False, "score": 0.0, "reason": "empty_text"}
            # 标准统计特征 → 幻觉 KAN 判定（非正则自嗨：判定由已训练判定器完成）
            chars = [c for c in text if c.strip()]
            uniq = len(set(chars)) / max(1, len(chars))
            cjk = sum(1 for c in chars if "\u4e00" <= c <= "\u9fff") / max(1, len(chars))
            feats = {
                "kg_hit_rate": self._kg_hit_rate(text),
                "memory_hit_rate": 0.0,
                "self_consistency": uniq,
                "syntactic_complexity": min(1.0, len(text) / 100.0) * cjk,
            }
            rep = judge.evaluate_claim(feats)
            if rep.get("verdict") in ("not_evaluable",):
                self._stats["skipped"] += 1
                return {"pass": True, "score": None, "reason": "judge_unavailable_l8",
                        "skipped": True}
            if not getattr(judge, "_trained", False):
                # 判定器未训练：规则基线不拦数据（框架先行不误杀，等训练后再拦截）
                self._stats["skipped"] += 1
                return {"pass": True, "score": None,
                        "reason": "judge_untrained_l8", "skipped": True}
            if rep.get("verdict") == "hallucination":
                return {"pass": False, "score": rep.get("p", 1.0),
                        "reason": "hallucination"}
            return {"pass": True, "score": 1.0 - rep.get("p", 0.0),
                    "reason": "grounded"}
        except Exception as e:  # noqa: BLE001 — L8 跳过该门
            self._stats["skipped"] += 1
            return {"pass": True, "score": None, "reason": f"judge_error_l8:{type(e).__name__}",
                    "skipped": True}

    # ── 门3 规律验证：KG 实体命中率（KG 不可用 → L8 跳过）────────────

    def _kg_hit_rate(self, text: str) -> float:
        try:
            from common.L3_0_base.models_cognitive.kg.graph import KnowledgeGraph
            kg = KnowledgeGraph.get_instance()
            ents = set(kg.query_entities() or [])
            if not ents:
                return 0.0
            hits = sum(1 for e in ents if e and str(e) in text)
            return min(1.0, hits / max(1, min(len(ents), 10)))
        except Exception as e:  # noqa: BLE001 — KG 不可用
            logger.warning("_kg_hit_rate 执行失败: %s", e)
            return 0.0

    def _gate_regularity(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        try:
            from common.L3_0_base.models_cognitive.kg.graph import KnowledgeGraph
            kg = KnowledgeGraph.get_instance()
            ents = set(kg.query_entities() or [])
            if not ents:
                self._stats["skipped"] += 1
                return {"pass": True, "score": None, "reason": "kg_empty_l8",
                        "skipped": True}
            text = str(batch.get("text") or "")
            hits = sum(1 for e in ents if e and str(e) in text)
            rate = min(1.0, hits / max(1, min(len(ents), 10)))
            return {"pass": rate >= 0.1, "score": rate, "reason": "kg_hit"}
        except Exception as e:  # noqa: BLE001 — L8 跳过该门
            self._stats["skipped"] += 1
            return {"pass": True, "score": None, "reason": f"kg_error_l8:{type(e).__name__}",
                    "skipped": True}

    # ── 门4 演化记忆：证据链完整度（复用 P43 note_id/error）─────────

    def _gate_evidence(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        kind = str(batch.get("_kind", ""))
        if kind != "reflection":
            return {"pass": True, "score": 1.0, "reason": "not_reflection"}
        text = str(batch.get("text") or "")
        # 反思文本含失败类别/目标/动作（P43 结构化）视为有证据链
        has_structure = any(k in text for k in ("目标:", "动作:", "失败类别:"))
        return {"pass": has_structure, "score": 1.0 if has_structure else 0.3,
                "reason": "evidence_chain" if has_structure else "no_evidence_structure"}

    # ── 主入口：四层门判定 ──────────────────────────────────────────

    def should_absorb(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """判定该数据是否值得进训练/记忆（enabled=false → 无条件吸收，零回归）

        Returns:
            {"absorb": bool, "scores": {...}, "reasons": {...}, "skipped_gates": [...]}
        """
        if not self.enabled:
            return {"absorb": True, "scores": {}, "reasons": {"reason": "disabled"},
                    "skipped_gates": []}
        if not isinstance(batch, dict):
            return {"absorb": True, "scores": {}, "reasons": {"reason": "non_dict_l8"},
                    "skipped_gates": []}
        scores, reasons, skipped = {}, {}, []
        gate_results: Dict[str, bool] = {}
        for name in ("validity", "meaning", "regularity", "evidence"):
            if not self.gates.get(name, True):
                skipped.append(name)
                continue
            try:
                rep = getattr(self, f"_gate_{name}")(batch)
            except Exception as e:  # noqa: BLE001 — L8 跳过该门
                rep = {"pass": True, "score": None,
                       "reason": f"gate_error_l8:{type(e).__name__}", "skipped": True}
            if rep.get("skipped"):
                skipped.append(name)
                continue
            scores[name] = rep.get("score")
            reasons[name] = rep.get("reason")
            gate_results[name] = bool(rep.get("pass", False))
        absorb = gate_results.get("validity", True) and all(gate_results.values())
        self._stats["absorbed" if absorb else "rejected"] += 1
        return {"absorb": absorb, "scores": scores, "reasons": reasons,
                "skipped_gates": skipped}

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "ValueAbsorber (P47)",
            "ok": self.ok,
            "enabled": self.enabled,
            "threshold": self.threshold,
            "gates": dict(self.gates),
            "stats": dict(self._stats),
            "failed_reason": self.failed_reason,
        }


def should_absorb(batch: Dict[str, Any]) -> Dict[str, Any]:
    """懒加载入口（补丁接线用）：默认实例，enabled=false 零回归"""
    try:
        return _get_instance().should_absorb(batch)
    except Exception as e:  # noqa: BLE001 — L8 原路径
        logger.warning("价值吸收判定降级(吸收): %s", str(e)[:80])
        return {"absorb": True, "scores": {}, "reasons": {"reason": "l8"},
                "skipped_gates": []}


_inst: Optional[ValueAbsorber] = None


def _get_instance() -> ValueAbsorber:
    global _inst
    if _inst is None:
        _inst = ValueAbsorber()
    return _inst


__all__ = ["ValueAbsorber", "should_absorb", "_get_instance"]
