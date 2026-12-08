# -*- coding: utf-8 -*-
"""推理引擎 — 认知子模块

负责逻辑推理、因果推断、演绎归纳等高级认知功能。
继承 BaseModule，通过 cognitive/__init__.py 统一导入。
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

from common.L3_0_base import BaseModule


class ReasoningEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。ReasoningEngine(L4)是认知推理引擎，演绎+归纳+溯因+类比+因果五种推理模式。与systems/tianshu中的ReasoningEngine同名但功能不同，此为L4认知推理层实现。)

    支持:
      - 演绎推理 (deductive)
      - 归纳推理 (inductive)
      - 溯因推理 (abductive)
      - 类比推理 (analogical)
      - 因果推理 (causal)
    """

    def __init__(self):
        super().__init__()
        self._mode = "deductive"
        self._knowledge_base: Dict[str, Any] = {}
        self._inference_history: List[Dict[str, Any]] = []

    def reason(self, premises, mode: str = "deductive"):
        """执行推理

        Args:
            premises: 推理前提 (dict/list/state)
            mode: 推理模式 (deductive/inductive/abductive/analogical/causal)

        Returns:
            推理结果 dict
        """
        self._mode = mode
        try:
            if mode == "deductive":
                return self._deductive_reasoning(premises)
            elif mode == "inductive":
                return self._inductive_reasoning(premises)
            elif mode == "abductive":
                return self._abductive_reasoning(premises)
            elif mode == "analogical":
                return self._analogical_reasoning(premises)
            elif mode == "causal":
                return self._causal_reasoning(premises)
            else:
                return self._deductive_reasoning(premises)
        except Exception as e:
            return {
                "success": False,
                "mode": mode,
                "error": str(e),
                "conclusion": None,
                "confidence": 0.0,
            }

    def infer(self, facts, rules):
        """基于事实和规则进行推断

        Args:
            facts: 已知事实
            rules: 推理规则

        Returns:
            推断结果
        """
        try:
            if isinstance(facts, dict) and isinstance(rules, list):
                conclusions = []
                for rule in rules:
                    if isinstance(rule, dict):
                        condition = rule.get("condition", {})
                        conclusion = rule.get("conclusion", "")
                        if self._match_condition(condition, facts):
                            conclusions.append(conclusion)
                return {
                    "success": True,
                    "conclusions": conclusions,
                    "num_matches": len(conclusions),
                }
            return {
                "success": False,
                "error": "facts 和 rules 格式不正确",
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
            }

    def _deductive_reasoning(self, premises) -> Dict[str, Any]:
        """演绎推理: 从一般到特殊"""
        if isinstance(premises, dict):
            facts = premises
        elif isinstance(premises, (list, tuple)):
            facts = {"observations": list(premises)}
        else:
            facts = {"input": str(premises)}

        self._knowledge_base.update(facts)

        result = {
            "success": True,
            "mode": "deductive",
            "conclusion": self._generate_conclusion(facts),
            "confidence": 0.7,
            "evidence_count": len(facts),
        }
        self._inference_history.append(result)
        return result

    def _inductive_reasoning(self, premises) -> Dict[str, Any]:
        """归纳推理: 从特殊到一般"""
        observations = []
        if isinstance(premises, dict):
            observations = list(premises.values())
        elif isinstance(premises, (list, tuple)):
            observations = list(premises)
        else:
            observations = [premises]

        result = {
            "success": True,
            "mode": "inductive",
            "conclusion": self._generalize(observations),
            "confidence": min(0.9, 0.3 + len(observations) * 0.1),
            "sample_count": len(observations),
        }
        self._inference_history.append(result)
        return result

    def _abductive_reasoning(self, premises) -> Dict[str, Any]:
        """溯因推理: 从结果到原因"""
        if isinstance(premises, dict):
            observation = premises.get("observation", premises)
            possible_causes = premises.get("possible_causes", [])
        else:
            observation = str(premises)
            possible_causes = ["internal_factor", "external_factor"]

        result = {
            "success": True,
            "mode": "abductive",
            "best_explanation": possible_causes[0] if possible_causes else "unknown",
            "confidence": 0.5,
            "observation": str(observation)[:100],
        }
        self._inference_history.append(result)
        return result

    def _analogical_reasoning(self, premises) -> Dict[str, Any]:
        """类比推理"""
        if isinstance(premises, dict):
            source = premises.get("source", {})
            target = premises.get("target", {})
        else:
            source = {"description": str(premises)}
            target = {}

        result = {
            "success": True,
            "mode": "analogical",
            "analogy_valid": bool(source and target),
            "confidence": 0.6,
            "source_domain": str(source)[:50],
        }
        self._inference_history.append(result)
        return result

    def _causal_reasoning(self, premises) -> Dict[str, Any]:
        """因果推理"""
        if isinstance(premises, dict):
            cause = premises.get("cause", "")
            effect = premises.get("effect", "")
        else:
            cause = str(premises)
            effect = ""

        result = {
            "success": True,
            "mode": "causal",
            "causal_relation": {"cause": str(cause)[:50], "effect": str(effect)[:50]},
            "confidence": 0.65,
        }
        self._inference_history.append(result)
        return result

    def _match_condition(self, condition: Dict[str, Any], facts: Dict[str, Any]) -> bool:
        """检查条件是否匹配事实"""
        for key, value in condition.items():
            if key not in facts:
                return False
            if facts[key] != value:
                return False
        return True

    def _generate_conclusion(self, facts: Dict[str, Any]) -> str:
        """生成结论"""
        if not facts:
            return "信息不足，无法得出结论"

        fact_count = len(facts)
        if fact_count <= 2:
            return "初步判断：基于有限信息的推断"
        elif fact_count <= 5:
            return "中度信心：基于多条证据的推理"
        else:
            return "高度信心：基于充分证据的结论"

    def _generalize(self, observations: List[Any]) -> str:
        """从观察中归纳"""
        if not observations:
            return "无观察数据"
        if len(observations) == 1:
            return "基于单一观察的初步归纳"
        return f"基于 {len(observations)} 次观察的归纳结论"

    def get_stats(self) -> Dict[str, Any]:
        """获取推理统计"""
        return {
            "mode": self._mode,
            "total_inferences": len(self._inference_history),
            "knowledge_base_size": len(self._knowledge_base),
            "recent_results": self._inference_history[-3:],
        }

    def reset(self):
        """重置推理引擎"""
        self._knowledge_base.clear()
        self._inference_history.clear()
        self._mode = "deductive"
