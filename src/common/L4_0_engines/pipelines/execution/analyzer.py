# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
"""执行结果分析器 — 错误分类, 修正建议, 认知影响。

分类:
  - SyntaxError  → 语法错误, 缺少冒号/括号等
  - NameError    → 未定义变量/函数名
  - TypeError    → 类型不匹配
  - ValueError   → 值不合法
  - IndexError   → 索引越界
  - ZeroDivision → 除零
  - Timeout      → 无限循环
  - WrongOutput  → 逻辑错误 (输出不匹配预期)
"""
import time
from typing import Any, Dict, List

from common.L1_0_definitions.types.programming_types import ExecutionResult
import logging
_logger = logging.getLogger(__name__)


class ExecutionAnalyzer(BaseModule):
    """执行结果分析器 — 错误分类, 修正建议, 认知影响"""

    ERROR_PATTERNS = {
        "SyntaxError": {
            "patterns": ["SyntaxError", "invalid syntax", "unexpected EOF",
                         "EOL while scanning"],
            "fix_hint": "检查语法: 是否缺少冒号/括号/引号?",
            "confidence_penalty": -0.15,
        },
        "NameError": {
            "patterns": ["NameError", "is not defined"],
            "fix_hint": "变量或函数未定义, 检查拼写或导入",
            "confidence_penalty": -0.10,
        },
        "TypeError": {
            "patterns": ["TypeError"],
            "fix_hint": "类型不匹配: 检查操作数的类型",
            "confidence_penalty": -0.08,
        },
        "ValueError": {
            "patterns": ["ValueError"],
            "fix_hint": "值不合法: 检查参数值范围",
            "confidence_penalty": -0.08,
        },
        "IndexError": {
            "patterns": ["IndexError", "list index out of range"],
            "fix_hint": "索引越界: 检查列表/字符串长度",
            "confidence_penalty": -0.05,
        },
        "ZeroDivisionError": {
            "patterns": ["ZeroDivisionError", "division by zero"],
            "fix_hint": "除零错误: 添加分母非零检查",
            "confidence_penalty": -0.05,
        },
        "Timeout": {
            "patterns": ["timed out", "timeout", "执行超时"],
            "fix_hint": "代码运行超时: 检查是否存在无限循环",
            "confidence_penalty": -0.20,
        },
        "SecurityBlocked": {
            "patterns": ["禁止的操作", "security"],
            "fix_hint": "代码包含不安全的操作, 请使用安全替代方案",
            "confidence_penalty": -0.30,
        },
        "WrongOutput": {
            "patterns": [],
            "fix_hint": "输出与预期不符: 检查算法逻辑",
            "confidence_penalty": -0.10,
        },
    }

    IMPORT_ERROR_PATTERNS = {
        "no_module": (r"No module named '(\w+)'", "缺少模块 {}, 考虑用纯Python实现"),
        "cannot_import": (r"cannot import name '(\w+)'", "无法导入 {}, 检查导入语句"),
    }

    def __init__(self):
        self._error_history: List[Dict[str, Any]] = []

    def analyze(self, result: ExecutionResult,
                expected_output: Any = None) -> Dict[str, Any]:
        """分析执行结果, 返回错误分类+修正建议+认知影响。

        Returns:
            {error_category, fix_hint, confidence_impact, cognitive_effect, severity}
        """
        if result.is_correct and result.success:
            expected_match = True
            if expected_output is not None and result.return_value is not None:
                expected_match = self._check_output_match(
                    result.return_value, expected_output)

            analysis = {
                "error_category": "None",
                "fix_hint": "",
                "confidence_impact": 0.0,
                "cognitive_effect": {"energy": +0.05, "entropy": -0.02},
                "severity": "none",
                "output_correct": expected_match,
            }
            if not expected_match:
                analysis["error_category"] = "WrongOutput"
                analysis["fix_hint"] = self.ERROR_PATTERNS["WrongOutput"]["fix_hint"]
                analysis["confidence_impact"] = -0.10
                analysis["cognitive_effect"] = {"entropy": +0.10}
                analysis["severity"] = "warning"
            return analysis

        error_str = (
            (result.error_type or "") + " "
            + (result.error_message or "") + " "
            + (result.stderr or ""))

        for category, info in self.ERROR_PATTERNS.items():
            if category == "WrongOutput":
                continue
            for pattern in info["patterns"]:
                if pattern.lower() in error_str.lower():
                    analysis = {
                        "error_category": category,
                        "fix_hint": info["fix_hint"],
                        "confidence_impact": info["confidence_penalty"],
                        "cognitive_effect": {
                            "energy": -0.05,
                            "entropy": +0.10,
                            "attention": +0.15,
                        },
                        "severity": (
                            "critical" if category in ("SecurityBlocked",)
                            else "error"),
                    }
                    self._error_history.append({
                        "category": category,
                        "message": error_str[:100],
                        "timestamp": time.time(),
                    })
                    return analysis

        if result.is_timeout:
            info = self.ERROR_PATTERNS["Timeout"]
            return {
                "error_category": "Timeout",
                "fix_hint": info["fix_hint"],
                "confidence_impact": info["confidence_penalty"],
                "cognitive_effect": {"energy": -0.10, "entropy": +0.05},
                "severity": "error",
            }

        return {
            "error_category": "Unknown",
            "fix_hint": "未知错误, 请检查代码逻辑",
            "confidence_impact": -0.10,
            "cognitive_effect": {"energy": -0.02, "entropy": +0.15},
            "severity": "unknown",
        }

    def _check_output_match(self, actual: Any, expected: Any) -> bool:
        if actual == expected:
            return True
        try:
            if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
                return list(actual) == list(expected)
        except Exception as e:
            _logger.warning("_check_output_match 执行失败: %s", e)
        return False

    def get_error_stats(self) -> Dict[str, int]:
        stats: Dict[str, int] = {}
        for rec in self._error_history:
            cat = rec["category"]
            stats[cat] = stats.get(cat, 0) + 1
        return stats

    def common_fix_hint(self) -> str:
        stats = self.get_error_stats()
        if not stats:
            return "暂无明显错误模式"
        most = max(stats, key=stats.get)
        return self.ERROR_PATTERNS.get(most, {}).get("fix_hint", "检查代码")
