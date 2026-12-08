# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
"""代码生成器 — 任务描述 + 认知状态 → Python代码。

三层策略:
  1. 规则模板 — 匹配已知模式 (循环/判断/函数/递归/列表)
  2. 记忆检索 — 从记忆中找相似任务的解法
  3. 认知生成 — 用认知状态调制生成参数 (复杂度/风格)
"""
import re
from typing import Dict, List, Optional, Tuple

from common.L1_0_definitions.types.programming_types import CodeTask

# 延迟导入避免循环依赖
from common.L4_0_engines.infra.code.learner.memory import CodeLearnerMemory


class CodeGenerator(BaseModule):
    """代码生成器 — 任务描述 + 认知状态 → Python代码"""

    TEMPLATES = {
        "fibonacci": {
            "keywords": ["斐波那契", "fibonacci", "fib"],
            "code": (
                "def fibonacci(n):\n"
                "    if n <= 1:\n"
                "        return n\n"
                "    a, b = 0, 1\n"
                "    for _ in range(n - 1):\n"
                "        a, b = b, a + b\n"
                "    return b\n"
            ),
            "concepts": ["loop_for", "function_def", "return"],
        },
        "factorial": {
            "keywords": ["阶乘", "factorial"],
            "code": (
                "def factorial(n):\n"
                "    if n <= 1:\n"
                "        return 1\n"
                "    return n * factorial(n - 1)\n"
            ),
            "concepts": ["function_def", "condition_if", "return", "recursion"],
        },
        "sum_list": {
            "keywords": ["求和", "总和", "数组求和", "列表求和", "sum", "累加"],
            "code": (
                "def sum_list(numbers):\n"
                "    total = 0\n"
                "    for num in numbers:\n"
                "        total += num\n"
                "    return total\n"
            ),
            "concepts": ["loop_for", "function_def", "return"],
        },
        "max_min": {
            "keywords": ["最大值", "最小值", "max", "min", "极值"],
            "code": (
                "def find_max(numbers):\n"
                "    if not numbers:\n"
                "        return None\n"
                "    max_val = numbers[0]\n"
                "    for num in numbers:\n"
                "        if num > max_val:\n"
                "            max_val = num\n"
                "    return max_val\n"
            ),
            "concepts": ["function_def", "loop_for", "condition_if", "return"],
        },
        "is_prime": {
            "keywords": ["质数", "素数", "prime", "is prime"],
            "code": (
                "def is_prime(n):\n"
                "    if n < 2:\n"
                "        return False\n"
                "    for i in range(2, int(n ** 0.5) + 1):\n"
                "        if n % i == 0:\n"
                "            return False\n"
                "    return True\n"
            ),
            "concepts": ["function_def", "loop_for", "condition_if", "return"],
        },
        "reverse_string": {
            "keywords": ["反转", "倒序", "reverse string", "翻转"],
            "code": (
                "def reverse_string(s):\n"
                "    return s[::-1]\n"
            ),
            "concepts": ["function_def", "return"],
        },
        "count_chars": {
            "keywords": ["字符计数", "统计", "count", "频率"],
            "code": (
                "def count_chars(s):\n"
                "    counts = {}\n"
                "    for ch in s:\n"
                "        counts[ch] = counts.get(ch, 0) + 1\n"
                "    return counts\n"
            ),
            "concepts": ["function_def", "loop_for", "return"],
        },
        "binary_search": {
            "keywords": ["二分查找", "二分搜索", "binary search"],
            "code": (
                "def binary_search(arr, target):\n"
                "    left, right = 0, len(arr) - 1\n"
                "    while left <= right:\n"
                "        mid = (left + right) // 2\n"
                "        if arr[mid] == target:\n"
                "            return mid\n"
                "        elif arr[mid] < target:\n"
                "            left = mid + 1\n"
                "        else:\n"
                "            right = mid - 1\n"
                "    return -1\n"
            ),
            "concepts": ["function_def", "loop_while", "condition_if", "return"],
        },
    }

    def __init__(self, memory: Optional[CodeLearnerMemory] = None):
        self._memory = memory
        self._confidence = 1.0
        self._energy = 0.7
        self._entropy = 0.2

    def set_cognitive_state(self, energy: float, entropy: float) -> None:
        self._energy = max(0.0, min(1.0, energy))
        self._entropy = max(0.0, min(1.0, entropy))

    def generate(self, task: CodeTask,
                 cognitive_state: Optional[Dict[str, float]] = None,
                 attempt_number: int = 1) -> Tuple[str, float]:
        """生成代码。

        策略:
          1. 先查规则模板
          2. 再查记忆库
          3. 使用空模板填充 (认知状态调制参数)

        Returns:
            (code, confidence)
        """
        if cognitive_state:
            self.set_cognitive_state(
                cognitive_state.get("energy", 0.7),
                cognitive_state.get("entropy", 0.2))

        desc_lower = task.description.lower()

        for name, tmpl in self.TEMPLATES.items():
            for kw in tmpl["keywords"]:
                if kw.lower() in desc_lower:
                    code = self._adapt_template(
                        tmpl["code"], task, attempt_number)
                    return code, 0.95

        if self._memory:
            similar = self._memory.retrieve_similar(task.description, top_k=1)
            if similar:
                adapted = self._adapt_code(
                    similar[0].code, task, attempt_number)
                return adapted, 0.80

        code = self._generate_from_scratch(task, attempt_number)
        return code, 0.40

    def _adapt_template(self, template: str, task: CodeTask,
                        attempt: int) -> str:
        code = template
        if task.function_name and "def " in code:
            code = re.sub(
                r'def\s+\w+', f'def {task.function_name}', code)
        return code

    def _adapt_code(self, code: str, task: CodeTask,
                    attempt: int) -> str:
        if task.function_name:
            code = re.sub(
                r'def\s+\w+', f'def {task.function_name}', code)
        return code

    def _generate_from_scratch(self, task: CodeTask,
                               attempt: int) -> str:
        name = task.function_name or "solution"
        lines = [f"def {name}(data):"]

        if self._entropy < 0.3:
            lines.append("    result = None")
            lines.append("    return result")
        elif self._energy > 0.7:
            lines.append("    for item in data:")
            lines.append("        pass")
            lines.append("    return None")
        else:
            lines.append("    pass")
            lines.append("    return None")

        return "\n".join(lines)
