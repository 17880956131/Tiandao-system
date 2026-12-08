
from __future__ import annotations

from common.L1_0_definitions.types.desktop.ponytail_types import PonytailIntensity
from common.L3_0_base import BaseModule

import hashlib
import logging
import re
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np


logger = logging.getLogger(__name__)


PONYTAIL_RULE_PROMPT = """
## Ponytail — 你不需要写那么多代码

在生成任何代码之前，按顺序问自己这6个问题，停在第一个答案为"是"的阶梯上：

1. **真的需要写代码吗？** (YAGNI) → 否: 跳过, 不写任何代码
2. **标准库有现成的吗？** → 是: 用标准库
3. **运行平台有原生功能吗？** → 是: 用原生功能 (如 <input type="date">)
4. **已安装的依赖能满足需求吗？** → 是: 调用已有依赖
5. **能否用一行代码解决？** → 是: 输出一行代码
6. **只有这时：实现最少必要代码** (Minimum Viable Code)

规则:
- 禁止过度抽象 (Factory/Builder/Manager/Wrapper)
- 禁止未使用的 import
- 禁止冗余的类型注解 (Python 3.9+ 用内置类型)
- 禁止为了"未来可能"而写的代码 (YAGNI)
- 如果删掉了功能，在代码中用 `ponytail:` 注释标注升级路径
- 信任边界验证、数据安全处理、可访问性永远不要省略
"""

PONYTAIL_RULE_ULTRA = PONYTAIL_RULE_PROMPT + """
ULTRA 模式额外规则:
- 删除所有 TODO 注释
- 删除所有 debug 日志
- 删除所有 pass 语句（除非必要）
- 删除所有单行空函数
- 如果一个类只有一个方法，改为函数
- 如果一个模块只有一个导出，考虑内联
"""

PONYTAIL_RULE_LITE = """
## Ponytail Lite — 温和精简

只应用基础规则:
- 删除未使用的 import
- 合并简单 if/return 为单行
- 用标准库替代常见第三方依赖
- 不要为了精简而牺牲可读性
"""


@dataclass
class PonytailFilterResult:
    task_id: str = ""
    original_code: str = ""
    filtered_code: str = ""
    intensity: PonytailIntensity = PonytailIntensity.FULL
    rung_reached: int = 5
    findings: List[Dict[str, Any]] = field(default_factory=list)
    original_tokens: int = 0
    filtered_tokens: int = 0
    token_reduction_pct: float = 0.0
    original_lines: int = 0
    filtered_lines: int = 0
    line_reduction_pct: float = 0.0
    ponytail_comments: List[str] = field(default_factory=list)
    audit_ms: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "task_id": self.task_id,
            "intensity": self.intensity.value,
            "rung": self.rung_reached,
            "n_findings": len(self.findings),
            "tokens": {
                "original": self.original_tokens,
                "filtered": self.filtered_tokens,
                "reduction_pct": round(self.token_reduction_pct * 100, 1),
            },
            "lines": {
                "original": self.original_lines,
                "filtered": self.filtered_lines,
                "reduction_pct": round(self.line_reduction_pct * 100, 1),
            },
            "comments": self.ponytail_comments[:5],
            "audit_ms": round(self.audit_ms, 1),
        }


_IMPORT_CLEANUP = [
    (r"from typing import (List|Dict|Tuple|Set|Optional|Union)\s*\n", "", "built-in types"),
    (r"from collections import OrderedDict\n", "", "dict preserves order (3.7+)"),
    (r"import pickle\n", "", "use json/shelve"),
    (r"from typing import (Any|Callable)\s*\n", "from typing import Any, Callable\n", "keep essential"),
]

_PASS_REMOVAL = [
    (r"^(\s*)pass\s*$", r"\1", "empty pass"),
    (r"^(\s*)\.\.\.\s*$", r"\1", "empty ellipsis"),
]

_DEAD_CODE = [
    (r"^(\s*)# TODO.*\n", "", "stale TODO"),
    (r"^(\s*)logger\.debug\(.*\)\s*\n\s*return", r"\1return", "debug before return"),
]

_ONE_LINE_SIMPLIFICATIONS = [
    (r"^(\s*)if (.*):\s*\n\1\s+return True\s*\n\1return False",
     r"\1return \2", "if→return"),
    (r"^(\s*)if (.*):\s*\n\1\s+return False\s*\n\1return True",
     r"\1return not (\2)", "if→not return"),
    (r"^(\s*)if (\w+) is not None:\s*\n\1\s+return \2\s*\n\1return None",
     r"\1return \2", "if x is not None→return x"),
]

_FUNC_COLLAPSE = [
    (r"^(\s*)def (\w+)\(self\):\s*\n\1\s+return self\._(\w+)\s*\n",
     r"", "single-return method"),
    (r"^(\s*)def (\w+)\(self, (\w+)\):\s*\n\1\s+self\.(\w+) = \3\s*\n",
     r"", "single-assign setter"),
]


class TaskBuilderPonytailFilter(BaseModule):

    _tiandao_meta = {
        "name": "tiangong_ponytail_filter",
        "brain_region": "cerebellar_optimization",
        "brain_function": "小脑优化区 — 代码精简与优化过滤",
        "role": "auxiliary",
        "trainable": False,
        "call_method": "filter_code",
        "description": "代码精简过滤器，优化代码体积和可读性",
    }

    def __init__(self, simplification_ladder: Any = None,
                   default_intensity: PonytailIntensity = PonytailIntensity.FULL):
        super().__init__(name="tiangong_ponytail_filter")
        self._ladder = simplification_ladder
        self.default_intensity = default_intensity
        self._filter_history: List[PonytailFilterResult] = []
        self._total_filters = 0
        self._cumulative_token_savings = 0
        self._cumulative_line_savings = 0

        self._result_cache: Dict[str, PonytailFilterResult] = {}
        self._cache_max_size = 128
        self._cache_order: deque = deque()

        if self._ladder is None:
            try:
                from common.L2_0_tools.engines_toolkit.simplifier import CodeSimplificationLadder
                self._ladder = CodeSimplificationLadder()
            except ImportError as e:
                logger.debug("__init__ 执行失败: %s", e)

    def _cache_key(self, text: str, mode: PonytailIntensity) -> str:
        raw = f"{text[:200]}|{len(text)}|{mode.value}"
        return hashlib.md5(raw.encode()).hexdigest()

    def clear_cache(self) -> int:
        n = len(self._result_cache)
        self._result_cache.clear()
        self._cache_order.clear()
        return n

    def get_rule_prompt(self, intensity: PonytailIntensity = None) -> str:
        mode = intensity or self.default_intensity
        if mode == PonytailIntensity.ULTRA:
            return PONYTAIL_RULE_ULTRA
        if mode == PonytailIntensity.FULL:
            return PONYTAIL_RULE_PROMPT
        if mode == PonytailIntensity.LITE:
            return PONYTAIL_RULE_LITE
        return ""

    def filter_code(self, code: str, task_id: str = "",
                       intensity: PonytailIntensity = None) -> PonytailFilterResult:
        mode = intensity or self.default_intensity

        cache_key = self._cache_key(code, mode)
        if cache_key in self._result_cache:
            return self._result_cache[cache_key]

        self._total_filters += 1
        tid = task_id or hashlib.md5(
            f"{code[:100]}_{time.time_ns()}".encode(),
        ).hexdigest()[:12]
        t0 = time.time() * 1000

        if mode == PonytailIntensity.OFF:
            return self._passthrough(code, tid, mode, t0)

        findings: List[Dict] = []
        filtered = code
        ponytail_comments: List[str] = []

        original_tokens = self._count_tokens(code)
        original_lines = len(code.split("\n"))

        if self._ladder:
            rung, ladder_findings = self._ladder.climb_ladder(code, tid)
            for f in ladder_findings:
                findings.append({
                    "rung": int(f.rung), "line": f.line_number,
                    "category": f.category, "issue": f.issue[:100],
                    "simplification": f.simplification[:100],
                })

        filtered = self._strip_boilerplate(filtered, mode, findings, ponytail_comments)

        if mode in (PonytailIntensity.FULL, PonytailIntensity.ULTRA):
            filtered = self._clean_imports(filtered, mode, findings, ponytail_comments)
            filtered = self._simplify_patterns(filtered, mode, findings, ponytail_comments)

        if mode == PonytailIntensity.ULTRA:
            filtered = self._ultra_strip(filtered, findings, ponytail_comments)

        filtered = self._normalize_whitespace(filtered)

        filtered_tokens = self._count_tokens(filtered)
        filtered_lines = len(filtered.split("\n"))

        if filtered_lines == 0 and original_lines > 0:
            filtered = code
            filtered_tokens = original_tokens
            filtered_lines = original_lines
            filtered = filtered.strip() + "\n"
            ponytail_comments.append("ponytail: code was fully stripped (YAGNI), restored original")

        token_reduction = (
            1.0 - filtered_tokens / max(original_tokens, 1)
        )
        line_reduction = (
            1.0 - filtered_lines / max(original_lines, 1)
        )

        self._cumulative_token_savings += original_tokens - filtered_tokens
        self._cumulative_line_savings += original_lines - filtered_lines

        result = PonytailFilterResult(
            task_id=tid, original_code=code, filtered_code=filtered,
            intensity=mode,
            rung_reached=findings[0]["rung"] if findings else 5,
            findings=findings,
            original_tokens=original_tokens, filtered_tokens=filtered_tokens,
            token_reduction_pct=token_reduction,
            original_lines=original_lines, filtered_lines=filtered_lines,
            line_reduction_pct=line_reduction,
            ponytail_comments=ponytail_comments,
            audit_ms=time.time() * 1000 - t0,
        )

        self._filter_history.append(result)

        if len(self._cache_order) >= self._cache_max_size:
            oldest = self._cache_order.popleft()
            self._result_cache.pop(oldest, None)
        self._result_cache[cache_key] = result
        self._cache_order.append(cache_key)

        return result

    def _passthrough(self, code: str, tid: str,
                        mode: PonytailIntensity,
                        t0_ms: float) -> PonytailFilterResult:
        tokens = self._count_tokens(code)
        lines = len(code.split("\n"))
        return PonytailFilterResult(
            task_id=tid, original_code=code, filtered_code=code,
            intensity=mode, rung_reached=5,
            original_tokens=tokens, filtered_tokens=tokens,
            original_lines=lines, filtered_lines=lines,
            audit_ms=time.time() * 1000 - t0_ms,
        )

    def _strip_boilerplate(self, code: str, mode: PonytailIntensity,
                              findings: List, comments: List[str]) -> str:
        if mode in (PonytailIntensity.ULTRA, PonytailIntensity.FULL):
            for pattern, replacement, desc in _PASS_REMOVAL:
                if re.search(pattern, code, re.MULTILINE):
                    before = len(code.split("\n"))
                    code = re.sub(pattern, replacement, code, flags=re.MULTILINE)
                    after = len(code.split("\n"))
                    if before != after:
                        comments.append(f"ponytail: removed {desc}")
                        findings.append({
                            "rung": 0, "line": 0,
                            "category": "ultra_strip" if mode == PonytailIntensity.ULTRA else "boilerplate",
                            "issue": desc, "simplification": "removed",
                        })
        return code

    def _clean_imports(self, code: str, mode: PonytailIntensity,
                           findings: List, comments: List[str]) -> str:
        for pattern, replacement, desc in _IMPORT_CLEANUP:
            if re.search(pattern, code):
                before = len(code)
                code = re.sub(pattern, replacement, code, count=1)
                after = len(code)
                if before != after:
                    comments.append(f"ponytail: {desc}")
                    findings.append({
                        "rung": 1, "line": 0,
                        "category": "stdlib_replacement",
                        "issue": desc, "simplification": replacement,
                    })
        return code

    def _simplify_patterns(self, code: str, mode: PonytailIntensity,
                              findings: List, comments: List[str]) -> str:
        for pattern, replacement, desc in _ONE_LINE_SIMPLIFICATIONS:
            if re.search(pattern, code, re.MULTILINE):
                before = len(code.split("\n"))
                code = re.sub(pattern, replacement, code, flags=re.MULTILINE)
                after = len(code.split("\n"))
                if before != after:
                    comments.append(f"ponytail: {desc}")
                    findings.append({
                        "rung": 4, "line": 0,
                        "category": "one_line",
                        "issue": desc, "simplification": replacement,
                    })
        return code

    def _ultra_strip(self, code: str, findings: List,
                        comments: List[str]) -> str:
        for pattern, replacement, desc in _DEAD_CODE:
            if re.search(pattern, code, re.MULTILINE):
                before = len(code.split("\n"))
                code = re.sub(pattern, replacement, code, flags=re.MULTILINE)
                after = len(code.split("\n"))
                if before != after:
                    comments.append(f"ponytail: {desc}")

        for pattern, replacement, desc in _FUNC_COLLAPSE:
            if re.search(pattern, code, re.MULTILINE):
                before = len(code.split("\n"))
                code = re.sub(pattern, replacement, code, flags=re.MULTILINE)
                after = len(code.split("\n"))
                if before != after:
                    comments.append(f"ponytail: collapsed {desc}")

        return code

    def _normalize_whitespace(self, code: str) -> str:
        code = re.sub(r"\n{3,}", "\n\n", code)
        code = code.rstrip() + "\n"
        return code

    def _count_tokens(self, code: str) -> int:
        return len(re.findall(r"[\w]+|[^\s\w]", code))

    def audit_existing_codebase(self, file_path: str,
                                   intensity: PonytailIntensity = None
                                   ) -> PonytailFilterResult:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                code = f.read()
        except (FileNotFoundError, UnicodeDecodeError) as e:
            logger.warning("audit_existing_codebase 执行失败: %s", e)
            return PonytailFilterResult(
                task_id=file_path, original_code="",
                filtered_code="",
                intensity=intensity or self.default_intensity,
                audit_ms=0,
            )

        return self.filter_code(code, task_id=file_path, intensity=intensity)

    def generate_ponytail_comment(self, finding: Dict[str, Any]) -> str:
        return f"<!-- ponytail: {finding.get('simplification', finding.get('issue', ''))[:80]} -->"

    def get_statistics(self) -> Dict[str, Any]:
        recent = self._filter_history[-50:]
        avg_token_reduction = (
            np.mean([r.token_reduction_pct for r in recent])
            if recent else 0.0
        )
        avg_line_reduction = (
            np.mean([r.line_reduction_pct for r in recent])
            if recent else 0.0
        )

        intensity_stats: Dict[str, int] = {}
        for r in recent:
            intensity_stats[r.intensity.value] = intensity_stats.get(r.intensity.value, 0) + 1

        return {
            "total_filters": self._total_filters,
            "cumulative_token_savings": self._cumulative_token_savings,
            "cumulative_line_savings": self._cumulative_line_savings,
            "avg_token_reduction_pct": round(avg_token_reduction * 100, 1),
            "avg_line_reduction_pct": round(avg_line_reduction * 100, 1),
            "intensity_distribution": intensity_stats,
            "default_intensity": self.default_intensity.value,
            "benchmark_target": {
                "token_reduction": "47%",
                "line_reduction": "80-94%",
                "speed_multiplier": "3-6x",
            },
        }


__all__ = [
    "TaskBuilderPonytailFilter",
    "PonytailIntensity",
    "PonytailFilterResult",
    "PONYTAIL_RULE_PROMPT",
    "PONYTAIL_RULE_ULTRA",
    "PONYTAIL_RULE_LITE",
]

TiangongPonytailFilter = TaskBuilderPonytailFilter  # [品牌兼容] 旧名别名指向同一类（新代码请用 TaskBuilderPonytailFilter）
