from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import ast
import hashlib
import logging
import re
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class RungLevel(IntEnum):
    RUNG_0_YAGNI = 0
    RUNG_1_STDLIB = 1
    RUNG_2_NATIVE = 2
    RUNG_3_DEPENDENCY = 3
    RUNG_4_ONE_LINE = 4
    RUNG_5_MINIMUM = 5


RUNG_DESCRIPTIONS: Dict[int, str] = {
    0: "Does this need to exist? → skip it (YAGNI)",
    1: "Stdlib does it? → use it",
    2: "Native platform feature? → use it",
    3: "Installed dependency? → use it",
    4: "One line? → one line",
    5: "Only then: the minimum that works",
}


@dataclass
class CodeAuditFinding:
    finding_id: str = ""
    rung: RungLevel = RungLevel.RUNG_5_MINIMUM
    file_path: str = ""
    line_number: int = 0
    code_snippet: str = ""
    category: str = ""
    issue: str = ""
    simplification: str = ""
    tokens_saved_estimate: int = 0
    severity: str = "info"
    ponytail_comment: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "id": self.finding_id[:12],
            "rung": self.rung,
            "rung_name": RUNG_DESCRIPTIONS.get(self.rung, "unknown"),
            "file": self.file_path[-60:] if self.file_path else "",
            "line": self.line_number,
            "category": self.category,
            "issue": self.issue[:100],
            "simplification": self.simplification[:100],
            "tokens_saved": self.tokens_saved_estimate,
            "severity": self.severity,
            "ponytail": self.ponytail_comment[:80],
        }


@dataclass
class AuditReport:
    total_findings: int = 0
    findings_by_rung: Dict[int, int] = field(default_factory=dict)
    total_tokens_saved: int = 0
    estimated_lines_removed: int = 0
    findings: List[CodeAuditFinding] = field(default_factory=list)
    audit_ms: float = 0.0
    summary: str = ""

    def to_dict(self) -> Dict:
        return {
            "total": self.total_findings,
            "by_rung": {str(k): v for k, v in self.findings_by_rung.items()},
            "tokens_saved": self.total_tokens_saved,
            "lines_removed": self.estimated_lines_removed,
            "audit_ms": round(self.audit_ms, 1),
            "summary": self.summary,
            "findings": [f.to_dict() for f in self.findings[:20]],
        }


_SIMPLIFICATION_REGISTRY: Dict[str, Dict[str, Any]] = {
    "stdlib_replacement": {
        "rung": RungLevel.RUNG_1_STDLIB,
        "patterns": {
            r"from collections import OrderedDict": "use `dict` (Python 3.7+ preserves order)",
            r"open\(.*\)\.(read|write)\(\)": "use `pathlib.Path().read_text()`",
            r"os\.path\.(join|exists|isdir|isfile)": "use `pathlib.Path` operators",
            r"import pickle": "use stdlib's `json` or `shelve` for most cases",
            r"import threading\b.*Timer": "use `threading.Timer` directly if one-shot",
            r"import functools\b.*cache": "use `functools.lru_cache` or `@cache` (3.9+)",
        },
    },
    "native_platform": {
        "rung": RungLevel.RUNG_2_NATIVE,
        "patterns": {
            r"subprocess\.run\(\[\"find\"": "use `pathlib.Path.rglob()` (no subprocess)",
            r"os\.system\(.*date": "use `datetime.datetime.now()` (no shell)",
            r"requests\.get\(.*json": "use `json.loads()` if file is local",
            r"import platform.*system\(\)": "use `sys.platform` single check",
        },
    },
    "dependency_bloat": {
        "rung": RungLevel.RUNG_3_DEPENDENCY,
        "patterns": {
            r"from typing import (List|Dict|Tuple|Set|Optional)": "use built-in `list`/`dict`/`tuple` (Python 3.9+)",
            r"import numpy as np\s*\n\s*def.*\bmean\b": "use `statistics.mean()` from stdlib",
            r"from collections import namedtuple": "use `dataclasses.dataclass` or `NamedTuple`",
        },
    },
    "one_line_opportunity": {
        "rung": RungLevel.RUNG_4_ONE_LINE,
        "patterns": {
            r"if .*:\s*\n\s*return True\s*\n\s*return False": "use `return condition` directly",
            r"result = \[\]\s*\n\s*for .* in .*:\s*\n\s*result\.append": "use list comprehension",
            r"try:\s*\n\s*.*\n\s*except.*:\s*\n\s*.*=.*None": "use `getattr(obj, attr, None)`",
        },
    },
    "yagni_signals": {
        "rung": RungLevel.RUNG_0_YAGNI,
        "patterns": {
            r"class.*(Factory|Builder|Abstract).*:": "abstract factory for 1 concrete impl",
            r"class.*(Manager|Handler).*:\s*\n\s*def __init__.*pass": "empty manager = YAGNI",
            r"# TODO": "stale TODO — does this still need doing?",
            r"pass\s*\n\s*\n\s*#": "dead code comments after pass",
            r"logger\.debug\(.*\)\s*\n\s*return": "debug logging before return — strip?",
        },
    },
    "over_abstraction": {
        "rung": RungLevel.RUNG_0_YAGNI,
        "patterns": {
            r"class.*Interface.*:\s*\n\s*def \w+\(self\).*:\s*\n\s*\.\.\.\s*\n\s*\n\s*class.*Impl": "interface with single impl",
            r"@dataclass\s*\nclass \w+:\s*\n\s*\w+: \w+ = .*\s*\n\s*\w+: \w+ = .*\s*\n\s*def to_dict": "auto-mapping dataclass — use `dataclasses.asdict()`",
            r"class.*Wrapper.*:\s*\n\s*def __init__\(self, (\w+)\):\s*\n\s*self\._\w+ = \1": "pass-through wrapper",
        },
    },
}


class CodeSimplificationLadder(ToolBase):

    def __init__(self, max_findings_per_file: int = 50):
        self.max_findings_per_file = max_findings_per_file
        self._audit_history: List[AuditReport] = []
        self._total_audits = 0
        self._total_tokens_saved = 0

    def climb_ladder(self, code: str, filename: str = "") -> Tuple[RungLevel, List[CodeAuditFinding]]:
        findings: List[CodeAuditFinding] = []
        code_lines = code.split("\n")
        n_lines = len(code_lines)

        rung = self._check_yagni(code, code_lines, n_lines, filename, findings)
        if rung == RungLevel.RUNG_0_YAGNI:
            return rung, findings

        rung = self._check_stdlib(code, code_lines, filename, findings)
        if rung == RungLevel.RUNG_1_STDLIB:
            return rung, findings

        rung = self._check_native(code, code_lines, filename, findings)
        if rung == RungLevel.RUNG_2_NATIVE:
            return rung, findings

        rung = self._check_dependency(code, code_lines, filename, findings)
        if rung == RungLevel.RUNG_3_DEPENDENCY:
            return rung, findings

        rung = self._check_one_line(code, code_lines, filename, findings)
        if rung == RungLevel.RUNG_4_ONE_LINE:
            return rung, findings

        return RungLevel.RUNG_5_MINIMUM, findings

    def _check_yagni(self, code: str, lines: List[str],
                       n_lines: int, filename: str,
                       findings: List) -> RungLevel:
        found = self._scan_patterns(
            code, lines, filename,
            "yagni_signals", _SIMPLIFICATION_REGISTRY["yagni_signals"],
        )
        found += self._scan_patterns(
            code, lines, filename,
            "over_abstraction", _SIMPLIFICATION_REGISTRY["over_abstraction"],
        )
        findings.extend(found)

        todo_count = sum(1 for line in lines if "# TODO" in line or "# FIXME" in line)
        pass_count = sum(1 for line in lines if line.strip() == "pass")
        empty_init = bool(re.search(r"def __init__\(self\):\s*\n\s*pass", code))
        abstract_count = len(re.findall(r"@abstractmethod|NotImplementedError", code))
        class_count = len(re.findall(r"^class \w+", code, re.MULTILINE))
        interface_count = len(re.findall(r"class \w+(Interface|Protocol)", code))

        yagni_score = (
            todo_count * 0.5 + pass_count * 1.0 +
            (1 if empty_init else 0) * 2.0 +
            abstract_count * 0.3 + class_count * 0.1 +
            interface_count * 2.0
        ) / max(n_lines, 1)

        if yagni_score >= 0.15:
            if found:
                for f in found:
                    f.rung = RungLevel.RUNG_0_YAGNI
            return RungLevel.RUNG_0_YAGNI
        return RungLevel.RUNG_1_STDLIB

    def _check_stdlib(self, code: str, lines: List[str],
                        filename: str, findings: List) -> RungLevel:
        found = self._scan_patterns(
            code, lines, filename,
            "stdlib_replacement", _SIMPLIFICATION_REGISTRY["stdlib_replacement"],
        )
        findings.extend(found)
        return RungLevel.RUNG_2_NATIVE if found else RungLevel.RUNG_1_STDLIB

    def _check_native(self, code: str, lines: List[str],
                        filename: str, findings: List) -> RungLevel:
        found = self._scan_patterns(
            code, lines, filename,
            "native_platform", _SIMPLIFICATION_REGISTRY["native_platform"],
        )
        findings.extend(found)
        return RungLevel.RUNG_3_DEPENDENCY if found else RungLevel.RUNG_2_NATIVE

    def _check_dependency(self, code: str, lines: List[str],
                            filename: str, findings: List) -> RungLevel:
        found = self._scan_patterns(
            code, lines, filename,
            "dependency_bloat", _SIMPLIFICATION_REGISTRY["dependency_bloat"],
        )
        findings.extend(found)
        return RungLevel.RUNG_4_ONE_LINE if found else RungLevel.RUNG_3_DEPENDENCY

    def _check_one_line(self, code: str, lines: List[str],
                          filename: str, findings: List) -> RungLevel:
        found = self._scan_patterns(
            code, lines, filename,
            "one_line_opportunity", _SIMPLIFICATION_REGISTRY["one_line_opportunity"],
        )
        findings.extend(found)
        return RungLevel.RUNG_5_MINIMUM if found else RungLevel.RUNG_4_ONE_LINE

    def _scan_patterns(self, code: str, lines: List[str],
                         filename: str, category: str,
                         rules: Dict[str, Any]) -> List[CodeAuditFinding]:
        findings: List[CodeAuditFinding] = []
        for pattern_str, suggestion in rules.get("patterns", {}).items():
            for match in re.finditer(pattern_str, code, re.MULTILINE):
                line_num = code[:match.start()].count("\n") + 1
                snippet = match.group(0)[:120]
                token_est = len(match.group(0).split()) * 2

                f = CodeAuditFinding(
                    finding_id=hashlib.md5(
                        f"{filename}_{line_num}_{pattern_str}".encode(),
                    ).hexdigest()[:16],
                    rung=RungLevel(rules.get("rung", 5)),
                    file_path=filename,
                    line_number=line_num,
                    code_snippet=snippet,
                    category=category,
                    issue=f"可以考虑简化: {snippet[:60]}",
                    simplification=str(suggestion)[:150],
                    tokens_saved_estimate=token_est,
                    severity="info",
                    ponytail_comment=f"ponytail: {suggestion[:80]}",
                )
                findings.append(f)
                if len(findings) >= self.max_findings_per_file:
                    return findings
        return findings

    def audit_file(self, file_path: str) -> AuditReport:
        self._total_audits += 1
        t0 = time.time()

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                code = f.read()
        except (FileNotFoundError, UnicodeDecodeError):
            return AuditReport(
                total_findings=0, audit_ms=time.time() - t0 * 1000,
                summary=f"无法读取: {file_path}",
            )

        _, findings = self.climb_ladder(code, file_path)
        lines = code.split("\n")

        findings = sorted(findings, key=lambda f: f.rung)

        by_rung: Dict[int, int] = {}
        total_tokens = 0
        for f in findings:
            by_rung[f.rung] = by_rung.get(f.rung, 0) + 1
            total_tokens += f.tokens_saved_estimate

        report = AuditReport(
            total_findings=len(findings),
            findings_by_rung=by_rung,
            total_tokens_saved=total_tokens,
            estimated_lines_removed=len(findings) * 3,
            findings=findings,
            audit_ms=time.time() * 1000 - t0,
            summary=(
                f"发现 {len(findings)} 处简化机会, "
                f"预计节约 {total_tokens} tokens"
            ),
        )

        self._total_tokens_saved += total_tokens
        self._audit_history.append(report)
        return report

    def audit_code_snippet(self, code: str, description: str = "") -> AuditReport:
        self._total_audits += 1
        t0 = time.time() * 1000

        _, findings = self.climb_ladder(code, f"<{description}>")

        by_rung: Dict[int, int] = {}
        total_tokens = 0
        for f in findings:
            by_rung[f.rung] = by_rung.get(f.rung, 0) + 1
            total_tokens += f.tokens_saved_estimate

        report = AuditReport(
            total_findings=len(findings),
            findings_by_rung=by_rung,
            total_tokens_saved=total_tokens,
            estimated_lines_removed=len(findings) * 3,
            findings=findings,
            audit_ms=(time.time() * 1000 - t0),
            summary=(
                f"代码片段 '{description}': {len(findings)} 处简化机会"
            ),
        )

        self._audit_history.append(report)
        return report

    def format_ponytail_comment(self, finding: CodeAuditFinding) -> str:
        return f"<!-- ponytail: {finding.simplification[:80]} -->"

    def get_statistics(self) -> Dict[str, Any]:
        recent = self._audit_history[-20:]
        return {
            "total_audits": self._total_audits,
            "total_tokens_saved": self._total_tokens_saved,
            "avg_findings_per_audit": (
                np.mean([r.total_findings for r in recent])
                if recent else 0.0
            ),
            "recent_audits": len(recent),
            "rung_names": {int(k): v for k, v in RUNG_DESCRIPTIONS.items()},
        }


__all__ = [
    "CodeSimplificationLadder",
    "RungLevel",
    "RUNG_DESCRIPTIONS",
    "CodeAuditFinding",
    "AuditReport",
]
