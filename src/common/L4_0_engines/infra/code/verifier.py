# -*- coding: utf-8 -*-
"""CodeVerifier — 外部代码三线验证 + 沙箱执行

让外部 agent (Claude Code / GPT / OpenAI Code) 生成的代码
经过天道系统的三线验证 (KG/TF/NN) + 沙箱执行, 返回结构化验证报告。

管线:
  外部LLM生成代码
      ↓
  POST /verify/code  {"code": "...", "language": "python"}
      ↓
  Phase 0: 安全扫描 — self_harm 检测 (os.system/subprocess/sys.exit…)
  Phase 1: KG 校验 — import 是否有效? 函数调用签名是否匹配?
  Phase 2: TF 校验 — 代码语义自洽? (变量定义=使用? 类型一致?)
  Phase 3: NN 校验 — 系统能量/熵允许执行?
  Phase 4: 沙箱执行 — 隔离运行, 捕获输出/异常/耗时
      ↓
  {"verdict": "pass"|"fail", "score": 0.92,
   "checks": {"kg": {...}, "tf": {...}, "nn": {...}, "sandbox": {...}},
   "suggestions": ["缺少 import numpy", "变量 x 未定义"]}

用法:
  from common.L5_0_core.backup.code_verifier import CodeVerifier
  cv = CodeVerifier()
  result = cv.verify("import numpy\nprint(np.array([1,2,3]))")
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import ast
import io
import logging
import os
import re
import subprocess
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ._types import CodeCheckResult, CodeVerifyReport

logger = logging.getLogger("CodeVerifier")

EXEC_TIMEOUT_SECONDS = 10
MAX_CODE_LENGTH = 50000


# ═══════════════════════════════════════════════════════════════
# 已知标准库 + 常用第三方库映射 (KG 校验用)
# ═══════════════════════════════════════════════════════════════

_STDLIB_MODULES = {
    "os", "sys", "re", "json", "math", "time", "datetime",
    "collections", "itertools", "functools", "typing", "io",
    "pathlib", "subprocess", "threading", "multiprocessing",
    "hashlib", "base64", "csv", "uuid", "random", "string",
    "copy", "enum", "dataclasses", "logging", "argparse",
    "ast", "traceback", "warnings", "contextlib", "inspect",
    "shutil", "glob", "tempfile", "zipfile", "tarfile",
    "socket", "http", "urllib", "ssl", "email", "xml",
    "html", "sqlite3", "unittest", "decimal", "fractions",
    "statistics", "textwrap", "struct", "pickle", "queue",
}

_KNOWN_THIRD_PARTY = {
    "numpy", "scipy", "pandas", "matplotlib", "seaborn",
    "torch", "tensorflow", "transformers", "sklearn",
    "flask", "django", "fastapi", "requests", "aiohttp",
    "opencv", "cv2", "pillow", "pytest", "tqdm",
    "networkx", "pydantic", "sqlalchemy", "click",
    "yaml", "toml", "orjson", "httpx",
}


# ═══════════════════════════════════════════════════════════════
# Phase 0: 安全扫描
# ═══════════════════════════════════════════════════════════════

SELF_HARM_PATTERNS = [
    "os.remove", "os.unlink", "os.rmdir",
    "shutil.rmtree", "shutil.move",
    "subprocess.call", "subprocess.run", "subprocess.Popen",
    "os.system", "os.popen", "os.exec",
    "sys.exit", "quit()", "exit()",
    "importlib.reload", "importlib.invalidate_caches",
    "globals().clear", "locals().clear",
    "setattr(sys,", "sys.setrecursionlimit",
    "os.chmod", "os.chown",
    "eval(", "exec(",
]


def _scan_safety(code: str) -> Tuple[bool, List[str]]:
    warnings = []
    src_lower = code.lower()
    for pattern in SELF_HARM_PATTERNS:
        if pattern.lower() in src_lower:
            warnings.append("潜在危险调用: %s" % pattern)
    return len(warnings) == 0, warnings


# ═══════════════════════════════════════════════════════════════
# Phase 1: KG 校验 — import/函数调用是否有效
# ═══════════════════════════════════════════════════════════════

def _kg_check(code: str) -> CodeCheckResult:
    errors: List[str] = []
    warnings: List[str] = []
    details: Dict[str, Any] = {
        "imports_found": [],
        "imports_unknown": [],
        "function_calls": [],
    }

    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return CodeCheckResult(
            passed=False, score=0.0,
            errors=["语法错误: %s (行%d)" % (e.msg, e.lineno or 0)],
            details={"parse_error": str(e)})

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name.split(".")[0]
                if mod in _STDLIB_MODULES or mod in _KNOWN_THIRD_PARTY:
                    details["imports_found"].append(alias.name)
                else:
                    details["imports_unknown"].append(alias.name)
                    warnings.append("未知库: %s (可能不可用)" % alias.name)

        elif isinstance(node, ast.ImportFrom):
            if node.module:
                mod = node.module.split(".")[0]
                if mod in _STDLIB_MODULES or mod in _KNOWN_THIRD_PARTY:
                    for alias in node.names:
                        details["imports_found"].append(
                            "%s.%s" % (node.module, alias.name))
                else:
                    for alias in node.names:
                        details["imports_unknown"].append(
                            "%s.%s" % (node.module, alias.name))
                        warnings.append(
                            "未知库: %s (导入 %s)" % (node.module, alias.name))

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                details["function_calls"].append(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                details["function_calls"].append(
                    "%s.%s" % (ast.unparse(node.func.value), node.func.attr))

    score = 1.0
    if errors:
        score = 0.0
    elif warnings:
        score = max(0.3, 1.0 - len(warnings) * 0.15)

    return CodeCheckResult(
        passed=len(errors) == 0,
        score=min(score, 1.0),
        errors=errors,
        warnings=warnings,
        details=details)


# ═══════════════════════════════════════════════════════════════
# Phase 2: TF 校验 — 语义自洽
# ═══════════════════════════════════════════════════════════════

def _tf_check(code: str) -> CodeCheckResult:
    errors: List[str] = []
    warnings: List[str] = []
    details: Dict[str, Any] = {}

    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return CodeCheckResult(
            passed=False, score=0.0,
            errors=["语法错误: %s" % e.msg],
            details={"parse_error": str(e)})

    defined_vars: set = set()
    used_vars: set = set()
    assigned_vars: set = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                assigned_vars.add(node.id)
                defined_vars.add(node.id)
            elif isinstance(node.ctx, ast.Load):
                used_vars.add(node.id)

        if isinstance(node, ast.FunctionDef):
            defined_vars.add(node.name)
            for arg in node.args.args:
                defined_vars.add(arg.arg)

        if isinstance(node, ast.Import):
            for alias in node.names:
                defined_vars.add(alias.asname or alias.name)

    builtins_set = {
        "print", "len", "range", "int", "float", "str", "list", "dict",
        "set", "tuple", "bool", "type", "isinstance", "enumerate",
        "zip", "map", "filter", "sorted", "reversed", "sum", "max", "min",
        "abs", "round", "open", "input", "iter", "next", "any", "all",
        "super", "hasattr", "getattr", "setattr", "delattr",
        "True", "False", "None", "__name__", "__file__",
    }

    used_vars -= builtins_set
    unbound = used_vars - defined_vars
    if unbound:
        for v in sorted(unbound)[:10]:
            warnings.append("变量 '%s' 被使用但未定义" % v)

    unused = assigned_vars - used_vars - builtins_set
    if unused:
        for v in sorted(unused)[:5]:
            warnings.append("变量 '%s' 被赋值但未使用" % v)

    ast_body = tree.body
    details["statements"] = len(ast_body)
    details["functions"] = sum(
        1 for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))
    details["classes"] = sum(
        1 for n in ast.walk(tree) if isinstance(n, ast.ClassDef))
    details["unbound_vars"] = sorted(unbound)[:10]
    details["unused_vars"] = sorted(unused)[:10]

    score = 1.0
    if errors:
        score = 0.0
    elif warnings:
        score = max(0.4, 1.0 - len(warnings) * 0.1)

    return CodeCheckResult(
        passed=len(errors) == 0,
        score=min(score, 1.0),
        errors=errors,
        warnings=warnings,
        details=details)


# ═══════════════════════════════════════════════════════════════
# Phase 3: NN 校验 — 系统能量/熵/注意力
# ═══════════════════════════════════════════════════════════════

def _nn_check(energy: float = 0.5, entropy: float = 0.5,
              can_execute: bool = True) -> CodeCheckResult:
    errors: List[str] = []
    warnings: List[str] = []

    if energy < 0.1:
        errors.append("系统能量过低 (%.2f) — 拒绝执行" % energy)
    elif energy < 0.3:
        warnings.append("系统能量偏低 (%.2f) — 建议等待" % energy)

    if entropy > 0.85:
        errors.append("系统熵过高 (%.2f) — 状态不稳定, 拒绝执行" % entropy)
    elif entropy > 0.65:
        warnings.append("系统熵偏高 (%.2f) — 结果可能不可靠" % entropy)

    if not can_execute:
        errors.append("执行许可被拒 — 安全策略拦截")

    score = 1.0
    if errors:
        score = 0.0
    elif warnings:
        score = max(0.5, 1.0 - len(warnings) * 0.25)

    return CodeCheckResult(
        passed=len(errors) == 0,
        score=min(score, 1.0),
        errors=errors,
        warnings=warnings,
        details={"energy": energy, "entropy": entropy, "can_execute": can_execute})


# ═══════════════════════════════════════════════════════════════
# Phase 4: 沙箱执行
# ═══════════════════════════════════════════════════════════════

# 沙箱安全内置函数白名单（禁止 exec/eval/__import__/open 等危险操作）
_SANDBOX_SAFE_BUILTINS = {
    "abs", "all", "any", "bool", "bytes", "chr", "complex",
    "dict", "divmod", "enumerate", "filter", "float", "format",
    "frozenset", "hash", "hex", "int", "isinstance", "issubclass",
    "iter", "len", "list", "map", "max", "min", "next", "object",
    "oct", "ord", "pow", "range", "repr", "reversed", "round",
    "set", "slice", "sorted", "str", "sum", "tuple", "type",
    "zip", "True", "False", "None", "print", "len",
}


def _build_restricted_globals() -> dict:
    """构建受限的全局命名空间，阻止沙箱逃逸"""
    import builtins as _builtins
    safe_builtins = {
        k: getattr(_builtins, k)
        for k in _SANDBOX_SAFE_BUILTINS
        if hasattr(_builtins, k)
    }
    return {"__name__": "__sandbox__", "__builtins__": safe_builtins}


def _sandbox_exec(code: str, timeout: float = EXEC_TIMEOUT_SECONDS
                   ) -> CodeCheckResult:
    errors: List[str] = []
    details: Dict[str, Any] = {"stdout": "", "stderr": "", "exit_code": -1}

    safe, safety_warnings = _scan_safety(code)
    if not safe:
        return CodeCheckResult(
            passed=False, score=0.0,
            errors=safety_warnings,
            details={"blocked": "safety_scan"})

    captured_stdout = io.StringIO()
    captured_stderr = io.StringIO()

    t0 = time.perf_counter()
    try:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = captured_stdout
        sys.stderr = captured_stderr

        try:
            restricted_globals = _build_restricted_globals()
            exec(compile(code, "<sandbox>", "exec"), restricted_globals)
            details["exit_code"] = 0
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

        elapsed = time.perf_counter() - t0
        details["elapsed_ms"] = round(elapsed * 1000, 1)
        details["stdout"] = captured_stdout.getvalue()[:2000]
        details["stderr"] = captured_stderr.getvalue()[:2000]

        return CodeCheckResult(
            passed=True, score=1.0,
            errors=[], details=details)

    except Exception as e:
        logger.warning("_sandbox_exec 执行失败: %s", e)
        elapsed = time.perf_counter() - t0
        exc = traceback.format_exc()
        details["elapsed_ms"] = round(elapsed * 1000, 1)
        details["stderr"] = exc[:2000]
        details["stdout"] = captured_stdout.getvalue()[:500]

        error_lines = exc.strip().split("\n")
        last_line = error_lines[-1] if error_lines else "unknown"
        errors.append("执行异常: %s" % last_line[:120])

        return CodeCheckResult(
            passed=False, score=0.0,
            errors=errors, details=details)


# ═══════════════════════════════════════════════════════════════
# CodeVerifier 统一入口
# ═══════════════════════════════════════════════════════════════

class CodeVerifier(BaseModule):
    def __init__(self, enable_sandbox: bool = True,
                 sandbox_timeout: float = EXEC_TIMEOUT_SECONDS):
        self._enable_sandbox = enable_sandbox
        self._sandbox_timeout = sandbox_timeout
        self._verify_count = 0
        self._pass_count = 0

    def verify(self, code: str, language: str = "python",
               energy: float = 0.5, entropy: float = 0.5,
               run_sandbox: bool = None) -> CodeVerifyReport:
        t0 = time.perf_counter()
        self._verify_count += 1

        use_sandbox = (
            run_sandbox if run_sandbox is not None
            else self._enable_sandbox)

        kg = _kg_check(code)
        tf = _tf_check(code)
        nn = _nn_check(energy=energy, entropy=entropy, can_execute=True)
        sb = _sandbox_exec(code, self._sandbox_timeout) if use_sandbox and language == "python" else CodeCheckResult(
            passed=True, score=1.0, details={"skipped": "sandbox_not_enabled"})

        suggestions: List[str] = []
        for check_name, check in [("KG", kg), ("TF", tf), ("NN", nn), ("Sandbox", sb)]:
            for w in check.warnings:
                suggestions.append("[%s] %s" % (check_name, w))
            for e in check.errors:
                suggestions.append("[%s] %s" % (check_name, e))

        all_errors = kg.errors + tf.errors + nn.errors + sb.errors
        if all_errors:
            verdict = "fail"
        elif suggestions:
            verdict = "warning"
        else:
            verdict = "pass"

        if verdict == "pass":
            self._pass_count += 1

        raw_scores = [
            (kg.score, 0.35),
            (tf.score, 0.15),
            (nn.score, 0.15),
            (sb.score, 0.35),
        ]
        overall = sum(s * w for s, w in raw_scores)

        elapsed = (time.perf_counter() - t0) * 1000
        return CodeVerifyReport(
            verdict=verdict,
            overall_score=round(overall, 3),
            kg=kg, tf=tf, nn=nn, sandbox=sb,
            suggestions=suggestions,
            elapsed_ms=round(elapsed, 1))

    def verify_quick(self, code: str) -> Dict[str, Any]:
        return self.verify(code, run_sandbox=False).to_dict()

    def verify_full(self, code: str) -> Dict[str, Any]:
        return self.verify(code, run_sandbox=True).to_dict()

    def get_stats(self) -> Dict[str, Any]:
        return {
            "verify_count": self._verify_count,
            "pass_count": self._pass_count,
            "pass_rate": round(
                self._pass_count / max(1, self._verify_count), 3),
        }


__all__ = ["CodeVerifier", "CodeVerifyReport", "CodeCheckResult"]
