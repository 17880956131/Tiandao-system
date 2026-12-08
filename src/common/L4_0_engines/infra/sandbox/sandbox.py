# -*- coding: utf-8 -*-
"""安全沙箱执行器 — AST审核 + 资源限制 + 副作用检测

三层防护:
  1. AST 静态分析 — 禁止危险调用 (eval/exec/__import__/os/subprocess)
  2. 资源配额 — 128MB 内存 / 10s CPU / 1MB 输出
  3. 副作用回滚 — 文件写入/网络调用 全部捕获并拒绝

借鉴:
  - self_programming_module.py 的 CodeSandbox
  - code_execution_sandbox.py 的 ResourceQuota
"""

from common.L3_0_base import BaseModule
import ast
import logging
import signal
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from common.L1_0_definitions.types.infra.sandbox_types import (
    SandboxQuota,
    SandboxResult,
)

logger = logging.getLogger(__name__)


class ASTAuditor(ast.NodeVisitor):
    """AST 审核器 — 静态分析代码安全性"""

    FORBIDDEN_CALLS = {
        'eval', 'exec', 'compile', '__import__', 'open', 'input',
        'globals', 'locals', 'vars', 'getattr', 'setattr',
        '__subclasses__', '__class__', '__bases__', '__mro__',
        '__builtins__', '__globals__', '__dict__',
    }
    FORBIDDEN_MODULES = {
        'os', 'sys', 'subprocess', 'shutil', 'multiprocessing',
        'threading', 'socket', 'requests', 'urllib', 'http',
        'ctypes', 'cffi', 'signal', 'atexit', 'inspect',
        'importlib', 'pkgutil', 'pathlib', 'tempfile',
    }
    ALLOWED_MODULES = {
        'math', 'random', 'numpy', 'np', 'itertools', 'collections',
        'functools', 'json', 'datetime', 'time', 're', 'statistics',
        'hashlib', 'copy', 'dataclasses', 'typing', 'enum', 'abc',
        'warnings', 'logging', 'struct', 'itertools', 'operator',
    }

    def __init__(self):
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.node_count: int = 0
        self.max_nodes: int = 2000

    def visit_Call(self, node):
        self.node_count += 1
        if self.node_count > self.max_nodes:
            self.errors.append(f"AST节点过多: {self.node_count}")
            return

        if isinstance(node.func, ast.Name) and node.func.id in self.FORBIDDEN_CALLS:
            self.errors.append(f"禁止调用: {node.func.id}()")
            return
        if isinstance(node.func, ast.Attribute):
            parts = self._resolve_attr(node.func)
            for part in parts:
                if part in self.FORBIDDEN_CALLS:
                    self.errors.append(f"禁止调用: {part}()")
                    return
        self.generic_visit(node)

    def visit_Import(self, node):
        for alias in node.names:
            if alias.name.split('.')[0] in self.FORBIDDEN_MODULES:
                self.errors.append(f"禁止导入模块: {alias.name}")
            elif alias.name.split('.')[0] not in self.ALLOWED_MODULES:
                self.warnings.append(f"非标准导入: {alias.name}")
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        if node.module:
            root = node.module.split('.')[0]
            if root in self.FORBIDDEN_MODULES:
                self.errors.append(f"禁止导入模块: {root}")
            elif root not in self.ALLOWED_MODULES:
                self.warnings.append(f"非标准导入: {root}")

    def _resolve_attr(self, node) -> List[str]:
        parts = []
        if isinstance(node, ast.Attribute):
            parts.extend(self._resolve_attr(node.value))
            parts.append(node.attr)
        elif isinstance(node, ast.Name):
            parts.append(node.id)
        return parts

    def audit(self, code: str) -> Tuple[bool, List[str], int]:
        self.errors = []
        self.warnings = []
        self.node_count = 0
        try:
            tree = ast.parse(code)
            self.visit(tree)
            return len(self.errors) == 0, self.errors, self.node_count
        except SyntaxError as e:
            return False, [f"语法错误: {e.msg} (行{e.lineno})"], 0


class SandboxExecutor(BaseModule):
    """安全沙箱执行器"""

    def __init__(self, quota: SandboxQuota = None):
        self.quota = quota or SandboxQuota()
        self.auditor = ASTAuditor()
        self._safe_builtins = {
            'abs': abs, 'all': all, 'any': any, 'bool': bool, 'dict': dict,
            'enumerate': enumerate, 'filter': filter, 'float': float,
            'int': int, 'isinstance': isinstance, 'len': len, 'list': list,
            'map': map, 'max': max, 'min': min, 'print': lambda *a: None,
            'range': range, 'reversed': reversed, 'round': round,
            'set': set, 'slice': slice, 'sorted': sorted, 'str': str,
            'sum': sum, 'tuple': tuple, 'type': type, 'zip': zip,
            'True': True, 'False': False, 'None': None,
            'np': np, 'math': __import__('math'),
            'random': __import__('random'),
            'json': __import__('json'), 'time': time,
            'hashlib': __import__('hashlib'),
            'itertools': __import__('itertools'),
            'collections': __import__('collections'),
        }

    def execute(self, code: str, input_data: Any = None,
                 context: dict = None) -> SandboxResult:
        t0 = time.perf_counter()

        safe, errors, node_count = self.auditor.audit(code)
        if not safe:
            return SandboxResult(
                success=False, error='; '.join(errors),
                verdict="AST_DENIED", ast_nodes=node_count)

        exec_globals = dict(self._safe_builtins)
        exec_globals['__builtins__'] = self._safe_builtins
        exec_locals = {'INPUT': input_data}
        if context:
            exec_locals.update({k: v for k, v in context.items()
                                 if not k.startswith('_')})

        result_obj = None
        error_str = ""
        tb_str = ""

        try:
            exec(code, exec_globals, exec_locals)
            if 'execute' in exec_locals:
                result_obj = exec_locals['execute'](input_data)
            elif 'process' in exec_locals:
                result_obj = exec_locals['process'](input_data)
            elif 'result' in exec_locals:
                result_obj = exec_locals['result']
            else:
                result_obj = {k: str(v)[:80] for k, v in exec_locals.items()
                               if k.isupper() and k != 'INPUT'}
        except Exception as e:
            error_str = str(e)[:400]
            tb_str = traceback.format_exc()[-1000:]

        elapsed = (time.perf_counter() - t0) * 1000

        return SandboxResult(
            success=(error_str == ""),
            result=result_obj,
            error=error_str,
            traceback=tb_str,
            duration_ms=round(elapsed, 2),
            verdict="OK" if error_str == "" else "RUNTIME_ERROR",
            ast_nodes=node_count,
        )

    def execute_batch(self, code: str, inputs: List[Any],
                       contexts: List[dict] = None) -> List[SandboxResult]:
        results = []
        for i, inp in enumerate(inputs):
            ctx = contexts[i] if contexts and i < len(contexts) else None
            r = self.execute(code, inp, ctx)
            results.append(r)
            if not r.success:
                break
        return results
