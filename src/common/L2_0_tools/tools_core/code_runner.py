# -*- coding: utf-8 -*-
"""
代码执行器子模块

包含：CodeRunner（代码执行引擎、安全审查、进程管理）
从 tool_system.py 拆分，行数 ≤200
进程执行逻辑委托给 process_executor.py
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import os
import re
import sys
import time
import tempfile
import subprocess
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, Future
from typing import Dict, List, Optional

from .tool_runner import ToolResult
from .process_executor import execute_process


import logging
_logger = logging.getLogger(__name__)
class CodeRunner(ToolBase):
    DANGEROUS_PATTERNS = [
        r'\bos\\.system\\s*\\(',
        r'\bsubprocess\\.call\\s*\\(',
        r'\bsubprocess\\.run\\s*\\(',
        r'\bexec\\s*\\(',
        r'\beval\\s*\\(',
        r'\bimport\\s+os\b',
        r'\bimport\\s+subprocess\b',
        r'\bimport\\s+sys\b',
        r'\bfrom\\s+os\b',
        r'\bfrom\\s+subprocess\b',
        r'\bimport\\s+pty\b',
        r'\bimport\\s+resource\b',
        r'\bopen\\s*\\([^)]*[\'"]w[\'"]\\s*\\)',
        r'sys\\.exit\\s*\\(',
        r'os\\.chmod\\s*\\(',
        r'os\\.chown\\s*\\(',
        r'os\\.kill\\s*\\(',
        r'os\\.remove\\s*\\(',
        r'os\\.rmdir\\s*\\(',
        r'shutil\\.rmtree\\s*\\(',
        r'shutil\\.copy\\s*\\(',
        r'shutil\\.move\\s*\\(',
    ]

    SHELL_COMMANDS = {
        'list_dir': {'cmd': ['ls', '-la'], 'description': '列出目录内容'},
        'python_version': {'cmd': ['python', '--version'],
                           'description': '查看Python版本'},
        'pip_list': {'cmd': ['pip', 'list'],
                     'description': '列出已安装的包'},
    }

    def __init__(self, max_workers: int = 4, allow_dangerous: bool = False,
                 max_output_size: int = 1024 * 1024):
        self.logger = None
        self.max_workers = max_workers
        self.max_output_size = max_output_size
        self.allow_dangerous = allow_dangerous
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.process_pool = ProcessPoolExecutor(max_workers=2)
        self._active_processes: Dict[str, subprocess.Popen] = {}
        self._security_log: List[Dict] = []

    def _review_code(self, code: str, code_type: str) -> tuple[bool, str]:
        if self.allow_dangerous:
            return True, "dangerous_allowed"
        for pattern in self.DANGEROUS_PATTERNS:
            if re.search(pattern, code, re.IGNORECASE):
                return False, f"危险模式检测: {pattern}"
        return True, "approved"

    def _sanitize_env(self) -> Dict[str, str]:
        env = os.environ.copy()
        forbidden_vars = ['PYTHONPATH', 'PYTHONHOME',
                          'LD_PRELOAD', 'LD_LIBRARY_PATH']
        for var in forbidden_vars:
            if var in env:
                del env[var]
        env['PYTHONIOENCODING'] = 'utf-8'
        env['PYTHONUNBUFFERED'] = '1'
        return env

    def run(self, code: str, code_type: str = "python", timeout: int = 60,
            cwd: Optional[str] = None, stop_signal: Optional[List] = None,
            use_cache: bool = False, cache_ttl: int = 300) -> ToolResult:
        start_time = time.time()
        if stop_signal is None:
            stop_signal = []
        preview = (code[:60].replace('\n', ' ') +
                   '...') if len(code) > 60 else code.strip()
        is_safe, reason = self._review_code(code, code_type)
        if not is_safe:
            self._security_log.append({
                'timestamp': time.time(), 'code_type': code_type,
                'reason': reason, 'preview': preview
            })
            return ToolResult(
                status="error", msg=f"代码安全审查未通过: {reason}",
                execution_time_ms=(time.time() - start_time) * 1000)
        cwd = cwd or os.path.join(os.path.dirname(
            os.path.abspath(__file__)), 'tmp')
        os.makedirs(cwd, exist_ok=True)
        tmp_path = None
        if code_type in ("python", "py"):
            tmp_file = tempfile.NamedTemporaryFile(
                suffix=".ai.py", delete=False, mode='w', encoding='utf-8')
            tmp_file.write(code)
            tmp_path = tmp_file.name
            tmp_file.close()
            cmd = [sys.executable, "-X", "utf8", "-u", tmp_path]
        elif code_type in ("powershell", "bash", "sh", "shell", "ps1", "pwsh"):
            return ToolResult(
                status="error",
                msg="安全限制: 禁止直接执行Shell命令。请使用预定义命令或Python代码。",
                execution_time_ms=(time.time() - start_time) * 1000)
        else:
            return ToolResult(
                status="error", msg=f"不支持的类型: {code_type}",
                execution_time_ms=(time.time() - start_time) * 1000)
        env = self._sanitize_env()
        result = execute_process(
            env, cmd, cwd, start_time, timeout, stop_signal,
            self._active_processes)
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception as e:
                _logger.debug("run 操作失败: %s", e)
        return result

    def run_async(self, code: str, code_type: str = "python",
                  timeout: int = 60, cwd: Optional[str] = None) -> Future:
        return self.executor.submit(self.run, code, code_type, timeout, cwd)

    def stop_process(self, process_id: str) -> bool:
        if process_id in self._active_processes:
            try:
                self._active_processes[process_id].kill()
                del self._active_processes[process_id]
                return True
            except Exception as e:
                _logger.debug("stop_process 操作失败: %s", e)
        return False

    def stop_all(self) -> None:
        for process_id in list(self._active_processes.keys()):
            self.stop_process(process_id)
