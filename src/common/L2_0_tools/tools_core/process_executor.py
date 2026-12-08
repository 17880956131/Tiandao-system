# -*- coding: utf-8 -*-
"""
进程执行器子模块

从 code_runner.py 拆分，处理子进程执行逻辑
"""

import os
import time
import subprocess
import threading
from typing import List, Dict

from .tool_runner import ToolResult, smart_format


import logging
_logger = logging.getLogger(__name__)
def execute_process(env: Dict[str, str], cmd: List[str], cwd: str,
                    start_time: float, timeout: int, stop_signal: List,
                    active_processes: Dict[str, subprocess.Popen]) -> ToolResult:
    full_stdout = []
    full_stderr = []
    startupinfo = None
    if os.name == 'nt':
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = 0
    creationflags = (subprocess.CREATE_NO_WINDOW
                     if hasattr(subprocess, 'CREATE_NO_WINDOW') else 0)

    def stream_reader(proc, so_lines, se_lines):
        try:
            for lb in iter(proc.stdout.readline, b''):
                try:
                    so_lines.append(lb.decode('utf-8'))
                except UnicodeDecodeError:
                    so_lines.append(lb.decode('gbk', errors='ignore'))
            for lb in iter(proc.stderr.readline, b''):
                try:
                    se_lines.append(lb.decode('utf-8'))
                except UnicodeDecodeError:
                    se_lines.append(lb.decode('gbk', errors='ignore'))
        except Exception as e:
            _logger.debug("stream_reader 操作失败: %s", e)

    try:
        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            bufsize=0, cwd=cwd, startupinfo=startupinfo, env=env,
            creationflags=creationflags)
        # [P484] 规则O 父死子亡：工具执行子进程 Assign 到主进程 Job Object
        try:
            from common.L3_0_base.os_abstraction import get_os_adapter
            get_os_adapter()._assign_to_job(process)
        except Exception as e:
            _logger.debug("execute_process 操作失败: %s", e)
        process_id = str(process.pid)
        active_processes[process_id] = process
        start_t = time.time()
        t = threading.Thread(target=stream_reader, args=(
            process, full_stdout, full_stderr), daemon=True)
        t.start()
        while t.is_alive():
            if time.time() - start_t > timeout or len(stop_signal) > 0:
                process.kill()
                if time.time() - start_t > timeout:
                    full_stdout.append(
                        "\n[Timeout Error] 超时强制终止")
                else:
                    full_stdout.append(
                        "\n[Stopped] 用户强制终止")
                break
            time.sleep(1)
        t.join(timeout=1)
        exit_code = process.poll()
        if process_id in active_processes:
            del active_processes[process_id]
        stdout_str = "".join(full_stdout)
        stderr_str = "".join(full_stderr)
        status = "success" if exit_code == 0 else "error"
        et_ms = (time.time() - start_time) * 1000
        return ToolResult(
            status=status,
            stdout=smart_format(stdout_str, max_str_len=10000,
                                omit_str='\n\n[omitted long output]\n\n'),
            stderr=stderr_str,
            exit_code=exit_code if exit_code is not None else -1,
            msg=f"Exit Code: {exit_code} (Time: {et_ms:.2f}ms)",
            execution_time_ms=et_ms)
    except Exception as e:
        if 'process' in locals():
            process.kill()
        et_ms = (time.time() - start_time) * 1000
        return ToolResult(
            status="error", stderr=str(e),
            msg=f"执行异常: {e}", execution_time_ms=et_ms)
