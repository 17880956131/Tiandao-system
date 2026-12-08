# -*- coding: utf-8 -*-
"""
内置工具处理器子模块

包含：ToolSystem 内置工具的实现方法
从 tool_system_core.py 拆分，行数 ≤200
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import os
from datetime import datetime
from typing import Dict, Any, List, Optional

from .tool_fileops import file_read, file_write, file_patch


class ToolHandlers(ToolBase):
    @staticmethod
    def echo(text: str) -> Dict[str, Any]:
        return {'status': 'success', 'result': text}

    @staticmethod
    def add(a: float, b: float) -> Dict[str, Any]:
        return {'status': 'success', 'result': a + b}

    @staticmethod
    def subtract(a: float, b: float) -> Dict[str, Any]:
        return {'status': 'success', 'result': a - b}

    @staticmethod
    def multiply(a: float, b: float) -> Dict[str, Any]:
        return {'status': 'success', 'result': a * b}

    @staticmethod
    def divide(a: float, b: float) -> Dict[str, Any]:
        if b == 0:
            return {'status': 'error', 'message': 'Division by zero'}
        return {'status': 'success', 'result': a / b}

    @staticmethod
    def code_run(code_runner, code: str, code_type: str = "python",
                 timeout: int = 60, cwd: Optional[str] = None,
                 stop_signal: Optional[List] = None) -> Dict[str, Any]:
        result = code_runner.run(code, code_type, timeout, cwd, stop_signal)
        return result.to_dict()

    @staticmethod
    def file_read_handler(path: str, start: int = 1,
                          keyword: Optional[str] = None,
                          count: int = 200,
                          show_linenos: bool = True) -> Dict[str, Any]:
        content = file_read(path, start, keyword, count, show_linenos)
        return {'status': 'success', 'content': content}

    @staticmethod
    def file_write_handler(path: str, content: str,
                           mode: str = "overwrite") -> Dict[str, Any]:
        result = file_write(path, content, mode)
        return result.to_dict()

    @staticmethod
    def file_patch_handler(path: str, old_content: str,
                           new_content: str) -> Dict[str, Any]:
        result = file_patch(path, old_content, new_content)
        return result.to_dict()

    @staticmethod
    def file_exists(path: str) -> Dict[str, Any]:
        exists = os.path.exists(path)
        return {'status': 'success', 'result': exists, 'path': path}

    @staticmethod
    def dir_list(path: str = ".",
                 pattern: str = "*") -> Dict[str, Any]:
        try:
            abs_path = os.path.abspath(path)
            if not os.path.exists(abs_path):
                return {'status': 'error',
                        'message': f'Path not found: {path}'}
            items = os.listdir(abs_path)
            if pattern != "*":
                items = [i for i in items if i.match(pattern)]
            return {'status': 'success', 'path': abs_path,
                    'items': items, 'count': len(items)}
        except Exception as e:
            return {'status': 'error', 'message': str(e)}

    @staticmethod
    def get_time(format: str = "%Y-%m-%d %H:%M:%S") -> Dict[str, Any]:
        now = datetime.now()
        return {
            'status': 'success',
            'timestamp': now.timestamp(),
            'datetime': now.strftime(format),
            'iso': now.isoformat()
        }
