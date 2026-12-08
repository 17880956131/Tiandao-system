# -*- coding: utf-8 -*-
"""
文件操作工具模块

包含：文件读取、文件写入、文件局部修改
"""

import os
import time
from typing import Optional

from .tool_runner import ToolResult


def file_read(path: str, start: int = 1, keyword: Optional[str] = None,
              count: int = 200, show_linenos: bool = True) -> str:
    try:
        if not os.path.isabs(path):
            path = os.path.abspath(path)

        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            lines = f.readlines()

        total_lines = len(lines)

        if keyword:
            keyword_lower = keyword.lower()
            for i, line in enumerate(lines):
                if keyword_lower in line.lower():
                    start = max(1, i + 1 - count // 3)
                    break

        start = max(1, start)
        end = min(start + count - 1, total_lines)

        result_lines = []
        for i in range(start - 1, end):
            line = lines[i].rstrip('\r\n')
            if len(line) > 8000:
                line = line[:8000] + " ... [TRUNCATED]"
            result_lines.append((i + 1, line))

        result = ""
        if show_linenos:
            remaining = total_lines - end
            total_tag = f"[FILE] Total {total_lines} lines, showing {start}-{end}"
            if remaining > 0:
                total_tag += f" (+{remaining} more)"
            result = total_tag + "\n"

        for line_no, line_content in result_lines:
            if show_linenos:
                result += f"{line_no}|{line_content}\n"
            else:
                result += line_content + "\n"

        if end < total_lines:
            result += f"\n... ({total_lines - end} more lines)"

        return result

    except FileNotFoundError:
        return f"Error: File not found: {path}"
    except Exception as e:
        return f"Error: {str(e)}"


def file_write(path: str, content: str, mode: str = "overwrite") -> ToolResult:
    start_time = time.time()
    try:
        if not os.path.isabs(path):
            path = os.path.abspath(path)

        os.makedirs(os.path.dirname(path), exist_ok=True)

        if mode == "append":
            with open(path, 'a', encoding='utf-8') as f:
                f.write(content)
            msg = f"Appended {len(content)} bytes to {path}"
        elif mode == "prepend":
            if os.path.exists(path):
                with open(path, 'r', encoding='utf-8') as f:
                    old_content = f.read()
            else:
                old_content = ""
            with open(path, 'w', encoding='utf-8') as f:
                f.write(content + old_content)
            msg = f"Prepended {len(content)} bytes to {path}"
        else:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(content)
            msg = f"Wrote {len(content)} bytes to {path}"

        execution_time_ms = (time.time() - start_time) * 1000
        return ToolResult(status="success", stdout=msg, exit_code=0,
                          msg=f"Success: {msg}", execution_time_ms=execution_time_ms)

    except Exception as e:
        execution_time_ms = (time.time() - start_time) * 1000
        return ToolResult(status="error", stderr=str(e),
                          msg=f"写入异常: {e}", execution_time_ms=execution_time_ms)


def file_patch(path: str, old_content: str, new_content: str) -> ToolResult:
    start_time = time.time()
    try:
        if not os.path.isabs(path):
            path = os.path.abspath(path)

        if not os.path.exists(path):
            return ToolResult(
                status="error", msg="文件不存在",
                execution_time_ms=(time.time() - start_time) * 1000)

        if not old_content:
            return ToolResult(
                status="error", msg="old_content 为空,请确认 arguments",
                execution_time_ms=(time.time() - start_time) * 1000)

        with open(path, 'r', encoding='utf-8') as f:
            full_text = f.read()

        count = full_text.count(old_content)

        if count == 0:
            return ToolResult(
                status="error", msg="未找到匹配的旧文本块",
                execution_time_ms=(time.time() - start_time) * 1000)
        if count > 1:
            return ToolResult(
                status="error", msg=f"找到 {count} 处匹配,无法确定唯一位置",
                execution_time_ms=(time.time() - start_time) * 1000)

        updated_text = full_text.replace(old_content, new_content)

        with open(path, 'w', encoding='utf-8') as f:
            f.write(updated_text)

        execution_time_ms = (time.time() - start_time) * 1000
        return ToolResult(
            status="success", msg="文件局部修改成功",
            execution_time_ms=execution_time_ms)

    except Exception as e:
        execution_time_ms = (time.time() - start_time) * 1000
        return ToolResult(status="error", msg=str(e),
                          execution_time_ms=execution_time_ms)
