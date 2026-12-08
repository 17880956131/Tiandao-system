# -*- coding: utf-8 -*-
"""补丁-DSH① — PTC 程序化工具调用桥接（多步工具编排脚本）

DSH PTC（Code Mode SDK）参考落地：模型输出不再限于单步工具标记，
而是生成一段 **Python 编排脚本**（`<|tool_script_start|>` 包裹），
脚本内用受限 `tool(name, **args)` 函数组合多步工具调用 →
受限沙箱执行（AST 静态检查 + 工具调用计数上限）→ 每步结果回注
上下文 → 重新生成（复用补丁30 ReAct 链）。与用户偏好
"程序合成输出可读 Python 代码"一致。

硬约束落实：
  - 补丁方法论：本模块为新补丁；e2e_language_bridge.py 仅 2 行接线（脚本桥接优先，未命中回落补丁30）
  - 复用不重造：工具执行复用 BaseToolRegistry/real_tools；防递归复用线程本地模式；
    _tools_to_text/_safe_execute/_strip_markers 语义对齐补丁30
  - 配置驱动：TIANDAO_TOOLSCRIPT_ENABLED（默认 1 开，用户拍板 2026-08-14；=0 可关回补丁30 行为）/
    TIANDAO_TOOLSCRIPT_MAX_STEPS（工具调用上限，防失控）
  - 沙箱：AST 黑名单（禁 import/危险内置/危险属性）+ 受限 __builtins__ 白名单 +
    工具调用计数上限；脚本自身异常 → 整脚本降级返回原文（L8）
  - L8：任何异常/未启用/无脚本标记 → 原样返回 text_out，绝不阻塞生成链路
"""
from __future__ import annotations

import ast
import json
import logging
import os
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from common.L4_0_engines.tools.tool_call_bridge import TOOL_CALL_START
# [源码精读-优化④] DRY：复用补丁30 _tools_to_text（确定性排序 + 必填标注），删除本地重复实现
from common.L4_0_engines.cognitive.tool_call_patch import _tools_to_text
_logger = logging.getLogger(__name__)

# [P278 §6.4] 交互轨迹旁路记录钩子（配置驱动默认关；缺失/异常不影响脚本桥接，L8）
try:
    from common.L4_0_engines.cognitive.tool_trajectory_recorder import (
        record_tool_call_step as _record_traj_step,
    )
except Exception as e:  # noqa: BLE001 — 轨迹记录属旁路
    _logger.warning("tool_script_patch 执行失败: %s", e)
    def _record_traj_step(*_a: Any, **_k: Any) -> bool:  # type: ignore[misc]
        return False


# ── 配置（环境变量可覆盖，缺省合理默认） ──
# [2026-08-14 用户拍板] 默认开启（PTC 程序化工具调用生产启用）；可 TIANDAO_TOOLSCRIPT_ENABLED=0 显式关闭回到补丁30 行为
_ENABLED = os.environ.get("TIANDAO_TOOLSCRIPT_ENABLED", "1") != "0"
_MAX_STEPS = max(1, int(os.environ.get("TIANDAO_TOOLSCRIPT_MAX_STEPS", "10")))
# [源码精读-优化①] 沙箱三重预算（对齐 DSH code-runtime）：墙钟超时 + 结果字节上限
_MAX_WALL_MS = max(100, int(os.environ.get("TIANDAO_TOOLSCRIPT_MAX_WALL_MS", "5000")))
_MAX_RESULT_CHARS = max(200, int(os.environ.get("TIANDAO_TOOLSCRIPT_MAX_RESULT_CHARS", "4000")))


class ScriptExecError(Exception):
    """脚本执行失败分类异常（对齐 DSH code-runtime 失败分类正交）

    kind ∈ {sandbox, timeout, limit, script}：
      - sandbox: AST 静态检查拒绝（禁 import/危险内置/危险属性）
      - timeout: 墙钟超时（防 while True 死循环卡死生成线程）
      - limit:   工具调用超限或结果字节超限
      - script:  脚本自身其它异常
    """

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind

# 脚本标记（与补丁30 单步标记并列；命中脚本标记优先）
SCRIPT_START = "<|tool_script_start|>"
SCRIPT_END = "<|tool_script_end|>"

# 线程本地防递归标志（独立于补丁30，脚本桥接内部重生成短路）
_tls = threading.local()

# 工具注册中心懒加载缓存（与补丁30 共享同一注册表真相源）
_registry: Any = None
_registry_lock = threading.Lock()

# ── 沙箱黑名单 ──
_BANNED_IMPORTS = ("import", "open", "input", "breakpoint", "__import__",
                   "eval", "exec", "globals", "locals", "compile")
_BANNED_ATTRS = ("system", "popen", "subprocess", "remove", "unlink",
                 "rmdir", "mkdir", "write", "read", "chmod", "getattr",
                 "setattr", "delattr", "__import__", "os", "sys", "socket",
                 "shutil", "pathlib", "requests", "urllib")


def _ensure_registry() -> Any:
    """懒加载工具注册中心：复用补丁30 同一注册表（L3 统一真相源）"""
    global _registry
    if _registry is not None:
        return _registry
    with _registry_lock:
        if _registry is None:
            try:
                from common.L4_0_engines.tools.tool_call_bridge import (
                    _ensure_registry as _bridge_registry,
                )
                _registry = _bridge_registry()
            except Exception as e:  # noqa: BLE001 — L8
                _logger.debug("_ensure_registry 执行失败: %s", e)
                try:
                    from common.L4_0_engines.agents.tools.real_tools import (
                        get_default_registry,
                        register_real_tools,
                    )
                    _registry = get_default_registry()
                    if _registry is None or not _registry.has_tool("read_file"):
                        register_real_tools()
                except Exception as e:  # noqa: BLE001 — L8 降级
                    _logger.warning("工具注册中心初始化失败(回退空表): %s", e)
                    _registry = None
    return _registry


def _safe_execute(registry: Any, name: str, args: Any) -> Any:
    """安全执行单个工具（单工具异常不中断整脚本）"""
    try:
        return registry.execute(name, **(args if isinstance(args, dict) else {}))
    except Exception as e:  # noqa: BLE001
        _logger.error("工具执行失败 [%s]: %s", name, e)
        return {"error": str(e)}


def _extract_script(text: str) -> Optional[str]:
    """提取 `<|tool_script_start|>` 与 `<|tool_script_end|>` 之间脚本；无结束标记→取到文本尾"""
    if SCRIPT_START not in text:
        return None
    head = text.split(SCRIPT_START, 1)[1]
    if SCRIPT_END in head:
        return head.split(SCRIPT_END, 1)[0].strip()
    return head.strip()


def _check_script_safety(tree: ast.AST) -> None:
    """AST 静态安全检查：禁 import/危险内置/危险属性访问，违规抛 ScriptExecError('sandbox')"""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ScriptExecError(
                "sandbox", f"沙箱禁止 import: 行 {getattr(node, 'lineno', '?')}")
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in _BANNED_IMPORTS:
                raise ScriptExecError("sandbox", f"沙箱禁止调用 {func.id}")
            if isinstance(func, ast.Attribute) and func.attr in _BANNED_ATTRS:
                raise ScriptExecError("sandbox", f"沙箱禁止属性 {func.attr}")


def _exec_script(script: str, registry: Any) -> List[Dict[str, Any]]:
    """受限沙箱执行编排脚本，返回每步工具调用结果列表

    三重预算（对齐 DSH code-runtime，防脚本卡死/撑爆上下文）：
      - 墙钟超时：`sys.settrace` 行级检查（纯 Python 死循环 `while True` 也能中断）
      - 结果字节上限：单步工具结果超限 → 截断 + truncated 标记
      - 工具调用上限：_MAX_STEPS
    命名空间仅暴露 tool() 与 __builtins__ 白名单（无 IO/系统访问）。
    失败分类：sandbox / timeout / limit / script（ScriptExecError.kind）。
    """
    tree = ast.parse(script, mode="exec")
    _check_script_safety(tree)
    results: List[Dict[str, Any]] = []
    wall_start = time.monotonic()
    wall_limit_s = _MAX_WALL_MS / 1000.0

    def _trace(frame: Any, event: str, arg: Any) -> Any:
        """行级墙钟护栏：超时抛 TimeoutError 中断脚本（对纯 CPU 死循环有效）"""
        if time.monotonic() - wall_start > wall_limit_s:
            raise ScriptExecError(
                "timeout", f"脚本墙钟超时(>{_MAX_WALL_MS}ms)")
        return _trace

    def tool(name: str, **args: Any) -> Any:
        if time.monotonic() - wall_start > wall_limit_s:
            raise ScriptExecError(
                "timeout", f"脚本墙钟超时(>{_MAX_WALL_MS}ms)")
        if len(results) >= _MAX_STEPS:
            raise ScriptExecError("limit", f"工具调用超限({_MAX_STEPS})")
        r = _safe_execute(registry, name, args)
        # 结果字节上限：超限截断 + truncated 标记（防超大结果撑爆回注上下文）
        try:
            r_str = json.dumps(r, ensure_ascii=False, default=str)
        except Exception as e:  # noqa: BLE001 — 不可序列化结果按 str 兜底
            _logger.warning("tool 执行失败: %s", e)
            r_str = str(r)
        if len(r_str) > _MAX_RESULT_CHARS:
            r = {"truncated": True, "reason": "result_too_large",
                 "preview": r_str[:_MAX_RESULT_CHARS] + "..."}
        results.append({"name": name, "args": args, "result": r})
        return r

    safe_builtins: Dict[str, Callable[..., Any]] = {
        "len": len, "range": range, "sum": sum, "min": min, "max": max,
        "abs": abs, "list": list, "dict": dict, "str": str, "int": int,
        "float": float, "bool": bool, "round": round, "sorted": sorted,
        "enumerate": enumerate, "zip": zip, "print": lambda *a, **k: None,
    }
    ns: Dict[str, Any] = {"tool": tool, "__builtins__": safe_builtins}
    old_trace = sys.gettrace()
    try:
        sys.settrace(_trace)
        exec(compile(tree, "<tool_script>", "exec"), ns, ns)
    except ScriptExecError as e:
        _logger.warning("_exec_script 执行失败: %s", e)
        raise
    except Exception as e:  # noqa: BLE001 — 脚本自身异常分类 script
        raise ScriptExecError("script", str(e)) from e
    finally:
        sys.settrace(old_trace)
    return results


def _strip_script_markers(text: str) -> str:
    """兜底剥离残留脚本标记，防止原始脚本泄露给用户"""
    out = text
    for mark in (SCRIPT_START, SCRIPT_END):
        if mark in out:
            out = out.split(mark)[0].strip()
    # 补丁30 单步标记也剥离（若重生成文本仍含）
    if TOOL_CALL_START in out:
        out = out.split(TOOL_CALL_START)[0].strip()
    return out


def tool_script_gateway(bridge: Any, core: Any, user_text: str, text_out: str,
                        max_len: int = 32, temperature: float = 0.7,
                        top_k: int = 20) -> str:
    """PTC 脚本工具桥接：检测脚本标记 → 沙箱执行 → 回注 → 重生成

    Args:
        bridge: E2ELanguageBridge 实例（重生成复用 generate_with_intent）
        core: CognitiveMatrixCore 实例
        user_text: 本轮用户输入
        text_out: 模型已生成文本（可能含 <|tool_script_start|> 标记）

    Returns:
        最终回复文本；未启用/无脚本标记/无工具/任何异常 → 原样返回（L8）
    """
    if not _ENABLED or not text_out or SCRIPT_START not in text_out:
        return text_out
    if getattr(_tls, "in_script_gateway", False):
        return text_out  # 防递归
    _tls.in_script_gateway = True
    try:
        script = _extract_script(text_out)
        if not script:
            return text_out
        registry = _ensure_registry()
        if registry is None or len(registry) == 0:
            _logger.info("脚本工具桥接跳过：无可用工具")
            return text_out

        results = _exec_script(script, registry)
        if not results:
            return text_out

        # [P278 §6.4] 交互轨迹旁路记录：(state, thought, action, observation) × N
        # enabled=false（默认）→ 零成本空操作，不改变任何现有行为
        for _idx, _step in enumerate(results):
            _record_traj_step("tool_script", user_text, script, _step["name"],
                              _step["args"], _step["result"], _idx)

        # 回注：可用工具提示 + 用户输入 + 脚本 + 每步工具响应 → 重生成
        tool_hint = _tools_to_text(registry)
        ctx = user_text or ""
        if tool_hint:
            ctx = f"可用工具:\n{tool_hint}\n\n用户: {ctx}"
        ctx += f"\n模型脚本:\n{SCRIPT_START}\n{script}\n{SCRIPT_END}"
        for step in results:
            ctx += (f"\n工具 {step['name']}({step['args']}) → "
                    f"{step['result']}")
        _res = bridge.generate_with_intent(
            core, ctx, max_len=max_len,
            temperature=temperature, top_k=top_k,
        )
        if _res and _res.get("text"):
            return _strip_script_markers(_res["text"])
        return text_out
    except ScriptExecError as e:  # noqa: BLE001 — L8 降级（失败分类正交，L13 可观测）
        _logger.warning("脚本工具桥接降级(原样返回) kind=%s: %s", e.kind, e)
        return text_out
    except Exception as e:  # noqa: BLE001 — L8 全面降级（含沙箱拒绝）
        _logger.warning("脚本工具桥接降级(原样返回): %s", e)
        return text_out
    finally:
        _tls.in_script_gateway = False


__all__ = ["tool_script_gateway", "SCRIPT_START", "SCRIPT_END"]
