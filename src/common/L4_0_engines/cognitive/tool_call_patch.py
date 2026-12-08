# -*- coding: utf-8 -*-
"""补丁30 — Phase 2 能力扩散·路径B：工具调用桥接（语言生成出口接线）

在 E2ELanguageBridge.generate_with_intent 解码文本后接入：
模型输出含 `<|tool_call_start|>` 特殊标记 → 解析工具调用 → 执行真实工具
（复用 BaseToolRegistry 统一真相源 + real_tools 真实工具）→ 工具结果回注
输入上下文 → 重新生成（ReAct 模式，多轮）。

硬约束落实：
  - 补丁方法论：全部逻辑在本模块，原文件（e2e_language_bridge.py）仅 4 行接线
  - L8 降级：任何异常/无工具/未启用 → 原样返回 text_out，绝不阻塞生成链路
  - 配置驱动：开关/轮次上限/超时走环境变量（TIANDAO_TOOLCALL_*），缺省合理默认
  - 防递归：线程本地标志，gateway 内部触发的重生成直接短路，避免无限循环
  - 复用不重造：解析复用 ToolCallParser；执行复用 BaseToolRegistry.execute；
    工具集复用 real_tools 真实工具（read_file/write_file/list_files/
    execute_code/search_knowledge），不新增重复实现
"""
from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any, Optional

from common.L4_0_engines.tools.tool_call_bridge import (
    ToolCallParser,
    TOOL_CALL_START,
)
_logger = logging.getLogger(__name__)

# [P278 §6.4] 交互轨迹旁路记录钩子（配置驱动默认关；缺失/异常不影响工具桥接，L8）
try:
    from common.L4_0_engines.cognitive.tool_trajectory_recorder import (
        record_tool_call_step as _record_traj_step,
    )
except Exception as e:  # noqa: BLE001 — 轨迹记录属旁路
    _logger.warning("tool_call_patch 执行失败: %s", e)
    def _record_traj_step(*_a: Any, **_k: Any) -> bool:  # type: ignore[misc]
        return False


# ── 配置（环境变量可覆盖，缺省合理默认） ──
_ENABLED = os.environ.get("TIANDAO_TOOLCALL_ENABLED", "1") != "0"
_MAX_ROUNDS = max(1, int(os.environ.get("TIANDAO_TOOLCALL_MAX_ROUNDS", "3")))
# [源码精读-优化②] 循环卫生：连续同参工具调用上限（对齐 DSH repeat-tool-reminder）
# 模型反复输出同一工具同一参数（如连续 read_file 同路径）→ 停止重生成防空耗；0=关闭
_REPEAT_LIMIT = max(0, int(os.environ.get("TIANDAO_TOOLCALL_REPEAT_LIMIT", "3")))
# [源码精读-优化④/工具 schema 注入生成上下文] 外部魂 system_prompt 携带可用工具
# [2026-08-14 用户拍板] 默认开启；可 TIANDAO_TOOLSCHEMA_INJECT=0 显式关闭回到空 prompt
_INJECT_SCHEMA = os.environ.get("TIANDAO_TOOLSCHEMA_INJECT", "1") != "0"

# 线程本地防递归标志
_tls = threading.local()

# 工具注册中心懒加载缓存
_registry: Any = None
_registry_lock = threading.Lock()


def _ensure_registry() -> Any:
    """懒加载工具注册中心：复用 real_tools 默认注册表（L3 统一真相源）

    - 注册表为空 → 注册真实工具（文件/代码/知识，可真实执行）
    - 已非空 → 直接复用（可能已由其他模块初始化）
    - 任何失败 → 返回空表（gateway 侧判空短路，L8）
    """
    global _registry
    if _registry is not None:
        return _registry
    with _registry_lock:
        if _registry is None:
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
                try:
                    from common.L3_0_base.base.tool.tool_registry import (
                        BaseToolRegistry,
                    )
                    _registry = BaseToolRegistry()
                except Exception as e:
                    _logger.warning("_ensure_registry 执行失败: %s", e)
                    _registry = None
    return _registry


def _tools_to_text(registry: Any) -> str:
    """把已注册工具的 schema 文本化，供回注上下文语义参考

    [源码精读-优化④] 对齐 DSH system-prompt 确定性排序 + 参数必填标注：
      - 工具按名称 lexicographic 排序（跨机器/跨注册序稳定可复现）
      - 参数格式 `name:type(必填/可选)`（required=True 必填，有 default 可选）
    文本形式：`- 工具名(参数): 描述`，使 `_text_to_semantic` 能感知可用工具。
    """
    try:
        metas = sorted(
            registry.list_tools(),
            key=lambda m: str(getattr(m, "name", "") or ""))
        lines = []
        for m in metas:
            params = getattr(m, "parameters", None) or []
            param_parts = []
            for p in params:
                pname = str(getattr(p, "name", "?") or "?")
                ptype = str(getattr(p, "type", "") or "")
                required = bool(getattr(p, "required", True))
                mark = "必填" if required else "可选"
                param_parts.append(f"{pname}:{ptype}({mark})")
            param_str = ",".join(param_parts)
            lines.append(f"- {m.name}({param_str}): {m.description}")
        return "\n".join(lines)
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("_tools_to_text 执行失败: %s", e)
        return ""


def _safe_execute(registry: Any, name: str, args: Any) -> Any:
    """安全执行单个工具（单工具异常不中断整轮）"""
    try:
        return registry.execute(name, **(args if isinstance(args, dict) else {}))
    except Exception as e:  # noqa: BLE001
        _logger.error("工具执行失败 [%s]: %s", name, e)
        return {"error": str(e)}


def _strip_tool_markers(text: str) -> str:
    """兜底剥离残留工具标记，防止原始标记泄露给用户"""
    if TOOL_CALL_START in text:
        text = text.split(TOOL_CALL_START)[0].strip()
    return text


# [补丁-DSH预引] 工具 schema 注入生成上下文：构建外部魂 system_prompt
def build_tool_system_prompt() -> str:
    """把可用工具 schema 文本化为 system_prompt（模型生成时知晓可用工具）

    配置 TIANDAO_TOOLSCHEMA_INJECT 默认开启（用户拍板 2026-08-14）：
      - 注册表不可用/无工具/显式关闭(=0) → 返回 ""（外部魂原 prompt 行为不变）
      - 开启 → 返回 "可用工具列表:\n- 工具名(参数): 描述 ..."，供外部魂
        （Qwen）生成时自发输出工具标记 → 补丁30 tool_call_gateway 真实执行
    """
    if not _INJECT_SCHEMA:
        return ""
    try:
        registry = _ensure_registry()
        if registry is None or len(registry) == 0:
            return ""
        hint = _tools_to_text(registry)
        if not hint:
            return ""
        return f"可用工具列表:\n{hint}"
    except Exception as e:  # noqa: BLE001 — L8 降级
        _logger.debug("工具 schema 注入降级(空 prompt): %s", e)
        return ""


def tool_call_gateway(bridge: Any, core: Any, user_text: str, text_out: str,
                      max_len: int = 32, temperature: float = 0.7,
                      top_k: int = 20, max_rounds: Optional[int] = None) -> str:
    """Phase 2-路径B 工具调用桥接：检测 → 解析 → 执行 → 回注 → 重生成

    Args:
        bridge: E2ELanguageBridge 实例（重生成复用 generate_with_intent）
        core: CognitiveMatrixCore 实例
        user_text: 本轮用户输入
        text_out: 模型已生成文本（可能含 <|tool_call_start|> 标记）
        max_len/temperature/top_k: 重生成采样参数（与主生成一致）
        max_rounds: 多轮上限（默认走环境变量/3）

    Returns:
        最终回复文本；未启用/无标记/无工具/任何异常 → 原样返回 text_out（L8）
    """
    if not _ENABLED or not text_out or TOOL_CALL_START not in text_out:
        return text_out
    # 防递归：gateway 内部重生成再次进入本函数 → 直接短路
    if getattr(_tls, "in_gateway", False):
        return text_out
    _tls.in_gateway = True
    try:
        registry = _ensure_registry()
        if registry is None or len(registry) == 0:
            _logger.info("工具调用桥接跳过：无可用工具")
            return text_out

        parser = ToolCallParser()
        tool_hint = _tools_to_text(registry)
        rounds = max_rounds or _MAX_ROUNDS
        current = text_out
        # [源码精读-优化②] 循环卫生：连续同参调用检测（DSH repeat-tool-reminder 语义）
        prev_key: Optional[str] = None
        repeat_count = 0

        for _round in range(rounds):
            if TOOL_CALL_START not in current:
                break
            calls = parser.extract_tool_calls(current)
            if not calls:
                break
            _logger.info("工具调用桥接 第%d轮: %d 个工具调用", _round + 1, len(calls))

            # 1) 执行全部工具调用（单个失败不中断）
            results = []
            for tc in calls:
                name = str(tc.get("name", ""))
                args = tc.get("arguments") or {}
                if not name:
                    continue
                # 连续同参检测：规范化 key = (工具名, 参数深排序序列化)
                if _REPEAT_LIMIT > 0:
                    key = (name, json.dumps(args, sort_keys=True,
                                            ensure_ascii=False, default=str))
                    if key == prev_key:
                        repeat_count += 1
                    else:
                        prev_key, repeat_count = key, 1
                    if repeat_count >= _REPEAT_LIMIT:
                        _logger.warning(
                            "工具调用桥接 循环卫生: 连续同参调用 %d 次 (%s)，"
                            "停止重生成防空耗 token", repeat_count, name)
                        return _strip_tool_markers(current)
                results.append((name, _safe_execute(registry, name, args)))
                # [P278 §6.4] 交互轨迹旁路记录：(state, thought, action, observation)
                # enabled=false（默认）→ 零成本空操作，不改变任何现有行为
                _record_traj_step("tool_call", user_text, current, name, args,
                                  results[-1][1], _round)
            if not results:
                break

            # 2) 回注：可用工具提示 + 用户输入 + 模型工具调用 + 工具响应 → 重生成
            tool_ctx = user_text or ""
            if tool_hint:
                tool_ctx = f"可用工具:\n{tool_hint}\n\n用户: {tool_ctx}"
            tool_ctx += f"\n模型: {current}"
            for name, resp in results:
                tool_ctx += f"\n{parser.format_tool_response(name, resp)}"

            try:
                _res = bridge.generate_with_intent(
                    core, tool_ctx, max_len=max_len,
                    temperature=temperature, top_k=top_k,
                )
            except Exception as e:  # noqa: BLE001
                _logger.warning("工具回注重生成失败(保留当前文本): %s", e)
                break
            if not _res or not _res.get("text"):
                break
            current = _res["text"]

        return _strip_tool_markers(current)
    except Exception as e:  # noqa: BLE001 — L8 全面降级
        _logger.warning("工具调用桥接降级(原样返回): %s", e)
        return text_out
    finally:
        _tls.in_gateway = False


__all__ = ["tool_call_gateway", "build_tool_system_prompt"]
