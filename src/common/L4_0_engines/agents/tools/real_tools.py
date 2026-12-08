# -*- coding: utf-8 -*-
"""真实工具执行模块 — Phase 1 补全执行链末端

实现真实的工具 handler：
  - execute_code: 接入 SandboxRunner，代码真执行
  - write_file/read_file: 走 path_canon，文件真落盘/读盘
  - search_knowledge: 接入知识检索

按规则 J：继承 BaseToolIntegrator，统一注册模式。
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import logging
import os
import time
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

from common.L3_0_base.base.tool.integrator import BaseToolIntegrator
from common.L3_0_base.base.tool.tool_registry import (
    FunctionTool, ToolCategory, ToolParameter, BaseToolRegistry,
)
from common.L2_0_tools.path.canon import path_canon

_default_registry: BaseToolRegistry = None


def get_default_registry() -> BaseToolRegistry:
    """获取默认工具注册表"""
    global _default_registry
    if _default_registry is None:
        _default_registry = BaseToolRegistry()
    return _default_registry


class RealFileToolsIntegrator(BaseToolIntegrator):
    """真实文件操作工具集成器"""

    tool_name = "real_file_tools"
    description = "真实文件操作工具 (read_file/write_file/list_files)"
    version = "1.0"

    def _do_register(self) -> Dict[str, Any]:
        reg = get_default_registry()
        registered = []

        def _read_file(path: str) -> str:
            p = path_canon.resolve_path(path)
            if not p.exists():
                return f"文件不存在: {path}"
            if not p.is_file():
                return f"不是文件: {path}"
            try:
                with open(p, "r", encoding="utf-8") as f:
                    return f.read()[:10000]
            except Exception as e:
                return f"读取失败: {e}"

        def _write_file(path: str, content: str, append: bool = False) -> str:
            p = path_canon.resolve_path(path)
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
                mode = "a" if append else "w"
                with open(p, mode, encoding="utf-8") as f:
                    f.write(content)
                return f"文件已保存: {path}"
            except Exception as e:
                return f"写入失败: {e}"

        def _list_files(path: str = ".") -> List[str]:
            p = path_canon.resolve_path(path)
            if not p.exists():
                return [f"路径不存在: {path}"]
            try:
                items = []
                for entry in sorted(p.iterdir()):
                    prefix = "📁" if entry.is_dir() else "📄"
                    size = f" ({entry.stat().st_size} bytes)" if entry.is_file() else ""
                    items.append(f"{prefix} {entry.name}{size}")
                return items
            except Exception as e:
                return [f"列出失败: {e}"]

        reg.register(FunctionTool(
            name="read_file",
            description="读取文件内容",
            func=_read_file,
            category=ToolCategory.FILE,
            parameters=[ToolParameter(
                name="path", type="string", description="文件路径")],
            tags=["file", "read"],
        ))
        registered.append("read_file")

        reg.register(FunctionTool(
            name="write_file",
            description="写入文件内容",
            func=_write_file,
            category=ToolCategory.FILE,
            parameters=[
                ToolParameter(name="path", type="string", description="文件路径", required=True),
                ToolParameter(name="content", type="string", description="文件内容", required=True),
                ToolParameter(name="append", type="boolean", description="是否追加", default=False),
            ],
            tags=["file", "write"],
        ))
        registered.append("write_file")

        reg.register(FunctionTool(
            name="list_files",
            description="列出目录内容",
            func=_list_files,
            category=ToolCategory.FILE,
            parameters=[ToolParameter(
                name="path", type="string", description="目录路径", default=".")],
            tags=["file", "list"],
        ))
        registered.append("list_files")

        return {"status": "ok", "registered": registered}


class RealCodeToolsIntegrator(BaseToolIntegrator):
    """真实代码执行工具集成器"""

    tool_name = "real_code_tools"
    description = "真实代码执行工具 (execute_code)"
    version = "1.0"

    def _do_register(self) -> Dict[str, Any]:
        reg = get_default_registry()
        registered = []

        def _execute_code(code: str, language: str = "python", timeout_ms: int = 10000) -> str:
            try:
                from common.L4_0_engines.research.claw.tool.system import (
                    SandboxRunner,
                )

                runner = SandboxRunner(mode="workspace", workspace_dir=".")
                result = runner.execute(code, language=language, timeout_ms=timeout_ms)
                if result.get("ok"):
                    stdout = result.get("stdout", "")
                    stderr = result.get("stderr", "")
                    output = ""
                    if stdout:
                        output += f"输出:\n{stdout}"
                    if stderr:
                        output += f"\n错误:\n{stderr}"
                    return output.strip() or "代码执行完成(无输出)"
                else:
                    return f"执行失败: {result.get('error', '')}"
            except Exception as e:
                return f"执行器初始化失败: {e}"

        reg.register(FunctionTool(
            name="execute_code",
            description="执行代码（Python/Shell）",
            func=_execute_code,
            category=ToolCategory.SYSTEM,
            parameters=[
                ToolParameter(name="code", type="string", description="要执行的代码", required=True),
                ToolParameter(name="language", type="string", description="语言(python/shell)", default="python"),
                ToolParameter(name="timeout_ms", type="int", description="超时时间(毫秒)", default=10000),
            ],
            tags=["code", "execute", "sandbox"],
        ))
        registered.append("execute_code")

        return {"status": "ok", "registered": registered}


_KG_SINGLETON = None


def _get_knowledge_graph():
    """获取知识图谱单例（懒加载 + 加载持久化数据，避免每次工具调用重建空图）。"""
    global _KG_SINGLETON
    if _KG_SINGLETON is None:
        from common.L3_0_base.models_cognitive.kg.graph import KnowledgeGraph
        kg = KnowledgeGraph()
        _kg_file = path_canon.resolve_path("data/knowledge/knowledge_graph.json")
        if _kg_file and _kg_file.exists():
            try:
                kg.load_from_file(str(_kg_file))
            except Exception as e:
                logger.warning("知识图谱加载失败: %s", e)
        _KG_SINGLETON = kg
    return _KG_SINGLETON


class RealKnowledgeToolsIntegrator(BaseToolIntegrator):
    """真实知识检索工具集成器"""

    tool_name = "real_knowledge_tools"
    description = "真实知识检索工具 (search_knowledge)"
    version = "1.0"

    def _do_register(self) -> Dict[str, Any]:
        reg = get_default_registry()
        registered = []

        def _search_knowledge(query: str) -> str:
            try:
                kg = _get_knowledge_graph()
                raw = kg.query(query)
                # kg.query 返回 dict {"status","results","count"}，需解析后取列表
                if isinstance(raw, dict):
                    results = raw.get("results") or []
                else:
                    results = raw or []
                if results:
                    lines = []
                    for r in results[:5]:
                        if not isinstance(r, dict):
                            continue
                        if r.get("type") == "node":
                            attrs = r.get("attributes", {})
                            label = attrs.get("label", r.get("id", "?")) if isinstance(attrs, dict) else r.get("id", "?")
                            desc = attrs.get("description", "") if isinstance(attrs, dict) else ""
                            lines.append(f"- {label}: {str(desc)[:100]}")
                        else:
                            lines.append(
                                f"- {r.get('source', '?')} → {r.get('target', '?')} "
                                f"[{r.get('relation', '?')}]"
                            )
                    if lines:
                        return "\n".join(lines)
                return f"未找到关于 '{query}' 的知识"
            except Exception as e:
                return f"检索失败: {e}"

        reg.register(FunctionTool(
            name="search_knowledge",
            description="搜索知识图谱",
            func=_search_knowledge,
            category=ToolCategory.COGNITION,
            parameters=[ToolParameter(
                name="query", type="string", description="搜索关键词", required=True)],
            tags=["knowledge", "search", "graph"],
        ))
        registered.append("search_knowledge")

        return {"status": "ok", "registered": registered}


class RealSystemOpsIntegrator(BaseToolIntegrator):
    """真实系统操作工具集成器（P460 阶段二：清理 C 盘）"""

    tool_name = "real_system_ops"
    description = "真实系统操作工具 (scan_temp/cleanup_temp)"
    version = "1.0"

    def _do_register(self) -> Dict[str, Any]:
        from common.L4_0_engines.agents.tools.system_ops import (
            execute_cleanup, scan_cleanup_targets, _fmt)
        reg = get_default_registry()
        registered = []

        def _scan_temp() -> str:
            s = scan_cleanup_targets()
            return (f"发现 {s['total_files']} 个临时文件，共 {_fmt(s['total_bytes'])}，"
                    f"分布在 {len(s['dirs'])} 个目录")

        def _cleanup_temp(dry_run: bool = True) -> str:
            r = execute_cleanup(dry_run=dry_run)
            if dry_run:
                return (f"预览：{r['total_files']} 个临时文件，共 {r['total_human']}"
                        f"（dry_run 未删，确认后设 dry_run=false 执行）")
            return f"已清理 {r['removed_files']} 个临时文件，释放 {r['freed_human']}"

        reg.register(FunctionTool(
            name="scan_temp",
            description="扫描 C 盘临时文件（%TEMP%/%LOCALAPPDATA%\\Temp），返回文件数与占用空间",
            func=_scan_temp,
            category=ToolCategory.SYSTEM,
            parameters=[],
            tags=["system", "cleanup", "scan"],
        ))
        registered.append("scan_temp")

        reg.register(FunctionTool(
            name="cleanup_temp",
            description="清理 C 盘临时文件（默认 dry_run 预览；dry_run=false 实际删除）",
            func=_cleanup_temp,
            category=ToolCategory.SYSTEM,
            parameters=[ToolParameter(
                name="dry_run", type="boolean", description="是否只预览不删除", default=True)],
            tags=["system", "cleanup", "disk"],
        ))
        registered.append("cleanup_temp")

        return {"status": "ok", "registered": registered}


def register_real_tools():
    """注册所有真实工具 — 兼容旧接口"""
    integrators = [
        RealFileToolsIntegrator,
        RealCodeToolsIntegrator,
        RealKnowledgeToolsIntegrator,
        RealSystemOpsIntegrator,
        # [P76] 通用 HTTP 工具（限流，L8 降级；缺模块不阻塞）
        _get_web_tools_integrator(),
    ]
    results = []
    for cls in integrators:
        if cls is None:
            continue
        integrator = cls()
        result = integrator.register()
        results.append(result)
    return {"status": "ok", "integrators": results}


def _get_web_tools_integrator():
    """P76 HTTP 工具懒加载（L8：缺依赖返回 None 跳过）"""
    try:
        from common.L4_0_engines.agents.tools.web_tools import RealWebToolsIntegrator
        return RealWebToolsIntegrator
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("HTTP 工具注册跳过: %s", str(e)[:100])
        return None


if __name__ == "__main__":
    results = register_real_tools()
    print(f"真实工具注册完成: {results}")




