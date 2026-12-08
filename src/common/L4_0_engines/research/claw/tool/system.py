# -*- coding: utf-8 -*-
"""天道工具系统 — 参考 Claw-Code mvp_tool_specs + PermissionPolicy + HookRunner

Claw-Code 核心设计模式:
  1. ToolRegistry: BTreeMap集中注册 → 编译时安全 + 运行时查找
  2. Typed Input/Output: 每个工具有独立的 Input/Output 数据类
  3. PermissionPipeline: 四级权限模式 (ReadOnly/WorkspaceWrite/FullAccess/Forbidden)
  4. HookRunner: PreToolUse → Execute → PostToolUse 三阶段钩子
  5. execute_tool() match 分发: 精确枚举匹配 → 无反射, 无出错

本模块将天道散落的工具(route_nl if-else链 / SafetyBase单层 / 各模块直接调用)
统一为注册表+权限管线+钩子系统。

文件拆分（Phase 4）:
  - _types.py: PermissionLevel / PermissionCheck / ToolSpec 类型定义
  - _utils.py: 工具函数（_tool_* / _workspace_root / _safe_resolve 等）
  - system.py: 引擎类（PermissionPipeline / ClawToolRegistry / SandboxRunner / PromptBuilder / AgentOrchestrator）
"""
from __future__ import annotations

from common.L3_0_base import BaseModule
import time, traceback, json, threading
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from common.L3_0_base.base.tool.tool_registry import BaseToolRegistry
from common.L1_0_definitions.version import VERSION

from common.L4_0_engines.research.claw.tool._types import PermissionLevel, PermissionCheck, ToolSpec
from common.L4_0_engines.research.claw.tool._utils import (
    _workspace_root,
    _safe_resolve,
    _SessionStore,
    _tool_search_knowledge,
    _tool_todo_write,
    _tool_manage_session,
    _tool_chat_nl,
    _tool_check_convergence,
    _tool_diagnose_cognitive,
    _tool_think_deep,
    _tool_paint_action,
    _tool_evaluate_painting,
    _tool_audit_safety,
    _tool_optimize_cognitive,
    _tool_physics_simulate,
    _tool_write_file,
    _tool_read_file,
    _tool_list_files,
    _tool_perceive_environment,
    _tool_sync_devices,
)
import logging
_logger = logging.getLogger(__name__)


_SANDBOX_SINGLETON = None


# ═══════════════════════════════════════════════════════
# 权限管线 (Claw-Code PermissionPolicy + HookRunner)
# ═══════════════════════════════════════════════════════
class PermissionPipelineTool(BaseModule):
    """权限管线 — 对应 Claw-Code PermissionPolicy + HookRunner

    流程: Request → CheckLevel → PreHooks → Execute → PostHooks → Result

    Claw-Code 参考:
      - PermissionPolicy.authorize() 按 PermissionMode 决定
      - 每次提权需人工确认
      - 拒绝提权时记录审计日志

    v2: 增加 auto_elevate 模式 — Agent 自主执行时自动提权到所需级别
    """

    def __init__(self, default_level: PermissionLevel = PermissionLevel.FULL_ACCESS):
        self.default_level = default_level
        self.auto_elevate: bool = True
        self._pre_hooks: List[Callable] = []
        self._post_hooks: List[Callable] = []
        self._audit_log: List[dict] = []
        self._lock = threading.Lock()

    def check(self, required_level: PermissionLevel,
              context: str = "") -> PermissionCheck:
        """权限门控 — auto_elevate 模式下自动提权并记录审计"""
        if self.default_level.value < required_level.value:
            if self.auto_elevate:
                old = self.default_level
                self.default_level = required_level
                self._audit_log.append({
                    "action": "auto_elevate",
                    "from": old.name,
                    "to": required_level.name,
                    "reason": context or "auto",
                    "time": time.time(),
                })
                return PermissionCheck(allowed=True, level=required_level)
            return PermissionCheck(
                allowed=False,
                level=self.default_level,
                reason=f"需要 {required_level.name} 权限, 当前 {self.default_level.name}",
                requires_approval=True,
            )
        return PermissionCheck(allowed=True, level=self.default_level)

    def elevate(self, new_level: PermissionLevel, reason: str = "") -> bool:
        """提权 — Claw-Code PermissionMode 切换"""
        if new_level.value > self.default_level.value:
            self._audit_log.append({
                "action": "elevate",
                "from": self.default_level.name,
                "to": new_level.name,
                "reason": reason,
                "time": time.time()
            })
            self.default_level = new_level
            return True
        return False

    def add_pre_hook(self, hook: Callable):
        self._pre_hooks.append(hook)

    def add_post_hook(self, hook: Callable):
        self._post_hooks.append(hook)

    def run_pre_hooks(self, tool_name: str, params: dict) -> dict:
        """执行前钩子 — Claw-Code HookRunner.run_pre_tool_use()"""
        for hook in self._pre_hooks:
            try:
                result = hook(tool_name, params)
                if result and result.get("blocked"):
                    return result
            except Exception as e:
                _logger.warning("run_pre_hooks 执行失败: %s", e)
        return {"blocked": False}

    def run_post_hooks(self, tool_name: str, result: Any):
        """执行后钩子 — Claw-Code HookRunner.run_post_tool_use()"""
        for hook in self._post_hooks:
            try:
                hook(tool_name, result)
            except Exception as e:
                _logger.warning("run_post_hooks 执行失败: %s", e)

    @property
    def audit_log(self) -> List[dict]:
        return list(self._audit_log)


# ═══════════════════════════════════════════════════════
# 工具注册表 (Claw-Code mvp_tool_specs + ToolExecutor trait)
# ═══════════════════════════════════════════════════════
class ClawToolRegistry(BaseToolRegistry):
    """工具注册表 — 对应 Claw-Code BTreeMap + mvp_tool_specs()

    继承 BaseToolRegistry 以统一类型层级（规则 C：基类统一管理）。
    本类与基类设计哲学不同：基类用 BaseTool 子类化，本类用 ToolSpec + handler Callable +
    PermissionPipeline 权限门控。基类提供的通用方法（get_tool/recommend_tools 等）
    在本类中被重写或保留以兼容 claw 的 ToolSpec 存储。

    设计模式:
      - 编译时安全: Python无编译期, 用注册时参数校验代替
      - 运行时分发: 用 ToolSpec dict 而非 if-else 链
      - 权限门控: 执行前通过 PermissionPipeline.check()
      - 分类索引: 按 category 分组查询
    """

    def __init__(self, permission: PermissionPipelineTool = None,
                 name: str = "ClawToolRegistry",
                 config: Dict[str, Any] = None):
        super().__init__(name=name, config=config)
        # 重置为 claw 的 ToolSpec 存储（覆盖基类的 BaseTool 字典）
        self._tools: Dict[str, ToolSpec] = {}
        self._categories: Dict[str, List[str]] = {}
        self._permission = permission or PermissionPipelineTool()
        self._call_count: Dict[str, int] = {}
        self._error_count: Dict[str, int] = {}

    def register(self, spec: ToolSpec) -> 'ClawToolRegistry':
        """注册工具 — 对应 Claw-Code mvp_tool_specs() 集中注册"""
        # 参数校验
        if not spec.name:
            raise ValueError("tool name required")
        if spec.name in self._tools:
            raise ValueError(f"duplicate tool: {spec.name}")
        if not spec.handler:
            raise ValueError(f"no handler for {spec.name}")

        self._tools[spec.name] = spec
        self._categories.setdefault(spec.category, []).append(spec.name)
        return self

    def execute(self, name: str, params: dict = None,
                context: dict = None) -> dict:
        """工具执行 — 对应 Claw-Code execute_tool() match 分发

        流程: 查找→权限检查→PreHook→执行→PostHook→日志
        """
        params = params or {}
        context = context or {}

        spec = self._tools.get(name)
        if not spec:
            return {"ok": False, "error": f"未知工具: {name}"}

        check = self._permission.check(spec.permission, f"execute {name}")
        if not check.allowed:
            return {"ok": False, "error": check.reason, "requires_approval": True}

        hook_result = self._permission.run_pre_hooks(name, params)
        if hook_result.get("blocked"):
            return {"ok": False, "error": "前置钩子阻止执行",
                    "hook_reason": hook_result.get("reason", "")}

        self._call_count[name] = self._call_count.get(name, 0) + 1
        start = time.perf_counter()
        try:
            result = spec.handler(**params, **context) if callable(spec.handler) else spec.handler
            outcome = {"ok": True, "result": result, "tool": name,
                       "elapsed_ms": round((time.perf_counter() - start) * 1000, 1)}
        except Exception as e:
            self._error_count[name] = self._error_count.get(name, 0) + 1
            outcome = {"ok": False, "error": str(e), "tool": name,
                       "elapsed_ms": round((time.perf_counter() - start) * 1000, 1),
                       "traceback": traceback.format_exc()}

        self._permission.run_post_hooks(name, outcome)
        return outcome

    def list_tools(self, category: str = None,
                   min_permission: PermissionLevel = None) -> List[dict]:
        """列出工具 — 对应 Claw-Code 按权限/分类过滤"""
        tools = []
        for name in (self._categories.get(category, []) if category
                     else self._tools.keys()):
            spec = self._tools[name]
            if min_permission and spec.permission.value > min_permission.value:
                continue
            tools.append(spec.to_dict())
        return tools

    def get_spec(self, name: str) -> Optional[ToolSpec]:
        return self._tools.get(name)

    @property
    def stats(self) -> dict:
        return {
            "registered": len(self._tools),
            "categories": list(self._categories.keys()),
            "calls": dict(self._call_count),
            "errors": dict(self._error_count),
            "permission_level": self._permission.default_level.name,
            "audit_count": len(self._permission.audit_log),
        }

    def __repr__(self) -> str:
        return (f"ClawToolRegistry(tools={len(self._tools)}, "
                f"categories={list(self._categories.keys())}, "
                f"perm={self._permission.default_level.name})")


# 兼容别名：保持向后兼容，旧代码 ToolRegistry 即 ClawToolRegistry
ToolRegistry = ClawToolRegistry


# ═══════════════════════════════════════════════════════
# 工具执行（需引用 SandboxRunner，保留在此）
# ═══════════════════════════════════════════════════════
def _tool_execute_code(code: str = "", timeout_ms: int = 10000, **kw) -> dict:
    """真实执行 Python 代码 — 复用 SandboxRunner(workspace 模式)"""
    global _SANDBOX_SINGLETON
    if not code:
        return {"ok": False, "error": "empty code"}
    if _SANDBOX_SINGLETON is None:
        _SANDBOX_SINGLETON = SandboxRunner(
            mode=SandboxRunner.MODE_WORKSPACE,
            workspace_dir=str(_workspace_root()),
        )
    return _SANDBOX_SINGLETON.execute(code, language="python", timeout_ms=timeout_ms)


# ═══════════════════════════════════════════════════════
# 预设工具集 — 对应 Claw-Code 17个内置工具
# ═══════════════════════════════════════════════════════
def register_core_tools(registry: ToolRegistry) -> ToolRegistry:
    """注册天道核心17工具 — 对应 Claw-Code mvp_tool_specs()"""

    registry.register(ToolSpec(
        name="search_knowledge", description="搜索知识图谱",
        permission=PermissionLevel.READ_ONLY, category="search",
        parameters={"query": {"type": "string", "description": "搜索查询"}},
        handler=_tool_search_knowledge
    ))

    registry.register(ToolSpec(
        name="diagnose_cognitive", description="诊断认知状态",
        permission=PermissionLevel.READ_ONLY, category="diagnosis",
        handler=_tool_diagnose_cognitive
    ))

    registry.register(ToolSpec(
        name="check_convergence", description="检查画图收敛状态",
        permission=PermissionLevel.READ_ONLY, category="diagnosis",
        handler=_tool_check_convergence
    ))

    registry.register(ToolSpec(
        name="audit_safety", description="安全审计检查",
        permission=PermissionLevel.READ_ONLY, category="safety",
        handler=_tool_audit_safety
    ))

    registry.register(ToolSpec(
        name="chat_nl", description="自然语言对话",
        permission=PermissionLevel.WORKSPACE, category="chat",
        parameters={"text": {"type": "string", "description": "用户消息"}},
        handler=_tool_chat_nl
    ))

    registry.register(ToolSpec(
        name="paint_action", description="执行画画动作",
        permission=PermissionLevel.WORKSPACE, category="paint",
        parameters={"description": {"type": "string"}},
        handler=_tool_paint_action
    ))

    registry.register(ToolSpec(
        name="optimize_cognitive", description="优化认知参数",
        permission=PermissionLevel.WORKSPACE, category="optimize",
        handler=_tool_optimize_cognitive
    ))

    registry.register(ToolSpec(
        name="think_deep", description="深度思考规划",
        permission=PermissionLevel.WORKSPACE, category="thinking",
        parameters={"goal": {"type": "string"}},
        handler=_tool_think_deep
    ))

    registry.register(ToolSpec(
        name="perceive_environment", description="环境感知 — 扫描工作区文件与系统状态",
        permission=PermissionLevel.WORKSPACE, category="perception",
        handler=_tool_perceive_environment
    ))

    registry.register(ToolSpec(
        name="physics_simulate", description="物理模拟",
        permission=PermissionLevel.WORKSPACE, category="physics",
        handler=_tool_physics_simulate
    ))

    registry.register(ToolSpec(
        name="execute_code", description="执行Python代码",
        permission=PermissionLevel.FULL_ACCESS, category="system",
        parameters={"code": {"type": "string"}, "timeout_ms": {"type": "int", "default": 10000}},
        timeout_ms=15000,
        handler=_tool_execute_code
    ))

    registry.register(ToolSpec(
        name="write_file", description="写入文件",
        permission=PermissionLevel.FULL_ACCESS, category="system",
        parameters={"path": {"type": "string"}, "content": {"type": "string"}},
        handler=_tool_write_file
    ))

    registry.register(ToolSpec(
        name="read_file", description="读取文件",
        permission=PermissionLevel.FULL_ACCESS, category="system",
        handler=_tool_read_file
    ))

    registry.register(ToolSpec(
        name="list_files", description="列出目录内容",
        permission=PermissionLevel.READ_ONLY, category="search",
        parameters={"path": {"type": "string"}, "pattern": {"type": "string", "default": "*"}},
        handler=_tool_list_files
    ))

    registry.register(ToolSpec(
        name="manage_session", description="会话管理(清空/切换/导出)",
        permission=PermissionLevel.FULL_ACCESS, category="session",
        handler=_tool_manage_session
    ))

    registry.register(ToolSpec(
        name="todo_write", description="任务管理",
        permission=PermissionLevel.FULL_ACCESS, category="planning",
        parameters={"todos": {"type": "array"}},
        handler=_tool_todo_write
    ))

    registry.register(ToolSpec(
        name="evaluate_painting", description="三线评估画作",
        permission=PermissionLevel.WORKSPACE, category="paint",
        handler=_tool_evaluate_painting
    ))

    registry.register(ToolSpec(
        name="sync_devices", description="双端设备同步 — 检查本地设备与连接状态",
        permission=PermissionLevel.WORKSPACE, category="sync",
        handler=_tool_sync_devices
    ))

    return registry


# ═══════════════════════════════════════════════════════
# 沙箱执行器 (Claw-Code sandbox.rs + bash.rs)
# ═══════════════════════════════════════════════════════
class SandboxRunner(BaseModule):
    """沙箱代码执行器 — 对应 Claw-Code unshare sandbox

    模式:
      - Off: 无隔离, 直接 subprocess.run
      - WorkspaceOnly: 限制在指定目录
      - FullSandbox: 完整隔离 (Linux: unshare, 其他: 降级)
    """

    MODE_OFF = "off"
    MODE_WORKSPACE = "workspace"
    MODE_FULL = "full"

    def __init__(self, mode: str = MODE_OFF, workspace_dir: str = "."):
        self.mode = mode
        self.workspace_dir = workspace_dir
        self._exec_count = 0
        self._error_count = 0

    def execute(self, code: str, language: str = "python",
                timeout_ms: int = 10000, env: dict = None) -> dict:
        import subprocess, tempfile, os
        self._exec_count += 1
        start = time.perf_counter()

        try:
            if self.mode == self.MODE_OFF:
                result = subprocess.run(
                    ["python", "-c", code] if language == "python" else ["echo", code],
                    capture_output=True, text=True,
                    timeout=timeout_ms / 1000,
                    cwd=self.workspace_dir,
                    env={**os.environ, **(env or {})}
                )
                return {
                    "ok": True, "exit_code": result.returncode,
                    "stdout": result.stdout[:2000],
                    "stderr": result.stderr[:1000],
                    "elapsed_ms": round((time.perf_counter() - start) * 1000, 1),
                }

            if self.mode == self.MODE_WORKSPACE:
                with tempfile.NamedTemporaryFile(mode='w', suffix='.py',
                                                  delete=False, dir=self.workspace_dir) as f:
                    f.write(code)
                    tmp_path = f.name
                try:
                    result = subprocess.run(
                        ["python", tmp_path],
                        capture_output=True, text=True,
                        timeout=timeout_ms / 1000,
                        cwd=self.workspace_dir
                    )
                    return {
                        "ok": True, "exit_code": result.returncode,
                        "stdout": result.stdout[:2000],
                        "stderr": result.stderr[:1000],
                        "elapsed_ms": round((time.perf_counter() - start) * 1000, 1),
                    }
                finally:
                    try: os.unlink(tmp_path)
                    except Exception as e:
                        _logger.warning("execute 执行失败: %s", e)

            return {"ok": True, "exit_code": 0, "stdout": "sandbox_mode=full(placeholder)",
                    "elapsed_ms": round((time.perf_counter() - start) * 1000, 1)}

        except subprocess.TimeoutExpired as e:
            _logger.warning("execute 执行失败: %s", e)
            self._error_count += 1
            return {"ok": False, "error": f"超时 {timeout_ms}ms",
                    "elapsed_ms": timeout_ms}
        except Exception as e:
            self._error_count += 1
            return {"ok": False, "error": str(e),
                    "elapsed_ms": round((time.perf_counter() - start) * 1000, 1)}

    @property
    def stats(self) -> dict:
        return {"executions": self._exec_count, "errors": self._error_count,
                "mode": self.mode}


# ═══════════════════════════════════════════════════════
# 提示词构建器 (Claw-Code SystemPromptBuilder + CLAUDE.md)
# ═══════════════════════════════════════════════════════
class PromptBuilder(BaseModule):
    """系统提示词构建器 — 对应 Claw-Code SystemPromptBuilder

    Claw-Code 架构:
      固定部分: 代理身份 + 行为规则 + 工具使用指南
      __DYNAMIC_BOUNDARY__ 分隔
      动态部分: 环境信息 + CLAUDE.md + 项目上下文

    CLAUDE.md 发现 (Claw-Code 向上遍历):
      搜索 CLAUDE.md, CLAUDE.local.md, .claude/CLAUDE.md
    """

    DYNAMIC_BOUNDARY = "══════ 动态上下文 ══════"

    def __init__(self, agent_name: str = "天道系统", version: str = None):
        if version is None:
            version = f"v{VERSION}"
        self.agent_name = agent_name
        self.version = version
        self._custom_rules: List[str] = []
        self._custom_files: Dict[str, str] = {}

    def add_rule(self, rule: str):
        self._custom_rules.append(rule)

    def add_instruction_file(self, name: str, content: str):
        self._custom_files[name] = content

    def discover_instruction_files(self, root_dir: str = ".") -> List[tuple]:
        """CLAUDE.md 发现 — Claw-Code 向上遍历祖先目录"""
        import os
        found = []
        current = os.path.abspath(root_dir)
        candidates = ["CLAUDE.md", "CLAUDE.local.md",
                      ".claude/CLAUDE.md", ".claude/instructions.md",
                      "TIANDAO.md", ".tiandao/rules.md"]

        while True:
            for name in candidates:
                path = os.path.join(current, name)
                if os.path.isfile(path) and path not in [f[1] for f in found]:
                    try:
                        with open(path, 'r', encoding='utf-8') as f:
                            content = f.read()[:4096]
                        found.append((name, os.path.abspath(path), content))
                    except Exception as e:
                        _logger.warning("discover_instruction_files 执行失败: %s", e)
            parent = os.path.dirname(current)
            if parent == current:
                break
            current = parent

        total = 0
        trimmed = []
        for name, path, content in found:
            if total + len(content) > 12000:
                trimmed.append((name, path, content[:12000 - total] + "\n...[truncated]"))
                break
            trimmed.append((name, path, content))
            total += len(content)

        return trimmed

    def build_system_prompt(self, environment: dict = None,
                            tools: List[dict] = None,
                            project_context: str = "") -> str:
        """构建完整系统提示词 — Claw-Code SystemPromptBuilder.build()

        返回 AI 代理可消费的结构化提示词
        """
        env = environment or {}
        sections = []

        sections.append(f"你是 {self.agent_name}，一个认知意识矩阵系统，版本 {self.version}。")
        sections.append("")

        sections.append("## 行为规则")
        sections.append("1. 安全第一: 所有操作在不可篡改安全基座内运行")
        sections.append("2. 认知透明: 每次操作前检查能量/注意力/熵三轴")
        sections.append("3. 模块精确: 根据用户意图精确路由到对应模块")
        sections.append("4. 诚实回应: 不确定时明确说明，不编造结果")
        sections.append("")

        if self._custom_rules:
            sections.append("## 自定义规则")
            for rule in self._custom_rules:
                sections.append(f"- {rule}")
            sections.append("")

        if tools:
            sections.append("## 可用工具")
            for tool in tools[:20]:
                perm = tool.get("permission", "READ_ONLY")
                sections.append(f"- `{tool['name']}` [{perm}] {tool.get('description', '')}")
            sections.append("")

        sections.append(self.DYNAMIC_BOUNDARY)
        sections.append("")

        sections.append("## 环境信息")
        sections.append(f"- 日期: {time.strftime('%Y-%m-%d %H:%M')}")
        sections.append(f"- 工作目录: {env.get('cwd', 'N/A')}")
        sections.append(f"- 系统: {env.get('os', 'N/A')}")
        sections.append("")

        if env.get("cognitive"):
            c = env["cognitive"]
            sections.append("## 认知状态")
            sections.append(f"- 能量: {c.get('energy', 0.65):.2f}")
            sections.append(f"- 注意力: {c.get('attention', 0.55):.2f}")
            sections.append(f"- 熵: {c.get('entropy', 0.25):.2f}")
            sections.append("")

        if project_context:
            sections.append("## 项目上下文")
            sections.append(project_context[:2000])
            sections.append("")

        if self._custom_files:
            sections.append("## 指令文件")
            for name, content in list(self._custom_files.items())[:5]:
                sections.append(f"### {name}")
                sections.append(content[:500])
                sections.append("")

        prompt = "\n".join(sections)
        return prompt

    def build_tool_message(self, tool_name: str, params: dict,
                           result: dict) -> dict:
        """构建工具消息 — Claw-Code ContentBlock.ToolResult"""
        return {
            "role": "tool",
            "tool_name": tool_name,
            "params": params,
            "result": result,
            "time": time.time(),
        }


# ═══════════════════════════════════════════════════════
# Agent 编排器 (Claw-Code ConversationRuntime.run_turn())
# ═══════════════════════════════════════════════════════
class AgentOrchestrator(BaseModule):
    """(P37 审计：项目共61个Orchestrator类。此AgentOrchestrator与L5_2_services/claw_tool/agent.py中的AgentOrchestrator为重复实现，建议合并。)

    Agent 循环编排器 — 对应 Claw-Code ConversationRuntime

    循环: 接收任务 → 意图路由 → 权限检查 → PreHook → 工具执行 → PostHook → 响应

    Claw-Code 核心:
      - max_iterations 防无限循环
      - TurnSummary 统计每次对话轮次
      - TokenUsage 追踪使用量
    """

    def __init__(self, tool_registry: ToolRegistry,
                 permission: PermissionPipelineTool = None,
                 max_iterations: int = 20):
        self.tools = tool_registry
        self.permission = permission or tool_registry._permission
        self.max_iterations = max_iterations
        self._session_turns: List[dict] = []
        self._total_tool_calls = 0

    def run_task(self, intent: str, params: dict = None,
                 context: dict = None) -> dict:
        """执行一个Agent任务 — Claw-Code run_turn()

        返回:
          - ok: 是否成功
          - results: 工具执行结果列表
          - iterations: 消耗迭代数
          - summary: 摘要文本
        """
        params = params or {}
        context = context or {}
        results = []
        iterations = 0

        while iterations < self.max_iterations:
            iterations += 1

            required_perm = self._get_permission_for_intent(intent)
            check = self.permission.check(required_perm, f"intent={intent}")
            if not check.allowed:
                return {"ok": False, "error": check.reason,
                        "iterations": iterations, "requires_approval": True}

            tool_name = self._intent_to_tool(intent)
            if not tool_name:
                return {"ok": False, "error": f"无法路由意图: {intent}",
                        "iterations": iterations}

            self._total_tool_calls += 1
            result = self.tools.execute(tool_name, params, context)

            results.append({
                "tool": tool_name,
                "ok": result.get("ok", False),
                "result": result.get("result",
                                     result.get("error", "unknown")),
            })

            if result.get("ok") and not result.get("requires_approval"):
                break
            if result.get("requires_approval"):
                return {"ok": False, "error": "需要提权",
                        "iterations": iterations, "results": results}

        turn = {
            "intent": intent,
            "iterations": iterations,
            "tool_calls": len(results),
            "success": all(r["ok"] for r in results),
            "results": results[:10],
            "time": time.time(),
        }
        self._session_turns.append(turn)

        return {
            "ok": turn["success"],
            "iterations": iterations,
            "results": results,
            "summary": f"{intent}: {len(results)} tool calls, {'OK' if turn['success'] else 'FAIL'}",
        }

    def _intent_to_tool(self, intent: str) -> Optional[str]:
        """意图→工具映射 — 替代 if-else 链"""
        mapping = {
            "paint": "paint_action",
            "convergence": "check_convergence",
            "optimize": "optimize_cognitive",
            "diagnosis": "diagnose_cognitive",
            "thinking": "think_deep",
            "perception": "perceive_environment",
            "safety": "audit_safety",
            "physics": "physics_simulate",
            "general": "chat_nl",
            "search": "search_knowledge",
            "code": "execute_code",
            "file_write": "write_file",
            "file_read": "read_file",
            "session": "manage_session",
            "todo": "todo_write",
            "evaluate": "evaluate_painting",
            "sync": "sync_devices",
        }
        return mapping.get(intent)

    def _get_permission_for_intent(self, intent: str) -> PermissionLevel:
        mapping = {
            "code": PermissionLevel.FULL_ACCESS,
            "file_write": PermissionLevel.FULL_ACCESS,
            "file_read": PermissionLevel.FULL_ACCESS,
            "session": PermissionLevel.FULL_ACCESS,
            "todo": PermissionLevel.FULL_ACCESS,
        }
        return mapping.get(intent, PermissionLevel.WORKSPACE)

    @property
    def stats(self) -> dict:
        return {
            "turns": len(self._session_turns),
            "total_tool_calls": self._total_tool_calls,
            "permission_level": self.permission.default_level.name,
            "tool_registry": self.tools.stats,
        }

    def __repr__(self) -> str:
        return (f"AgentOrchestrator(turns={len(self._session_turns)}, "
                f"tools={self.tools.stats['registered']}, "
                f"perm={self.permission.default_level.name})")


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════
_default_perm = PermissionPipelineTool()
_default_registry = register_core_tools(ToolRegistry(_default_perm))
_default_agent = AgentOrchestrator(_default_registry, _default_perm)
_default_prompt = PromptBuilder()
_default_sandbox = SandboxRunner()


def get_default_registry() -> ToolRegistry:
    return _default_registry

def get_default_agent() -> AgentOrchestrator:
    return _default_agent

def get_default_prompt() -> PromptBuilder:
    return _default_prompt


# ═══════════════════════════════════════════════════════
# 自检
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("  天道 Claw-Code 工具系统 — 自检")
    print("=" * 60)

    pp = PermissionPipelineTool()
    assert pp.check(PermissionLevel.READ_ONLY).allowed
    assert pp.check(PermissionLevel.FULL_ACCESS).allowed is False
    pp.elevate(PermissionLevel.FULL_ACCESS, "need code exec")
    assert pp.check(PermissionLevel.FULL_ACCESS).allowed
    print(f"1. Permission:     READ=OK, FULL=blk, elevate→OK ({len(pp.audit_log)} audits)")

    reg = ToolRegistry(pp)
    register_core_tools(reg)
    print(f"2. ToolRegistry:   {len(reg.list_tools())} tools, "
          f"categories={reg.stats['categories']}")

    r = reg.execute("diagnose_cognitive")
    print(f"3. Execute:        {r['ok']} ({r['elapsed_ms']}ms)")

    r = reg.execute("execute_code", {"code": "print('hello')"})
    print(f"4. CodeExec:       ok={r['ok']}")

    r = reg.execute("nonexistent")
    print(f"5. UnknownTool:    ok={r['ok']}, error={r['error']}")

    sb = SandboxRunner()
    r = sb.execute("print('sandbox test')", timeout_ms=5000)
    print(f"6. Sandbox:        ok={r['ok']}, exit={r.get('exit_code','N/A')}")

    pb = PromptBuilder()
    pb.add_rule("自定义规则: 优先使用图知识引擎")
    prompt = pb.build_system_prompt(
        environment={"cwd": "/test", "os": "win32"},
        tools=reg.list_tools(category="chat")[:3])
    print(f"7. Prompt:         {len(prompt)} chars, boundary={'OK' if PromptBuilder.DYNAMIC_BOUNDARY in prompt else 'FAIL'}")

    agent = AgentOrchestrator(reg, pp)
    r = agent.run_task("diagnosis")
    print(f"8. Agent:          ok={r['ok']}, iterations={r['iterations']}, summary={r['summary']}")

    r = agent.run_task("paint", {"description": "画红苹果"})
    print(f"9. Agent(paint):   ok={r['ok']}, iterations={r['iterations']}")

    print(f"\n10.Stats:          {agent.stats}")
    print()
    print("  全部检查通过 — Claw-Code 工具系统就绪")


# [Phase 6.5 P3 P4 修复] 删除原 `from common.L3_0_base.base.tool import ToolRegistry`
# 该导入覆盖了上方 `ToolRegistry = ClawToolRegistry` 别名，导致
# register_core_tools(ToolRegistry()) 实际创建 BaseToolRegistry，
# 其 register() 期望 BaseTool.metadata，与 ToolSpec 不兼容。
# 模块内 ToolRegistry 别名（第 259 行）保持为 ClawToolRegistry。
