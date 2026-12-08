from __future__ import annotations
from common.L3_0_base import BaseModule

import hashlib
import logging
import os
import re
import threading
import time
from collections import OrderedDict, defaultdict, deque
from typing import Any, Callable, Dict, List, Optional, Tuple

from ._types import (
    DecisionTrace,
    HookDecision,
    HookMatch,
    HookResult,
    ProjectConstraint,
    RuleFile,
)
from ._utils import (
    DANGEROUS_PATTERNS,
    DEFAULT_RULES_PATH,
    HARNESS_DATA_DIR,
    HOOK_EVENTS,
    OBSERVE_WINDOW,
    SESSION_RULES_PATH,
    USER_RULES_PATH,
    extract_rule_keywords,
    logger,
)


class AgentHooks(BaseModule):
    def __init__(self):
        self._hooks: Dict[str, Dict[str, List[Callable]]] = {
            event: {"matchers": []} for event in HOOK_EVENTS}
        self._hook_list: List[HookMatch] = []
        self._stats: Dict[str, Any] = {f"{e.lower()}_blocked": 0 for e in HOOK_EVENTS}
        self._stats.update({f"{e.lower()}_allowed": 0 for e in HOOK_EVENTS})
        self._stats["total_hooks_fired"] = 0
        self._stats["total_blocked"] = 0
        self._lock = threading.RLock()
        self._install_builtins()

    def _install_builtins(self) -> None:
        for pattern in DANGEROUS_PATTERNS:
            compiled = re.compile(pattern, re.IGNORECASE)
            self.register("PreToolUse", "Bash",
                           lambda args, p=compiled: HookResult(
                               HookDecision.BLOCK,
                               reason=f"危险命令被拦截: 匹配模式 '{p.pattern}'")
                           if self._match_bash_args(args, p) else HookResult(
                               HookDecision.ALLOW))
        self.register("PreToolUse", "Write",
                       lambda args: HookResult(
                           HookDecision.WARN,
                           reason=f"写入操作: {args.get('path', 'unknown')}",
                           metadata={"path": args.get("path", "")}))

    def _match_bash_args(self, args: Optional[Dict], pattern) -> bool:
        if not args:
            return False
        command = args.get("command", args.get("cmd", ""))
        return bool(pattern.search(str(command)))

    def register(self, event: str, tool_matcher: str,
                  callback: Callable[[Optional[Dict[str, Any]]], HookResult]) -> None:
        if event not in HOOK_EVENTS:
            raise ValueError(f"Unknown hook event '{event}'. Must be one of {HOOK_EVENTS}")
        with self._lock:
            match = HookMatch(event=event, tool_name=tool_matcher, hooks=[callback])
            for existing in self._hook_list:
                if existing.event == event and existing.tool_name == tool_matcher:
                    existing.hooks.append(callback)
                    return
            self._hook_list.append(match)

    def fire(self, event: str, tool_name: str,
              tool_args: Optional[Dict[str, Any]] = None) -> List[HookResult]:
        results: List[HookResult] = []
        with self._lock:
            self._stats["total_hooks_fired"] += 1
            for match in self._hook_list:
                if match.event != event:
                    continue
                if match.tool_name != "*" and match.tool_name.lower() != tool_name.lower():
                    continue
                for callback in match.hooks:
                    try:
                        result = callback(tool_args)
                        if isinstance(result, bool):
                            result = HookResult(
                                HookDecision.ALLOW if result else HookDecision.BLOCK)
                        elif isinstance(result, HookResult):
                            pass
                        else:
                            result = HookResult(HookDecision.ALLOW)
                    except Exception as e:
                        result = HookResult(HookDecision.BLOCK,
                                             reason=f"hook error: {e}")
                    results.append(result)
                    if result.decision == HookDecision.BLOCK:
                        self._stats["total_blocked"] += 1
                        self._stats[f"{event.lower()}_blocked"] += 1
                    else:
                        self._stats[f"{event.lower()}_allowed"] += 1
        return results

    def pre_tool_check(self, tool_name: str,
                        tool_args: Optional[Dict[str, Any]] = None) -> HookResult:
        results = self.fire("PreToolUse", tool_name, tool_args)
        for r in results:
            if r.decision == HookDecision.BLOCK:
                return r
        if results:
            for r in results:
                if r.decision == HookDecision.WARN:
                    return r
            for r in results:
                if r.decision == HookDecision.MODIFY:
                    return r
        return HookResult(HookDecision.ALLOW)

    def post_tool_log(self, tool_name: str,
                       tool_args: Optional[Dict[str, Any]] = None,
                       result_summary: str = "") -> List[HookResult]:
        return self.fire("PostToolUse", tool_name, tool_args)

    def on_stop(self) -> List[HookResult]:
        return self.fire("Stop", "*")

    def on_subagent_stop(self, subagent_name: str) -> List[HookResult]:
        return self.fire("SubagentStop", subagent_name)

    def on_user_prompt(self, prompt: str) -> List[HookResult]:
        return self.fire("UserPromptSubmit", "*", {"prompt": prompt})

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            total = max(1, self._stats["total_hooks_fired"])
            return {
                "total_fired": self._stats["total_hooks_fired"],
                "total_blocked": self._stats["total_blocked"],
                "block_rate": round(self._stats["total_blocked"] / total, 3),
                "by_event": {e: self._stats.get(f"{e.lower()}_blocked", 0)
                              for e in HOOK_EVENTS},
            }


class ProjectRules(BaseModule):
    def __init__(self, project_root: Optional[str] = None):
        self.project_root = project_root or os.getcwd()
        self._rules: OrderedDict[str, RuleFile] = OrderedDict()
        self._constraints: List[ProjectConstraint] = []
        self._lock = threading.RLock()
        self.auto_load()

    def auto_load(self) -> int:
        loaded = 0
        search_paths = [
            (os.path.join(self.project_root, ".claude", "CLAUDE.md"), "project"),
            (os.path.join(self.project_root, "CLAUDE.md"), "project"),
            (os.path.join(self.project_root, DEFAULT_RULES_PATH), "project"),
        ]
        if os.path.exists(USER_RULES_PATH):
            search_paths.append((USER_RULES_PATH, "user"))
        if SESSION_RULES_PATH and os.path.exists(SESSION_RULES_PATH):
            search_paths.append((SESSION_RULES_PATH, "session"))
        for path, level in search_paths:
            if os.path.exists(path):
                loaded += self.load_rules(path, level)
        return loaded

    def load_rules(self, path: str, level: str = "project") -> int:
        if not os.path.exists(path):
            return 0
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
        except Exception as e:
            logger.warning("Failed to load rules from %s: %s", path, e)
            return 0
        with self._lock:
            rf = RuleFile(path=path, level=level, content=content)
            constraints = self._parse_constraints(content, level)
            rf.constraints = constraints
            self._rules[path] = rf
            self._constraints.extend(constraints)
        logger.info("Loaded %d rules from %s (level=%s)", len(content.splitlines()), path, level)
        return len(content.splitlines())

    def _parse_constraints(self, content: str, level: str) -> List[ProjectConstraint]:
        constraints: List[ProjectConstraint] = []
        sections = re.split(r"(?:^|\n)###?\s+", content)
        for section in sections:
            if not section.strip():
                continue
            lines = section.strip().split("\n")
            header = lines[0].strip() if lines else ""
            body = "\n".join(lines[1:]).strip() if len(lines) > 1 else ""
            constraints.append(ProjectConstraint(
                constraint_id=hashlib.sha256(
                    f"{header}{level}".encode()).hexdigest()[:12],
                category=header,
                description=body or header,
                severity="error" if "禁止" in header or "不得" in header else "warning",
                level=level,
            ))
        return constraints

    def get_compact_context(self, max_length: int = 2000) -> str:
        parts: List[str] = []
        with self._lock:
            for rf in self._rules.values():
                parts.append(f"# [{rf.level.upper()}] {os.path.basename(rf.path)}\n")
                lines = rf.content.split("\n")
                key_lines = [l for l in lines if l.strip() and not l.strip().startswith("#")]
                if len(key_lines) > 20:
                    parts.append("\n".join(key_lines[:20]))
                    parts.append(f"\n... (+{len(key_lines) - 20} lines)")
                else:
                    parts.append("\n".join(key_lines))
        return "\n".join(parts)[:max_length]

    def check_violation(self, action: str, args: Optional[Dict[str, Any]] = None) -> Tuple[bool, str]:
        with self._lock:
            for c in self._constraints:
                if c.severity != "error":
                    continue
                f"{c.description} {action} {args or ''}".lower()
                if "禁止" in c.description.lower() or "不得" in c.description.lower():
                    for keyword in extract_rule_keywords(c.description):
                        if keyword in str(args or "").lower():
                            return False, f"{c.category}: {c.message or c.description[:80]}"
        return True, "ok"

    def describe_style(self) -> Dict[str, Any]:
        style: Dict[str, Any] = {}
        with self._lock:
            for rf in self._rules.values():
                for c in rf.constraints:
                    if "代码规范" in c.category or "style" in c.category.lower():
                        style[c.category] = c.description[:200]
            for rf in self._rules.values():
                for c in rf.constraints:
                    if "架构" in c.category or "architect" in c.category.lower():
                        style[c.category] = c.description[:200]
        return style

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            total_constraints = len(self._constraints)
            return {
                "rule_files": len(self._rules),
                "total_constraints": total_constraints,
                "categories": sorted(set(c.category for c in self._constraints)),
                "levels": sorted(set(c.level for c in self._constraints)),
            }


class ObservabilityStack(BaseModule):
    def __init__(self):
        self._traces: deque = deque(maxlen=OBSERVE_WINDOW)
        self._call_counts: Dict[str, int] = defaultdict(int)
        self._error_counts: Dict[str, int] = defaultdict(int)
        self._total_cost: int = 0
        self._total_elapsed_ms: float = 0.0
        self._session_start: float = time.time()
        self._lock = threading.RLock()

    def log(self, event: str, tool_name: str,
             tool_args: Optional[Dict[str, Any]] = None,
             decision: HookDecision = HookDecision.ALLOW,
             reason: str = "", result_summary: str = "",
             elapsed_ms: float = 0.0,
             cost_estimate: int = 0,
             sandbox_verdict: str = "") -> DecisionTrace:
        trace = DecisionTrace(
            trace_id=hashlib.sha256(
                f"{event}{tool_name}{time.time()}".encode()).hexdigest()[:16],
            event=event, tool_name=tool_name,
            tool_args=tool_args or {},
            decision=decision, reason=reason,
            result_summary=result_summary,
            elapsed_ms=elapsed_ms,
            cost_estimate=cost_estimate,
            sandbox_verdict=sandbox_verdict,
        )
        with self._lock:
            self._traces.append(trace)
            self._call_counts[tool_name] += 1
            if decision == HookDecision.BLOCK:
                self._error_counts[tool_name] += 1
            self._total_cost += cost_estimate
            self._total_elapsed_ms += elapsed_ms
        return trace

    def recent_traces(self, n: int = 20) -> List[DecisionTrace]:
        with self._lock:
            return list(self._traces)[-n:]

    def tool_usage_report(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            report = {}
            for name, count in self._call_counts.items():
                errors = self._error_counts.get(name, 0)
                report[name] = {
                    "calls": count,
                    "errors": errors,
                    "error_rate": round(errors / max(1, count), 3),
                }
            return report

    def cost_summary(self) -> Dict[str, Any]:
        session_minutes = max(1, (time.time() - self._session_start) / 60)
        with self._lock:
            return {
                "total_cost_est": self._total_cost,
                "total_elapsed_ms": round(self._total_elapsed_ms, 1),
                "session_minutes": round(session_minutes, 1),
                "traces_logged": len(self._traces),
            }

    def decision_chain(self, limit: int = 10) -> str:
        with self._lock:
            recent = list(self._traces)[-limit:]
        steps = []
        for i, t in enumerate(recent):
            icon = "✅" if t.decision == HookDecision.ALLOW else "❌"
            steps.append(f"{icon} {t.event}({t.tool_name}) → {t.decision.value}")
        return " → ".join(steps) if steps else "no decisions"

    def get_stats(self) -> Dict[str, Any]:
        return {
            "traces_logged": len(self._traces),
            "tools_used": len(self._call_counts),
            "total_cost": self._total_cost,
            "error_rate": round(
                sum(self._error_counts.values()) / max(1, sum(self._call_counts.values())), 3),
        }


class HarnessRuntime(BaseModule):
    def __init__(self, project_root: Optional[str] = None,
                 auto_load_rules: bool = True):
        self.hooks = AgentHooks()
        self.rules = ProjectRules(project_root=project_root)
        if auto_load_rules:
            self.rules.auto_load()
        self.observe = ObservabilityStack()
        self._sandbox: Optional[Any] = None
        self._tool_registry: Optional[Any] = None
        self._lock = threading.RLock()
        self._agent_name: str = "unknown"

    def bind_sandbox(self, sandbox: Any) -> None:
        self._sandbox = sandbox

    def bind_tool_registry(self, registry: Any) -> None:
        self._tool_registry = registry

    def set_agent_name(self, name: str) -> None:
        self._agent_name = name

    def execute(self, tool_name: str, tool_args: Optional[Dict[str, Any]] = None,
                 use_sandbox: bool = False) -> Dict[str, Any]:
        args = tool_args or {}

        allow_violation, violation_msg = self.rules.check_violation(tool_name, args)
        if not allow_violation:
            return {"success": False, "error": violation_msg,
                    "blocked_by": "project_rules"}

        pre_check = self.hooks.pre_tool_check(tool_name, args)
        if pre_check.decision == HookDecision.BLOCK:
            self.observe.log("PreToolUse", tool_name, args,
                              decision=HookDecision.BLOCK,
                              reason=pre_check.reason)
            return {"success": False, "error": pre_check.reason,
                     "blocked_by": "pre_tool_hook"}

        start = time.perf_counter()
        sandbox_verdict = ""
        result: Any = None
        try:
            if self._tool_registry and hasattr(self._tool_registry, "invoke"):
                result = self._tool_registry.invoke(tool_name, args)
            elif use_sandbox and self._sandbox:
                exec_result = self._sandbox.execute(tool_name, args)
                result = exec_result
                sandbox_verdict = getattr(exec_result, "verdict", "")
            else:
                result = f"[dry-run] {tool_name}({args})"
        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            self.observe.log("Fail", tool_name, args,
                              decision=HookDecision.BLOCK, reason=str(e),
                              elapsed_ms=elapsed)
            self.hooks.post_tool_log(tool_name, args, f"error: {e}")
            return {"success": False, "error": str(e)}

        elapsed = (time.perf_counter() - start) * 1000
        result_summary = self._summarize(result)
        self.hooks.post_tool_log(tool_name, args, result_summary)
        cost_est = self._estimate_cost(tool_name, args, elapsed)
        self.observe.log("PostToolUse", tool_name, args,
                          decision=HookDecision.ALLOW,
                          result_summary=result_summary,
                          elapsed_ms=elapsed,
                          cost_estimate=cost_est,
                          sandbox_verdict=sandbox_verdict)
        return {
            "success": True,
            "result": result,
            "elapsed_ms": round(elapsed, 2),
            "cost_est": cost_est,
        }

    def _summarize(self, result: Any) -> str:
        if result is None:
            return "null"
        if isinstance(result, (int, float, str, bool)):
            return str(result)[:200]
        if hasattr(result, "output"):
            return str(getattr(result, "output", ""))[:200]
        return str(type(result).__name__)[:200]

    def _estimate_cost(self, tool_name: str, args: Dict[str, Any],
                        elapsed_ms: float) -> int:
        base = 1
        if "bash" in tool_name.lower() or "execute" in tool_name.lower():
            base = 5
        if tool_name.lower() in ("write", "edit", "create"):
            base = 2
        return base + int(elapsed_ms / 100)

    def enter_agent_context(self) -> Dict[str, Any]:
        return {
            "agent": self._agent_name,
            "rules_loaded": len(self.rules._rules),
            "constraints": self.rules.get_stats()["total_constraints"],
            "hooks_active": len(self.hooks._hook_list),
            "traces_this_session": len(self.observe._traces),
        }

    def exit_agent_context(self) -> Dict[str, Any]:
        self.hooks.on_stop()
        self.hooks.fire("Stop", self._agent_name)
        return {"decision_chain": self.observe.decision_chain(),
                 "cost_summary": self.observe.cost_summary()}

    def get_stats(self) -> Dict[str, Any]:
        return {
            "hooks": self.hooks.get_stats(),
            "rules": self.rules.get_stats(),
            "observe": self.observe.get_stats(),
            "agent": self._agent_name,
        }


def demo_harness():
    print("""
╔══════════════════════════════════════════════════════╗
║   🛡️  Harness Runtime Demo                          ║
║                                                      ║
║   ① AgentHooks: PreToolUse安全检查+拦截              ║
║   ② ProjectRules: AGENTS.md 自动加载+规则违禁检测     ║
║   ③ ObservabilityStack: 决策追踪+成本统计            ║
║   ④ HarnessRuntime: 统一执行管线                     ║
╚══════════════════════════════════════════════════════╝
""")

    def section(t):
        return print(f"\n─ {t} ─")

    section("① AgentHooks: 危险命令拦截")

    hooks = AgentHooks()

    result1 = hooks.pre_tool_check("Bash", {"command": "echo hello"})
    print(f"  echo hello  → {result1.decision.value} ({result1.reason})")

    result2 = hooks.pre_tool_check("Bash", {"command": "rm -rf /var/tmp/stuff"})
    print(f"  rm -rf /var  → {result2.decision.value} ({result2.reason})")

    result3 = hooks.pre_tool_check("Bash", {"command": "DROP TABLE users"})
    print(f"  DROP TABLE   → {result3.decision.value} ({result3.reason})")

    result4 = hooks.pre_tool_check("Write", {"path": "/etc/config.yml"})
    print(f"  Write /etc   → {result4.decision.value} ({result4.reason})")

    result5 = hooks.pre_tool_check("Read", {"path": "report.txt"})
    print(f"  Read file    → {result5.decision.value} ({result5.reason})")

    hooks.register("PreToolUse", "Bash",
                    lambda args: HookResult(HookDecision.WARN, reason="自定义Hook: 检查网络操作")
                    if (args or {}).get("command", "").startswith("curl") else HookResult(HookDecision.ALLOW))
    result6 = hooks.pre_tool_check("Bash", {"command": "curl api.example.com"})
    print(f"  curl (自定义) → {result6.decision.value}: {result6.reason}")

    section("② ProjectRules: 自动加载+规则注违禁检测")

    rules = ProjectRules(project_root=HARNESS_DATA_DIR)
    rules_path = os.path.join(HARNESS_DATA_DIR, "AGENTS.md")
    with open(rules_path, "w", encoding="utf-8") as f:
        f.write("""## 代码规范
- 所有函数必须有类型注解
- 测试覆盖率 > 80%

## 禁止行为
- 不得直接修改 production 数据库
- 不得提交包含密钥的代码

## 架构约束
- 数据库操作只能通过 Repository 层
- 禁止在 API 层直接写 SQL """)

    rules.load_rules(rules_path, "project")
    print(f"  加载 {len(rules._rules)} 个规则文件")

    ok1, msg1 = rules.check_violation("Write", {"path": "production.db"})
    print(f"  修改 production.db  → {'✅ 允许' if ok1 else '❌ ' + msg1}")

    ok2, msg2 = rules.check_violation("Edit", {"path": "src/repo.py", "code": "sql = 'SELECT * FROM users'"})
    print(f"  编辑 repo.py        → {'✅ 允许' if ok2 else '❌ ' + msg2}")

    ok3, msg3 = rules.check_violation("Commit", {"files": ["main.py", "secret.key"]})
    print(f"  提交含密钥文件      → {'✅ 允许' if ok3 else '❌ ' + msg3}")

    ctx = rules.get_compact_context(500)
    print(f"\n  紧凑上下文 ({len(ctx)} chars):")
    prefix = ctx[:300].split("\n")[:5]
    for line in prefix:
        print(f"    {line}")

    section("③ ObservabilityStack: 追踪+成本")

    obs = ObservabilityStack()
    for (tool, args, decision, elapsed) in [
            ("Bash", {"cmd": "echo ok"}, HookDecision.ALLOW, 5.0),
            ("Bash", {"cmd": "rm -rf /"}, HookDecision.BLOCK, 1.0),
            ("Write", {"path": "out.txt"}, HookDecision.ALLOW, 12.0),
            ("Read", {"path": "docs.md"}, HookDecision.ALLOW, 3.0),
            ("Bash", {"cmd": "python test.py"}, HookDecision.ALLOW, 45.0),
    ]:
        obs.log("PreToolUse", tool, args, decision=decision, elapsed_ms=elapsed)

    print(f"  工具使用: {obs.tool_usage_report()}")
    print(f"  决策链: {obs.decision_chain()}")
    print(f"  成本: {obs.cost_summary()}")

    section("④ HarnessRuntime: 统一执行管线")

    harness = HarnessRuntime(project_root=HARNESS_DATA_DIR)
    harness.set_agent_name("DemoAgent")

    ctx = harness.enter_agent_context()
    print(f"  进入上下文: {ctx}")

    tests = [
        ("Bash", {"command": "echo 'hello world'"}, "dry"),
        ("Bash", {"command": "rm -rf /etc"}, "blocked"),
        ("Write", {"path": "output.txt", "content": "data"}, "dry"),
    ]
    for name, args, desc in tests:
        result = harness.execute(name, args)
        status = "✅" if result["success"] else "❌ 被封堵"
        print(f"  {desc:10s} {name}({str(args)[:30]}) → {status} {result.get('error', '')}")

    exit_ctx = harness.exit_agent_context()
    print("\n  退出上下文:")
    print(f"    决策链: {exit_ctx['decision_chain'][:200]}")
    print(f"    成本:   {exit_ctx['cost_summary']}")

    stats = harness.get_stats()
    print(f"\n  Harness 状态: hooks={stats['hooks']}")

    print("\n✅ Harness Runtime Demo 完成")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    demo_harness()
