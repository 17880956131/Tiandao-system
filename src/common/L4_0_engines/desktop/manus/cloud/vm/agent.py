
from __future__ import annotations

from common.L3_0_base import BaseModule

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L1_0_definitions.types.desktop.vm_agent_types import (
    VMToolType,
    VMState,
)

logger = logging.getLogger(__name__)


@dataclass
class VMResourceQuota:
    cpu_cores: int = 4
    memory_mb: int = 8192
    disk_mb: int = 20480
    network_mbps: int = 100
    timeout_minutes: int = 30
    max_processes: int = 50

    def to_dict(self) -> Dict:
        return {
            "cpu": self.cpu_cores, "mem_mb": self.memory_mb,
            "disk_mb": self.disk_mb, "net_mbps": self.network_mbps,
            "timeout_m": self.timeout_minutes, "max_procs": self.max_processes,
        }


@dataclass
class VMFileSystem:
    home_dir: str = "/home/manus"
    workspace_dir: str = "/home/manus/workspace"
    files: Dict[str, str] = field(default_factory=dict)
    size_bytes: int = 0

    def write_file(self, path: str, content: str) -> bool:
        self.files[path] = content
        self.size_bytes += len(content.encode("utf-8"))
        return True

    def read_file(self, path: str) -> Optional[str]:
        return self.files.get(path)

    def list_dir(self, path: str = "/") -> List[str]:
        return [k for k in self.files if k.startswith(path)]

    def delete_file(self, path: str) -> bool:
        if path in self.files:
            del self.files[path]
            return True
        return False

    def to_dict(self) -> Dict:
        return {"files_count": len(self.files), "size_bytes": self.size_bytes}


@dataclass
class VMTerminal:
    working_dir: str = "/home/manus"
    command_history: List[Dict[str, Any]] = field(default_factory=list)
    env_vars: Dict[str, str] = field(default_factory=dict)

    def execute(self, command: str) -> Dict[str, Any]:
        entry = {
            "command": command[:200],
            "exit_code": 0,
            "stdout": f"[manus@vm ~]$ {command}\nCommand executed successfully.",
            "stderr": "",
            "ms": np.random.uniform(50, 500),
            "timestamp": time.time(),
        }
        self.command_history.append(entry)
        return entry

    def to_dict(self) -> Dict:
        return {"history": len(self.command_history), "cwd": self.working_dir}


@dataclass
class VMBrowser:
    url: str = "about:blank"
    pages: List[Dict[str, Any]] = field(default_factory=list)
    cookies: Dict[str, str] = field(default_factory=dict)
    user_agent: str = "ManusAgent/1.0"

    def navigate(self, url: str) -> Dict[str, Any]:
        self.url = url
        page = {
            "url": url[:200],
            "title": f"Page at {url[:40]}",
            "status": 200,
            "content_snippet": f"<html><body><p>Content from {url[:30]}...",
            "timestamp": time.time(),
            "authenticated": "login" not in url.lower(),
        }
        self.pages.append(page)
        return page

    def extract_text(self) -> str:
        return f"Extracted text from {self.url[:80]}"

    def screenshot(self) -> str:
        return f"[screenshot:{self.url[:30]}:{int(time.time())}]"

    def to_dict(self) -> Dict:
        return {"url": self.url[:60], "pages_visited": len(self.pages)}


@dataclass
class VMCodeEditor:
    open_files: Dict[str, str] = field(default_factory=dict)
    current_file: str = ""

    def open(self, path: str, content: str = ""):
        self.open_files[path] = content
        self.current_file = path

    def edit(self, path: str, content: str):
        self.open_files[path] = content

    def get_content(self, path: str) -> str:
        return self.open_files.get(path, "")

    def to_dict(self) -> Dict:
        return {"open_files": len(self.open_files), "current": self.current_file[:40]}


@dataclass
class VMSnapshot:
    snapshot_id: str = ""
    vm_id: str = ""
    timestamp: float = 0.0
    filesystem_snapshot: Dict[str, str] = field(default_factory=dict)
    state: VMState = VMState.IDLE

    def to_dict(self) -> Dict:
        return {
            "id": self.snapshot_id[:12],
            "vm": self.vm_id[:12],
            "files_count": len(self.filesystem_snapshot),
        }


@dataclass
class VMToolCall:
    call_id: str = ""
    tool_type: VMToolType = VMToolType.TERMINAL
    action: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    result: Any = None
    error: str = ""
    started_at: float = 0.0
    finished_at: float = 0.0
    success: bool = False

    def elapsed_ms(self) -> float:
        return self.finished_at - self.started_at if self.finished_at > 0 else 0

    def to_dict(self) -> Dict:
        return {
            "id": self.call_id[:12],
            "tool": self.tool_type.value,
            "action": self.action[:60],
            "success": self.success,
            "ms": round(self.elapsed_ms(), 1),
        }


class ManusCloudVMAgent(BaseModule):
    """对标 Manus 架构: cloud VM with FS + terminal + editor + browser"""

    def __init__(self, vm_id: str = "",
                   quota: VMResourceQuota = None,
                   sandbox_enabled: bool = True,
                   rollback_enabled: bool = True,
                   max_snapshots: int = 10,
                   audit_log_dir: str = "data/manus_audit"):
        self.vm_id = vm_id or hashlib.md5(
            f"manus_vm_{time.time_ns()}".encode(),
        ).hexdigest()[:12]
        self.quota = quota or VMResourceQuota()
        self.sandbox_enabled = sandbox_enabled
        self.rollback_enabled = rollback_enabled
        self.max_snapshots = max_snapshots
        self.audit_log_dir = audit_log_dir
        os.makedirs(audit_log_dir, exist_ok=True)

        self._fs = VMFileSystem()
        self._terminal = VMTerminal()
        self._editor = VMCodeEditor()
        self._browser = VMBrowser()
        # [P76] 真实手脚：配置驱动替换仿真后端为真实沙箱（L8 失败回退仿真，零回归）
        try:
            from common.L4_0_engines.desktop.manus.cloud.vm.real_backend import build_real_backend as _brb
            _rb = _brb(self.vm_id)
            if _rb:
                self._fs, self._terminal = _rb["fs"], _rb["terminal"]
                self._editor, self._browser = _rb["editor"], _rb["browser"]
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("__init__ 执行失败: %s", e)
        self._state = VMState.IDLE
        self._snapshots: Dict[str, VMSnapshot] = {}
        self._tool_calls: List[VMToolCall] = []
        self._total_tasks = 0
        self._total_calls = 0
        self._boot_ms = 0.0

    def boot(self, image: str = "manus-ubuntu-22.04") -> Dict[str, Any]:
        self._state = VMState.BOOTING
        t0 = time.time() * 1000

        self._fs.write_file("/etc/hostname", "manus-vm")
        self._fs.write_file("/home/manus/.manusrc", "export EDITOR=code")
        self._terminal.env_vars["HOME"] = "/home/manus"
        self._terminal.env_vars["PATH"] = "/usr/local/bin:/usr/bin:/bin"
        self._state = VMState.RUNNING

        self._boot_ms = time.time() * 1000 - t0
        logger.info("Manus VM %s 启动: %.0fms", self.vm_id[:8], self._boot_ms)
        return {"vm_id": self.vm_id, "state": self._state.value, "boot_ms": self._boot_ms}

    def execute_task(self, task: str,
                       plan_steps: List[Dict] = None) -> Dict[str, Any]:
        self._total_tasks += 1
        self._state = VMState.EXECUTING
        tid = hashlib.md5(
            f"{self.vm_id}_task_{self._total_tasks}".encode(),
        ).hexdigest()[:12]
        t0 = time.time() * 1000

        if self.rollback_enabled and self._total_tasks % 5 == 0:
            self.create_snapshot()

        steps = plan_steps or self._auto_decompose(task)
        executed_steps: List[Dict] = []

        for step in steps:
            tool_raw = step.get("tool", VMToolType.TERMINAL)
            if isinstance(tool_raw, str):
                tool_map = {
                    "filesystem": VMToolType.FILESYSTEM,
                    "terminal": VMToolType.TERMINAL,
                    "code_editor": VMToolType.CODE_EDITOR,
                    "browser": VMToolType.BROWSER,
                    "jupyter": VMToolType.JUPYTER,
                }
                tool = tool_map.get(tool_raw, VMToolType.TERMINAL)
            else:
                tool = tool_raw
            action = step.get("action", "")
            params = step.get("params", {})

            result = self._execute_tool(tool, action, params)
            executed_steps.append({
                "step_id": hashlib.md5(
                    f"{tid}_{len(executed_steps)}".encode(),
                ).hexdigest()[:8],
                "tool": tool.value, "action": action[:80],
                "success": result.success,
                "output": str(result.result)[:500] if result.result else "",
                "error": result.error[:200],
                "ms": round(result.elapsed_ms(), 1),
            })

        self._state = VMState.RUNNING

        return {
            "task_id": tid,
            "vm_id": self.vm_id,
            "task": task[:200],
            "steps": len(executed_steps),
            "executed": executed_steps,
            "total_ms": round(time.time() * 1000 - t0, 1),
            "success": all(s["success"] for s in executed_steps),
        }

    def _execute_tool(self, tool: VMToolType, action: str,
                        params: Dict[str, Any]) -> VMToolCall:
        self._total_calls += 1
        cid = f"call_{self._total_calls}"
        call = VMToolCall(
            call_id=cid, tool_type=tool, action=action,
            params=params, started_at=time.time() * 1000,
        )

        try:
            if tool == VMToolType.FILESYSTEM:
                call.result = self._exec_filesystem(action, params)
            elif tool == VMToolType.TERMINAL:
                call.result = self._exec_terminal(action, params)
            elif tool == VMToolType.CODE_EDITOR:
                call.result = self._exec_editor(action, params)
            elif tool == VMToolType.BROWSER:
                call.result = self._exec_browser(action, params)
            else:
                call.result = self._exec_terminal(action, params)
            call.success = True
        except Exception as e:
            call.error = str(e)[:200]
            call.success = False

        call.finished_at = time.time() * 1000
        self._tool_calls.append(call)
        return call

    def _exec_filesystem(self, action: str, params: Dict) -> Dict:
        path = params.get("path", params.get("file", "/tmp/default"))
        if "write" in action:
            content = params.get("content", "")
            ok = self._fs.write_file(path, content)
            return {"action": "write", "path": path, "ok": ok, "bytes": len(content)}
        if "read" in action:
            content = self._fs.read_file(path)
            return {"action": "read", "path": path, "content": content}
        if "list" in action or "ls" in action:
            files = self._fs.list_dir(path)
            return {"action": "list", "path": path, "files": files}
        if "delete" in action or "rm" in action:
            ok = self._fs.delete_file(path)
            return {"action": "delete", "path": path, "ok": ok}
        return {"action": action, "path": path, "ok": True}

    def _exec_terminal(self, action: str, params: Dict) -> Dict:
        return self._terminal.execute(action)

    def _exec_editor(self, action: str, params: Dict) -> Dict:
        path = params.get("path", params.get("file", "/tmp/code.py"))
        if "open" in action:
            self._editor.open(path, params.get("content", ""))
        elif "edit" in action or "write" in action:
            self._editor.edit(path, params.get("content", ""))
        content = self._editor.get_content(path)
        return {"action": action, "path": path, "content_preview": content[:200]}

    def _exec_browser(self, action: str, params: Dict) -> Dict:
        if "navigate" in action or "goto" in action:
            return self._browser.navigate(params.get("url", "about:blank"))
        if "extract" in action or "read" in action:
            return {"text": self._browser.extract_text()}
        if "screenshot" in action:
            return {"screenshot": self._browser.screenshot()}
        return {"url": self._browser.url}

    def _auto_decompose(self, task: str) -> List[Dict]:
        steps: List[Dict] = []

        if any(kw in task.lower() for kw in ["browse", "crawl", "scrape", "web"]):
            steps.append({
                "tool": VMToolType.BROWSER, "action": "navigate",
                "params": {"url": "https://example.com"},
            })
            steps.append({
                "tool": VMToolType.BROWSER, "action": "extract",
                "params": {},
            })

        if any(kw in task.lower() for kw in ["code", "script", "program", "compute"]):
            steps.append({
                "tool": VMToolType.CODE_EDITOR, "action": "write",
                "params": {"path": "/home/manus/workspace/script.py", "content": "def main():\n    pass"},
            })
            steps.append({
                "tool": VMToolType.TERMINAL, "action": "python /home/manus/workspace/script.py",
                "params": {},
            })

        if any(kw in task.lower() for kw in ["file", "save", "write", "download"]):
            steps.append({
                "tool": VMToolType.FILESYSTEM, "action": "write",
                "params": {"path": "/home/manus/workspace/output.txt", "content": task},
            })

        if not steps:
            steps.append({
                "tool": VMToolType.TERMINAL, "action": task,
                "params": {},
            })

        return steps

    def create_snapshot(self) -> VMSnapshot:
        sid = hashlib.md5(
            f"snap_{self.vm_id}_{time.time_ns()}".encode(),
        ).hexdigest()[:12]
        snap = VMSnapshot(
            snapshot_id=sid, vm_id=self.vm_id,
            timestamp=time.time(),
            filesystem_snapshot=dict(self._fs.files),
            state=self._state,
        )
        self._snapshots[sid] = snap

        if len(self._snapshots) > self.max_snapshots:
            oldest = min(self._snapshots.keys(),
                           key=lambda k: self._snapshots[k].timestamp)
            del self._snapshots[oldest]

        logger.info("快照 %s 创建: %d 文件", sid[:8], len(snap.filesystem_snapshot))
        return snap

    def rollback_to_snapshot(self, snapshot_id: str) -> bool:
        if snapshot_id not in self._snapshots:
            return False
        snap = self._snapshots[snapshot_id]
        self._fs.files = dict(snap.filesystem_snapshot)
        self._state = snap.state
        logger.info("回滚到快照 %s", snapshot_id[:8])
        return True

    def write_audit_log(self, task_id: str, task_result: Dict):
        path = os.path.join(
            self.audit_log_dir, f"manus_{task_id[:12]}_{int(time.time()) % 100000}.json",
        )
        log = {
            "vm_id": self.vm_id,
            "task_id": task_id,
            "state": self._state.value,
            "result": task_result,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "fs_files": len(self._fs.files),
            "terminals_executed": len(self._terminal.command_history),
            "pages_visited": len(self._browser.pages),
            "total_tool_calls": self._total_calls,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(log, f, ensure_ascii=False, indent=2)

    def health_check(self) -> Dict[str, Any]:
        return {
            "vm_id": self.vm_id, "state": self._state.value,
            "quota": self.quota.to_dict(),
            "filesystem": self._fs.to_dict(),
            "terminal": self._terminal.to_dict(),
            "browser": self._browser.to_dict(),
            "editor": self._editor.to_dict(),
            "snapshots": len(self._snapshots),
            "tool_calls": self._total_calls,
            "sandbox": self.sandbox_enabled,
            "audit_logs": len(os.listdir(self.audit_log_dir)) if os.path.exists(self.audit_log_dir) else 0,
        }

    def shutdown(self):
        self._state = VMState.TERMINATED
        logger.info("Manus VM %s 已关闭", self.vm_id[:8])

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "vm_id": self.vm_id,
            "state": self._state.value,
            "total_tasks": self._total_tasks,
            "total_tool_calls": self._total_calls,
            "snapshots": len(self._snapshots),
            "boot_ms": round(self._boot_ms, 1),
            "tools": {
                "fs_files": len(self._fs.files),
                "terminal_cmds": len(self._terminal.command_history),
                "editor_files": len(self._editor.open_files),
                "browser_pages": len(self._browser.pages),
            },
            "health": self.health_check(),
        }


__all__ = [
    "ManusCloudVMAgent",
    "VMToolType",
    "VMState",
    "VMResourceQuota",
    "VMSnapshot",
    "VMToolCall",
    "VMFileSystem",
    "VMTerminal",
    "VMBrowser",
    "VMCodeEditor",
]
