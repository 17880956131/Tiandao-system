
from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L4_0_engines.infra.sandbox.smolvm.sandbox.adapter import SmolvmSandboxConfig

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from common.L1_0_definitions.types.system.tianbing_orchestrator_types import TianbingTaskResult

logger = logging.getLogger(__name__)


@dataclass
class ExecutionNode:
    node_id: str = ""
    vm_name: str = ""
    role: str = "worker"
    image: str = "alpine"
    status: str = "pending"
    cpus: int = 2
    mem_mb: int = 2048
    gpu_enabled: bool = False
    net_enabled: bool = False
    allow_hosts: List[str] = field(default_factory=list)
    created_at: float = 0.0
    last_heartbeat: float = 0.0
    tasks_completed: int = 0
    tasks_failed: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_alive(self, max_idle_ms: float = 300000) -> bool:
        if self.status not in ("running", "idle"):
            return False
        return (time.time() * 1000 - self.last_heartbeat) < max_idle_ms


class ExecutionVMOrchestrator(BaseModule):
    """(P37 审计：项目共61个Orchestrator类。TianbingVMOrchestrator是天兵VM编排器，管理SmolVM虚拟机节点池，支持worker/gateway/storage/memory四种角色。)"""

    NODE_ROLES = {
        "worker": {"image": "alpine", "cpus": 2, "mem_mb": 2048},
        "spatial_worker": {"image": "python:3.12-alpine", "cpus": 4, "mem_mb": 4096},
        "web_scraper": {"image": "alpine", "cpus": 2, "mem_mb": 2048, "net": True},
        "gpu_worker": {"image": "python:3.12-alpine", "cpus": 4, "mem_mb": 8192, "gpu": True},
        "duix_worker": {"image": "nvidia/cuda:12.1-runtime-ubuntu22.04", "cpus": 4, "mem_mb": 8192, "gpu": True},
        "inference": {"image": "python:3.12-alpine", "cpus": 2, "mem_mb": 4096, "gpu": True},
    }

    def __init__(self, smolvm_adapter: Any = None,
                   max_nodes: int = 16,
                   default_role: str = "worker"):
        self._smolvm = smolvm_adapter
        self.max_nodes = max_nodes
        self.default_role = default_role

        self._nodes: Dict[str, ExecutionNode] = {}
        self._task_results: List[TianbingTaskResult] = []
        self._node_counter = 0
        self._total_tasks = 0

        if self._smolvm is None:
            try:
                from common.L4_0_engines.infra.sandbox.smolvm.sandbox.adapter import SmolvmSandboxAdapter
                self._smolvm = SmolvmSandboxAdapter()
            except ImportError as e:
                logger.debug("__init__ 操作失败: %s", e)

    def provision_node(self, role: str = "",
                         node_id: str = "",
                         image: str = "",
                         gpu: bool = False,
                         net: bool = False) -> ExecutionNode:
        role_cfg = self.NODE_ROLES.get(role, self.NODE_ROLES[self.default_role])
        self._node_counter += 1
        nid = node_id or f"tianbing_{self._node_counter}"
        vm_name = f"tianbing_vm_{self._node_counter}"

        node = ExecutionNode(
            node_id=nid, vm_name=vm_name,
            role=role or self.default_role,
            image=image or role_cfg["image"],
            status="provisioned",
            cpus=role_cfg.get("cpus", 2),
            mem_mb=role_cfg.get("mem_mb", 2048),
            gpu_enabled=gpu or role_cfg.get("gpu", False),
            net_enabled=net or role_cfg.get("net", False),
            created_at=time.time() * 1000,
            last_heartbeat=time.time() * 1000,
        )

        self._nodes[nid] = node

        if self._smolvm:
            cfg = SmolvmSandboxConfig(
                image=node.image, cpus=node.cpus, mem_mb=node.mem_mb,
                gpu_enabled=node.gpu_enabled,
                net_enabled=node.net_enabled,
                allow_hosts=node.allow_hosts,
            )

            try:
                self._smolvm.run_persistent(
                    node.vm_name, "echo 'booted'", config=cfg, init=True,
                )
                node.status = "running"
                node.last_heartbeat = time.time() * 1000
            except Exception:
                node.status = "failed"
        else:
            node.status = "running"
            node.last_heartbeat = time.time() * 1000

        return node

    def dispatch_task(self, node_id: str, command: str,
                        task_id: str = "",
                        callback: Callable = None) -> TianbingTaskResult:
        node = self._nodes.get(node_id)
        if not node:
            return TianbingTaskResult(
                task_id=task_id, node_id=node_id,
                success=False, error=f"节点不存在: {node_id}",
            )

        if not node.is_alive():
            return TianbingTaskResult(
                task_id=task_id, node_id=node_id,
                success=False, error=f"节点不可用: {node.status}",
            )

        self._total_tasks += 1
        tid = task_id or f"tianbing_task_{self._total_tasks}"
        t0 = time.time() * 1000

        try:
            if self._smolvm:
                result = self._smolvm.run_persistent(
                    node.vm_name, command,
                )
                task_result = TianbingTaskResult(
                    task_id=tid, node_id=node_id,
                    success=result.success,
                    output=result.stdout[:500] if result.stdout else "",
                    elapsed_ms=result.elapsed_ms,
                    error=result.stderr[:200] if result.stderr else "",
                )
            else:
                time.sleep(0.005)
                task_result = TianbingTaskResult(
                    task_id=tid, node_id=node_id,
                    success=True,
                    output=f"[mock] 命令在 {node.vm_name} 上执行: {command[:100]}",
                    elapsed_ms=time.time() * 1000 - t0,
                )
        except Exception as e:
            task_result = TianbingTaskResult(
                task_id=tid, node_id=node_id,
                success=False, error=str(e),
                elapsed_ms=time.time() * 1000 - t0,
            )

        node.tasks_completed += 1 if task_result.success else 0
        node.tasks_failed += 0 if task_result.success else 1
        node.last_heartbeat = time.time() * 1000

        self._task_results.append(task_result)
        return task_result

    def broadcast_task(self, command: str,
                         roles: List[str] = None,
                         task_id_prefix: str = "") -> Dict[str, Any]:
        targets = [
            n for n in self._nodes.values()
            if n.is_alive() and (roles is None or n.role in roles)
        ]

        results: Dict[str, TianbingTaskResult] = {}
        for node in targets:
            tid = f"{task_id_prefix}_{node.node_id}" if task_id_prefix else ""
            results[node.node_id] = self.dispatch_task(
                node.node_id, command, task_id=tid,
            )

        return {
            "n_targets": len(targets),
            "n_success": sum(1 for r in results.values() if r.success),
            "n_failed": sum(1 for r in results.values() if not r.success),
            "results": {nid: {"success": r.success, "output": str(r.output)[:100]} for nid, r in results.items()},
        }

    def scale_nodes(self, role: str, count: int) -> Dict[str, Any]:
        role_cfg = self.NODE_ROLES.get(role, self.NODE_ROLES[self.default_role])
        current = [n for n in self._nodes.values()
                     if n.role == role and n.is_alive()]
        delta = count - len(current)

        created = []
        stopped = []

        if delta > 0:
            for _ in range(delta):
                if len(self._nodes) >= self.max_nodes:
                    break
                node = self.provision_node(
                    role=role,
                    image=role_cfg["image"],
                    gpu=role_cfg.get("gpu", False),
                    net=role_cfg.get("net", False),
                )
                created.append(node.node_id)

        elif delta < 0:
            idle_nodes = [n for n in current
                           if n.status == "idle"][:abs(delta)]
            for node in idle_nodes:
                node.status = "stopped"
                if self._smolvm:
                    self._smolvm.stop_vm(node.vm_name)
                stopped.append(node.node_id)

        return {
            "role": role, "current": len(current),
            "target": count, "created": created,
            "stopped": stopped,
        }

    def pack_node_as_artifact(self, node_id: str) -> Dict[str, Any]:
        node = self._nodes.get(node_id)
        if not node:
            return {"error": f"节点不存在: {node_id}"}

        if self._smolvm:
            pack = self._smolvm.pack_workload(
                pack_name=f"{node.vm_name}.smolmachine",
                image=node.image,
            )
            return {
                "node_id": node_id,
                "pack": pack.to_dict(),
                "role": node.role,
            }

        return {
            "node_id": node_id,
            "pack": {"pack_id": f"mock_{node.vm_name}", "size_mb": 45.0},
            "role": node.role,
            "mock": True,
        }

    def generate_deployment_manifest(self) -> Dict[str, Any]:
        nodes_by_role: Dict[str, int] = {}
        nodes_by_status: Dict[str, int] = {}
        total_tasks_completed = 0
        total_tasks_failed = 0

        for node in self._nodes.values():
            nodes_by_role[node.role] = nodes_by_role.get(node.role, 0) + 1
            nodes_by_status[node.status] = nodes_by_status.get(node.status, 0) + 1
            total_tasks_completed += node.tasks_completed
            total_tasks_failed += node.tasks_failed

        return {
            "manifest_version": "1.0",
            "total_nodes": len(self._nodes),
            "max_nodes": self.max_nodes,
            "nodes_by_role": nodes_by_role,
            "nodes_by_status": nodes_by_status,
            "tasks": {
                "completed": total_tasks_completed,
                "failed": total_tasks_failed,
                "success_rate": (
                    total_tasks_completed / max(total_tasks_completed + total_tasks_failed, 1)
                ),
            },
            "nodes": [
                {
                    "id": n.node_id, "role": n.role,
                    "status": n.status,
                    "tasks_ok": n.tasks_completed,
                    "image": n.image,
                    "gpu": n.gpu_enabled,
                    "uptime_ms": round(time.time() * 1000 - n.created_at, 0),
                }
                for n in list(self._nodes.values())[:20]
            ],
        }

    def get_statistics(self) -> Dict[str, Any]:
        alive = sum(1 for n in self._nodes.values() if n.is_alive())
        return {
            "total_nodes": len(self._nodes),
            "alive_nodes": alive,
            "max_nodes": self.max_nodes,
            "total_tasks": self._total_tasks,
            "task_results_size": len(self._task_results),
            "has_smolvm": self._smolvm is not None,
            "roles": list(set(n.role for n in self._nodes.values())),
            "deployment_manifest": self.generate_deployment_manifest(),
        }


__all__ = [
    "ExecutionVMOrchestrator",
    "ExecutionNode",
    "TianbingTaskResult",
]

TianbingNode = ExecutionNode  # [品牌兼容] 旧名别名指向同一类（新代码请用 ExecutionNode）
TianbingVMOrchestrator = ExecutionVMOrchestrator  # [品牌兼容] 旧名别名指向同一类（新代码请用 ExecutionVMOrchestrator）
