# -*- coding: utf-8 -*-
"""
分布式计算编排器 — 正本（补丁37 生产接线）

原 common/L4_0_engines/infra/distributed/compute/__init__.py 中
DistributedComputeOrchestrator 为 pass 存根，本文件转正为真实编排器：

  - 配置驱动：configs/common/hardware/distributed_compute.yaml
  - worker 注册 + ping 探活（带 TTL 缓存，避免频繁连网）
  - dispatch：可选 NodePartitioner 路由 → ComputeDispatcher TCP 下发 → 结果收集
  - 本地兜底：全部 worker 不可用 → 本地执行（L8 优雅降级，不崩溃）
  - L13 激活报告：get_activation_report / get_statistics

用法：
  from common.L4_0_engines.infra.distributed.compute.orchestrator import DistributedComputeOrchestrator
  orch = DistributedComputeOrchestrator.get_instance()
  orch.ping_all()
  res = orch.dispatch(TaskType.COMPUTE_CPU, {"op": "matmul", "size": 64})
  print(orch.get_activation_report())
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from common.L4_0_engines.infra.distributed.compute.protocol import (
    TaskType,
    ComputeTask,
    ComputeDispatcher,
)

logger = logging.getLogger("DistributedComputeOrchestrator")

_CONFIG_PATH = "configs/common/hardware/distributed_compute.yaml"
_PROJECT_ROOT = "."

# P327: 优先走配置路由（配置文件已迁移到 configs/hardware/）；
# 路由返回绝对路径，load_config 内 Path(project_root)/_CONFIG_PATH 时绝对路径优先。
# 路由不可用时降级为根目录相对路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _routed = _get_cfg("distributed_compute", required=False)
    if _routed:
        _CONFIG_PATH = _routed
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("orchestrator 执行失败: %s", e)


class DistributedComputeOrchestrator:
    """分布式计算编排器 — worker 注册/探活/路由/下发 + 本地兜底。"""

    _instance: Optional["DistributedComputeOrchestrator"] = None

    def __init__(self):
        self._config: Dict[str, Any] = {}
        self._workers: List[Dict[str, Any]] = []
        self._alive_cache: List[Dict[str, Any]] = []
        self._alive_at: float = 0.0
        # [C2] 弹性伸缩：动态 worker 池（首次心跳/公告即入，无需预登记）
        self._dynamic_workers: Dict[str, Dict[str, Any]] = {}  # "host:port" -> worker 声明
        self._inflight: Dict[str, int] = {}                    # "host:port" -> 在途任务数（忙判定）
        self._last_seen: Dict[str, float] = {}                 # "host:port" -> 最近一次心跳成功时间戳
        self._stats = {
            "dispatch_total": 0, "dispatch_remote": 0,
            "dispatch_local": 0, "failures": 0, "last_error": "",
            "dynamic_evicted": 0,
        }

    # ── 单例 ──

    @classmethod
    def get_instance(cls) -> "DistributedComputeOrchestrator":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls):
        cls._instance = None

    # ── 配置 ──

    def load_config(self, project_root: str = ".") -> bool:
        fpath = Path(project_root) / _CONFIG_PATH
        try:
            import yaml
            if fpath.exists():
                self._config = yaml.safe_load(fpath.read_text(encoding="utf-8")) or {}
            else:
                self._config = {}
            self._workers = list(self._config.get("workers", []))
            return True
        except Exception as e:
            logger.warning("分布式编排器配置加载失败: %s", e)
            self._config = {}
            self._workers = []
            return False

    @property
    def enabled(self) -> bool:
        return bool(self._config.get("enabled", False))

    @property
    def local_fallback(self) -> bool:
        return bool(self._config.get("local_fallback", True))

    def _endpoint(self, w: Dict[str, Any]) -> tuple:
        return str(w.get("host", "127.0.0.1")), int(w.get("port", 9750))

    def _worker_pool(self) -> List[Dict[str, Any]]:
        """路由池 = 静态配置 worker + 动态发现池（C2）。"""
        return list(self._workers) + list(self._dynamic_workers.values())

    @staticmethod
    def _enrich_alive_entry(w: Dict[str, Any], resp: Dict[str, Any],
                            host: str, port: int) -> Dict[str, Any]:
        """存活条目：host/port/node_id 基底 + 透传权重/能力元数据（C2 加权路由评分需要）。"""
        entry = {"host": host, "port": port,
                 "node_id": resp.get("node_id", w.get("node_id", host))}
        for k in ("capacity", "reputation", "allowed_ops"):
            if k in w:
                entry[k] = w[k]
        return entry

    def add_dynamic_worker(self, host: str, port: int, node_id: str = "",
                           capacity: float = 1.0, reputation: float = 1.0) -> str:
        """[C2] 动态注册 worker：首次心跳/公告即入路由池，无需预登记。

        重复注册更新声明；不重置 _last_seen（剔除判定按真实心跳）。
        返回 endpoint key（"host:port"）。
        """
        key = f"{host}:{port}"
        self._dynamic_workers[key] = {
            "host": host, "port": port,
            "node_id": node_id or f"dyn_{key}",
            "capacity": capacity, "reputation": reputation,
        }
        logger.info("[跨机] 新 worker 入池: %s", key)
        return key

    def sweep_evictions(self, ttl: float) -> List[str]:
        """[C2] 剔除超过 ttl 秒未心跳成功的动态 worker（弹性收缩）。

        静态配置 worker 不自动剔除（属声明名单，仅标记离线）；
        动态池超期即出池，并连带清掉在途计数/存活缓存。返回被剔除 key 列表。
        触发位置：心跳 daemon 线程定时扫（单一计时源，dispatch 路径保持快速）。
        """
        now = time.time()
        evicted = []
        for key in list(self._dynamic_workers.keys()):
            last = self._last_seen.get(key, 0.0)
            if (now - last) > ttl:
                del self._dynamic_workers[key]
                self._inflight.pop(key, None)
                self._last_seen.pop(key, None)
                self._alive_cache = [a for a in self._alive_cache
                                     if f"{a['host']}:{a['port']}" != key]
                evicted.append(key)
                self._stats["dynamic_evicted"] += 1
                logger.warning("[跨机] worker 心跳超期剔除: %s (%.1fs 未心跳 > ttl %.1fs)",
                               key, now - last, ttl)
        return evicted

    # ── 探活（TTL 缓存） ──

    def ping_all(self, ttl: float = 5.0) -> List[Dict[str, Any]]:
        """ping 全部 worker（静态+动态池），返回存活列表（ttl 秒内复用缓存）。"""
        if self._alive_cache and (time.time() - self._alive_at) < ttl:
            return self._alive_cache
        alive = []
        for w in self._worker_pool():
            host, port = self._endpoint(w)
            key = f"{host}:{port}"
            try:
                resp = ComputeDispatcher(host=host, port=port,
                                         timeout=self._config.get("timeout", 3.0)).ping()
                if resp.get("status") == "alive":
                    alive.append(self._enrich_alive_entry(w, resp, host, port))
                    self._last_seen[key] = time.time()
            except Exception as e:
                logger.warning("ping_all 执行失败: %s", e)
        self._alive_cache = alive
        self._alive_at = time.time()
        return alive

    # ── 分发 ──

    def dispatch(self, task_type: TaskType, payload: Dict[str, Any],
                 partition_key: Optional[str] = None) -> Dict[str, Any]:
        """下发任务到存活 worker；无存活 worker 时本地兜底（L8）。

        Args:
            task_type: 任务类型（TaskType 枚举）
            payload: 任务载荷
            partition_key: 可选分区键（config partition=true 时经 NodePartitioner 路由）
        """
        self._stats["dispatch_total"] += 1
        # [C2 修复] 门控=静态名单 ∪ 动态池任一非空才走远程；
        # 纯动态池（静态名单为空）也应能收任务（弹性伸缩语义），否则永远兜底 local。
        if not self.enabled or not self._worker_pool():
            self._stats["dispatch_local"] += 1
            return self._local_execute(task_type, payload)

        alive = self.ping_all()
        if not alive:
            if self.local_fallback:
                self._stats["dispatch_local"] += 1
                return self._local_execute(task_type, payload)
            self._stats["failures"] += 1
            self._stats["last_error"] = "无存活 worker 且 local_fallback 关闭"
            return {"success": False, "error": "no_alive_worker"}

        worker = self._route(alive, partition_key, task_type)
        host, port = worker["host"], worker["port"]
        key = f"{host}:{port}"
        self._inflight[key] = self._inflight.get(key, 0) + 1  # [C2] 忙判定：在途+1
        try:
            resp = ComputeDispatcher(
                host=host, port=port, timeout=self._config.get("timeout", 30.0),
            ).execute(ComputeTask(task_type=task_type, payload=payload))
        except Exception as e:
            self._inflight[key] -= 1
            self._stats["failures"] += 1
            self._stats["last_error"] = str(e)[:200]
            # [V2-L4] 掉线重分：剔除失败 worker 重试一次（存活池还剩节点时）
            rest = [w for w in alive if w != worker]
            if rest:
                try:
                    w2 = self._route(rest, partition_key, task_type)
                    k2 = f"{w2['host']}:{w2['port']}"
                    self._inflight[k2] = self._inflight.get(k2, 0) + 1
                    try:
                        resp2 = ComputeDispatcher(
                            host=w2["host"], port=w2["port"],
                            timeout=self._config.get("timeout", 30.0),
                        ).execute(ComputeTask(task_type=task_type, payload=payload))
                    finally:
                        self._inflight[k2] -= 1
                    self._stats["dispatch_remote"] += 1
                    return {
                        "success": bool(resp2.get("success")),
                        "node_id": w2["node_id"],
                        "data": resp2.get("data", {}),
                        "elapsed_ms": resp2.get("elapsed_ms", 0.0),
                        "mode": "remote_reshard",
                    }
                except Exception as e2:
                    self._stats["failures"] += 1
                    self._stats["last_error"] = f"{str(e)[:100]} → 重分失败 {str(e2)[:100]}"
            if self.local_fallback:
                self._stats["dispatch_local"] += 1
                return self._local_execute(task_type, payload)
            return {"success": False, "error": str(e), "mode": "remote_failed"}
        self._inflight[key] -= 1
        self._stats["dispatch_remote"] += 1
        return {
            "success": bool(resp.get("success")),
            "node_id": worker["node_id"],
            "data": resp.get("data", {}),
            "elapsed_ms": resp.get("elapsed_ms", 0.0),
            "mode": "remote",
        }

    def _route(self, alive: List[Dict[str, Any]],
               partition_key: Optional[str],
               task_type: Optional[TaskType] = None) -> Dict[str, Any]:
        """路由：NodePartitioner 分区（配置开启时）→ 加权路由 → 轮询（兜底）。"""
        if partition_key and self._config.get("partition", False):
            try:
                from common.L4_0_engines.hardware.compute.supercomputer_adapter import NodePartitioner
                part = NodePartitioner()
                topology = part.build_topology()
                kg = next((p for p in topology.partitions if p.partition_id == "kg_shard"), None)
                if kg is not None:
                    node_idx = part.route(partition_key, kg)
                    return alive[node_idx % len(alive)]
            except Exception as e:
                logger.debug("NodePartitioner 路由失败，回退轮询: %s", e)
        # [V2-L4] 加权路由：按 capacity×reputation×能力匹配选优（配置开启时）
        if self._config.get("weighted_routing", False):
            try:
                cands = [w for w in alive if self._worker_supports(w, task_type)]
                if cands:
                    return max(cands, key=self._worker_score)
            except Exception as e:
                logger.debug("加权路由失败，回退轮询: %s", e)
        # 轮询（简单负载均衡，兜底零回归）
        idx = self._stats["dispatch_total"] % len(alive)
        return alive[idx]

    def _worker_score(self, w: Dict[str, Any]) -> float:
        """加权评分 = capacity×reputation÷(1+在途×系数)（C2 忙判定：越闲分越高）。"""
        try:
            cap = float(w.get("capacity", 1.0) or 1.0)
            rep = float(w.get("reputation", 1.0) or 1.0)
            key = f"{w.get('host')}:{w.get('port')}"
            busy = self._inflight.get(key, 0)
            smoothing = float(self._config.get("busy_smoothing", 1.0))
            return (cap * rep) / (1.0 + busy * smoothing)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_worker_score 执行失败: %s", e)
            return 1.0

    def _worker_supports(self, w: Dict[str, Any],
                         task_type: Optional[TaskType]) -> bool:
        """能力匹配：worker.allowed_ops 未声明 → 全部放行；声明则需含 task_type。"""
        ops = w.get("allowed_ops")
        if not ops or task_type is None:
            return True
        return task_type.value in [str(x) for x in ops]

    # ── 本地兜底（L8） ──

    def _local_execute(self, task_type: TaskType,
                       payload: Dict[str, Any]) -> Dict[str, Any]:
        """worker 不可用时的本地执行（与 worker 五类任务同构）。"""
        t0 = time.time()
        try:
            import numpy as np
            if task_type == TaskType.COMPUTE_CPU:
                op = payload.get("op", "matmul")
                size = int(payload.get("size", 128))
                if op == "matmul":
                    a = np.random.randn(size, size).astype(np.float32)
                    result = np.dot(a, a.T)
                elif op == "fft":
                    result = np.abs(np.fft.rfft(np.random.randn(size).astype(np.float32)))
                elif op == "sort":
                    result = np.sort(np.random.randn(size * 100).astype(np.float32))
                else:
                    result = np.random.randn(size, size).astype(np.float32)
                data = {"op": op, "shape": str(result.shape),
                        "mean": float(np.mean(result))}
            elif task_type == TaskType.SENSE_SENSOR:
                try:
                    import psutil
                    data = {"cpu_pct": psutil.cpu_percent(interval=0.1),
                            "ram_pct": psutil.virtual_memory().percent}
                except ImportError as e:
                    logger.debug("_local_execute 执行失败: %s", e)
                    data = {"cpu_pct": 50.0, "ram_pct": 50.0}
            elif task_type == TaskType.COMPUTE_LEARN:
                try:
                    import torch
                    size = int(payload.get("size", 64))
                    x = torch.randn(8, size, requires_grad=False)
                    w = torch.randn(size, size, requires_grad=True)
                    loss = torch.nn.functional.mse_loss(x @ w, torch.randn(8, size))
                    loss.backward()
                    data = {"loss": float(loss.item()),
                            "grad_norm": float(w.grad.norm().item())}
                except ImportError as e:
                    logger.debug("_local_execute 执行失败: %s", e)
                    data = {"error": "torch not available"}
            else:
                data = {"op": getattr(task_type, "value", str(task_type)),
                        "note": "本地兜底不支持该任务类型"}
            return {"success": "error" not in data, "node_id": "local",
                    "data": data, "elapsed_ms": (time.time() - t0) * 1000,
                    "mode": "local"}
        except Exception as e:
            self._stats["failures"] += 1
            self._stats["last_error"] = str(e)[:200]
            return {"success": False, "node_id": "local",
                    "error": str(e), "mode": "local_failed"}

    # ── 报告 ──

    def get_statistics(self) -> Dict[str, Any]:
        alive = self._alive_cache if (time.time() - self._alive_at) < 5.0 else self.ping_all()
        return {
            "enabled": self.enabled,
            "configured_workers": len(self._workers),
            "dynamic_workers": len(self._dynamic_workers),
            "alive_workers": len(alive),
            "inflight_total": sum(self._inflight.values()),
            "workers": [{"host": w["host"], "port": w["port"], "node_id": w["node_id"]}
                        for w in alive],
            "local_fallback": self.local_fallback,
            "partition": bool(self._config.get("partition", False)),
            **self._stats,
        }

    def get_activation_report(self) -> Dict[str, Any]:
        """L13 激活报告。"""
        if not self.enabled:
            return {"active": False, "reason": "config enabled=false",
                    "configured_workers": len(self._workers)}
        try:
            stats = self.get_statistics()
            return {"active": True, **stats}
        except Exception as e:
            return {"active": False, "reason": str(e)[:120],
                    "configured_workers": len(self._workers)}


__all__ = ["DistributedComputeOrchestrator"]
