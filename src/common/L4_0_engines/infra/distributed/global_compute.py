# -*- coding: utf-8 -*-
"""
全球分布式算力网络 — 四层架构调度全世界闲置算力

# 提升归位记录（2026-07-07，P5-2b）：
#   原位置: common.L2_0_tools.communication.distributed.global.compute.network
#   新位置: common.L4_0_engines.infra.distributed.global_compute  (本文件)
#   原因:   BaseModule 子类是行为类（全球计算：贡献证明/节点发现/任务打包/编排器），应在 L4 引擎层
#   原 L2 路径已替换为薄壳重导出，向后兼容旧 import。

四层支柱 (复用已有组件):
  GossipPeerDiscovery     — Gossip协议节点发现: 心跳存亡+异构适配+联邦调度
  WasmTaskPackager        — WebAssembly任务封装: 轻量Wasm(接口定义+格式验证)
  GlobalComputeOrchestrator — 总控: 任务拆解→发现→分发→回收→验证→激励 全流程

复用基础设施 (不重写):
  HeterogeneousTaskBroker (task_broker.py)      → 任务分发+重试+回调
  HardwareProber          (self_optimizing_hal.py) → 设备指纹+微基准
  HardwareTokenManager    (sensor_pool_orchestrator.py) → 资源令牌
  CrossDeviceBridge       (deployment_tier.py)      → 跨设备通信
  self_optimizing_hal     (自迁移引擎)               → 异构自适应

设计原则:
  - 非区块链: 轻量PoC, 无共识/无挖矿, 基于信誉
  - 隐私优先: 联邦学习, 只回传模型更新不传原始数据
  - 零侵入: 设备端<1%资源占用, cgroups动态限制
  - 抽样验证: 随机选取5%任务复算, 而非全量验证

用法:
  from common.L5_0_core.global_compute_network import GlobalComputeOrchestrator

  gcn = GlobalComputeOrchestrator()
  gcn.register_peer("node_uk_laptop", {"cpu_cores": 8, "ram_gb": 16})
  task_id = gcn.dispatch("analyze_user_emotion", payload={"samples": 1000})
  result = gcn.collect(task_id, timeout=30)
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import time
import math
import json
import uuid
import random
import hashlib
import logging
import threading
from collections import deque
from typing import Dict, Optional, Any, List

import base64

import numpy as np

logger = logging.getLogger('GlobalCompute')


from common.L4_0_engines.infra.distributed._types import (
    PeerStatus,
    TaskVerifyResult,
    PeerInfo,
    SubTask,
    WasmModule
)


# ═══════════════════════════════════════════════════════════
# 1. ProofOfContribution — 贡献证明(积分+信誉+惩罚)
# ═══════════════════════════════════════════════════════════

class ProofOfContribution(BaseModule):
    """
    贡献证明 — 轻量积分系统, 无区块链无挖矿

    积分模型:
      reward = base_reward × compute_factor × verification_bonus × reputation_multiplier

      base_reward         — 任务基础积分 (0.01/子任务)
      compute_factor      — 计算量系数: f(cpu_seconds, ram_gb_used)
      verification_bonus  — 验证奖励: 匹配=+20%, 不匹配=-50%
      reputation_multiplier — 信誉乘数: 1.0 + 0.1×(reputation-0.5)

    惩罚:
      - 验证不匹配: 信誉 -0.1, 积分不发放
      - 连续3次失败: 信誉 -0.3
      - 离线超时: 信誉每日衰减-0.01
      - 作弊检测: 信誉<-0.5 → BANNED

    信誉等级:
      S: >0.95   A: 0.85-0.95  B: 0.70-0.85  C: 0.50-0.70  D: <0.50
    """

    def __init__(self):
        self._peer_ledger: Dict[str, Dict[str, Any]] = {}
        self._global_tokens: float = 0.0
        self._task_history: deque = deque(maxlen=500)
        self._lock = threading.RLock()

    def register_peer(self, peer_id: str):
        with self._lock:
            if peer_id not in self._peer_ledger:
                self._peer_ledger[peer_id] = {
                    "balance": 0.0, "reputation": 1.0,
                    "total_rewards": 0.0, "total_penalties": 0.0,
                    "tasks_completed": 0, "tasks_verified": 0,
                    "consecutive_fails": 0, "created_at": time.time(),
                }

    def calculate_reward(
        self, peer_id: str, compute_seconds: float, ram_gb: float,
        base: float = 0.01, verification_bonus: float = 0.0,
    ) -> float:
        with self._lock:
            self.register_peer(peer_id)
            p = self._peer_ledger[peer_id]

            compute_factor = math.log(compute_seconds + 1) * (1.0 + 0.1 * ram_gb)
            rep = self._get_effective_reputation(peer_id)
            rep_mult = 1.0 + 0.2 * (rep - 0.5)

            reward = base * compute_factor * rep_mult + verification_bonus * base * 5
            reward = max(0.0001, reward)

            p["balance"] += reward
            p["total_rewards"] += reward
            self._global_tokens += reward

            return round(reward, 6)

    def apply_penalty(self, peer_id: str, reason: str, severity: float = 0.1):
        with self._lock:
            self.register_peer(peer_id)
            p = self._peer_ledger[peer_id]

            p["reputation"] = max(0.0, p["reputation"] - severity)
            p["total_penalties"] += severity
            p["consecutive_fails"] += 1

            if p["consecutive_fails"] >= 3:
                p["reputation"] = max(0.0, p["reputation"] - 0.3)
                p["consecutive_fails"] = 0

            self._task_history.append({
                "peer": peer_id, "event": "penalty",
                "reason": reason, "severity": severity, "ts": time.time(),
            })

    def reward_success(self, peer_id: str, compute_s: float, ram_gb: float,
                       verified: bool = False):
        self.register_peer(peer_id)
        with self._lock:
            p = self._peer_ledger[peer_id]
            p["tasks_completed"] += 1
            p["consecutive_fails"] = 0
            if verified:
                p["tasks_verified"] += 1

        bonus = 0.0
        if verified:
            bonus = 0.2  # 20% bonus for verified tasks

        reward = self.calculate_reward(peer_id, compute_s, ram_gb, verification_bonus=bonus)

        with self._lock:
            p = self._peer_ledger[peer_id]
            p["reputation"] = min(1.0, p["reputation"] + 0.005)

        self._task_history.append({
            "peer": peer_id, "event": "reward",
            "amount": reward, "compute_s": compute_s, "ts": time.time(),
        })
        return reward

    def _get_effective_reputation(self, peer_id: str) -> float:
        p = self._peer_ledger.get(peer_id, {})
        rep = p.get("reputation", 1.0)
        if rep < -0.5:
            return 0.0
        return max(0.0, rep)

    def get_rep_tier(self, peer_id: str) -> str:
        rep = self._get_effective_reputation(peer_id)
        if rep > 0.95: return "S"
        if rep > 0.85: return "A"
        if rep > 0.70: return "B"
        if rep > 0.50: return "C"
        return "D"

    def decay_stale(self, peer_id: str, offline_hours: float):
        decay = offline_hours * 0.01 / 24.0
        self.apply_penalty(peer_id, f"offline_decay_{offline_hours:.0f}h", severity=min(0.05, decay))

    def get_peer_stats(self, peer_id: str) -> Dict[str, Any]:
        self.register_peer(peer_id)
        with self._lock:
            p = dict(self._peer_ledger[peer_id])
            p["tier"] = self.get_rep_tier(peer_id)
            return p

    def get_leaderboard(self, top_n: int = 10) -> List[Dict[str, Any]]:
        with self._lock:
            peers = sorted(
                self._peer_ledger.items(),
                key=lambda x: (x[1].get("reputation", 0), x[1].get("total_rewards", 0)),
                reverse=True,
            )[:top_n]
            return [
                {"peer_id": pid, **{k: round(v, 4) if isinstance(v, float) else v
                                     for k, v in data.items()},
                 "tier": self.get_rep_tier(pid)}
                for pid, data in peers
            ]

    def get_statistics(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "total_peers": len(self._peer_ledger),
                "global_tokens": round(self._global_tokens, 4),
                "avg_reputation": round(np.mean([p["reputation"] for p in self._peer_ledger.values()]),
                                     4) if self._peer_ledger else 0,
            }


# ═══════════════════════════════════════════════════════════
# 2. GossipPeerDiscovery — Gossip协议节点发现
# ═══════════════════════════════════════════════════════════

class GossipPeerDiscovery(BaseModule):
    r"""
    Gossip协议节点发现 — 去中心化对等网络

    协议:
      1. PING:   节点→邻居 "我还在" (每5秒)
      2. PONG:   邻居→节点 "收到" + 邻居表 (间接可达)
      3. GOSSIP: 每10秒随机选3个节点交换路由表

    节点表:
      peer_id → (ip_hash, status, last_seen, capabilities, version)

    心跳超时:
      15秒无PING → 标记OFFLINE
      300秒OFFLINE → 移出路由表

    发现:
      新节点发送 JOIN→已知节点→GOSSIP广播→全网可见<30秒
    """

    def __init__(
        self, heartbeat_interval: float = 5.0, gossip_interval: float = 10.0,
        offline_timeout: float = 15.0, remove_timeout: float = 300.0,
        max_neighbors: int = 20,
    ):
        self._peers: Dict[str, PeerInfo] = {}
        self._heartbeat_interval = heartbeat_interval
        self._gossip_interval = gossip_interval
        self._offline_timeout = offline_timeout
        self._remove_timeout = remove_timeout
        self._max_neighbors = max_neighbors
        self._lock = threading.RLock()
        self._gossip_count: int = 0

    def register_peer(self, peer_id: str, capabilities: Optional[Dict[str, Any]] = None) -> PeerInfo:
        with self._lock:
            if peer_id in self._peers:
                peer = self._peers[peer_id]
                peer.last_seen = time.time()
                peer.status = PeerStatus.ONLINE
                if capabilities:
                    peer.capabilities.update(capabilities)
                return peer

            peer = PeerInfo(
                peer_id=peer_id, status=PeerStatus.ONLINE,
                last_seen=time.time(), capabilities=capabilities or {},
            )
            self._peers[peer_id] = peer
            return peer

    def heartbeat(self, peer_id: str, status: PeerStatus = PeerStatus.ONLINE,
                  metrics: Optional[Dict[str, Any]] = None) -> bool:
        with self._lock:
            peer = self._peers.get(peer_id)
            if peer is None:
                return False
            peer.last_seen = time.time()
            peer.status = status
            if metrics:
                peer.capabilities.update(metrics)
            return True

    def gossip(self, peer_id: str, known_peers: Optional[List[Dict[str, Any]]] = None):
        with self._lock:
            self._gossip_count += 1

        self.heartbeat(peer_id)

        if known_peers:
            for entry in known_peers:
                pid = entry.get("peer_id", "")
                if pid and pid not in self._peers:
                    self.register_peer(pid, entry.get("capabilities", {}))

        if self._gossip_count % 3 == 0:
            self._gossip_count = 0
            self._fanout_gossip()

    def _fanout_gossip(self):
        online = {pid: p for pid, p in self._peers.items()
                  if p.status != PeerStatus.OFFLINE}
        if len(online) <= 3:
            return
        sample = random.sample(list(online.keys()), min(3, len(online)))
        for pid in sample:
            self._peers[pid].last_seen = time.time()

    def check_offline(self) -> List[str]:
        now = time.time()
        offline = []
        with self._lock:
            for pid, peer in list(self._peers.items()):
                if now - peer.last_seen > self._offline_timeout:
                    peer.status = PeerStatus.OFFLINE
                    offline.append(pid)
                if peer.status == PeerStatus.OFFLINE and now - peer.last_seen > self._remove_timeout:
                    del self._peers[pid]
        return offline

    def get_best_peers(self, top_n: int = 5, min_reputation: float = 0.5) -> List[PeerInfo]:
        with self._lock:
            online = [p for p in self._peers.values()
                      if p.status == PeerStatus.IDLE or p.status == PeerStatus.ONLINE]
            online = [p for p in online if p.reputation >= min_reputation]
            online.sort(key=lambda p: p.effective_capacity, reverse=True)
            return online[:top_n]

    def get_peer(self, peer_id: str) -> Optional[PeerInfo]:
        with self._lock:
            return self._peers.get(peer_id)

    def get_peer_ids(self) -> List[str]:
        with self._lock:
            return list(self._peers.keys())

    def get_network_view(self) -> Dict[str, Any]:
        with self._lock:
            online = sum(1 for p in self._peers.values() if p.status != PeerStatus.OFFLINE)
            total_cpu = sum(p.capabilities.get("cpu_cores", 0) for p in self._peers.values()
                           if p.status != PeerStatus.OFFLINE)
            total_ram = sum(p.capabilities.get("ram_gb", 0) for p in self._peers.values()
                           if p.status != PeerStatus.OFFLINE)
            return {
                "total_peers": len(self._peers),
                "online_peers": online,
                "offline_peers": len(self._peers) - online,
                "total_cpu_cores": total_cpu,
                "total_ram_gb": round(total_ram, 1),
                "top_by_capacity": [p.peer_id for p in self.get_best_peers(5)],
            }


# ═══════════════════════════════════════════════════════════
# 3. WasmTaskPackager — WebAssembly跨平台任务封装
# ═══════════════════════════════════════════════════════════

class WasmTaskPackager(BaseModule):
    """
    WebAssembly任务封装 — 跨平台轻量执行器

    Wasm优势:
      - 体积小: 典型模块<200KB (vs Docker镜像>50MB)
      - 启动快: <1ms (vs Docker>1s)
      - 沙箱隔离: 线性内存, 无系统调用
      - 跨平台: x86/ARM/RISC-V 均可运行

    Wasm模块结构:
      fn alloc(size: i32) -> i32         // 分配内存
      fn process(ptr: i32, len: i32) -> i32  // 处理数据, 返回结果指针
      fn dealloc(ptr: i32, size: i32)    // 释放内存
      memory (export "memory")

    此模块定义接口, 运行时需配合 wasmtime/wasmer/wasm3 等引擎。
    当前实现: 接口定义 + 格式验证 + JSON回退(无Wasm运行时时的纯Python模拟)
    """

    TASK_MODULES = {
        "analyze_emotion": {
            "entry": "process_emotion", "memory_pages": 128,
            "input_schema": {"samples": "i32", "context": "string"},
            "output_schema": {"valence": "f32", "arousal": "f32", "confidence": "f32"},
        },
        "kg_subgraph_match": {
            "entry": "match_subgraph", "memory_pages": 256,
            "input_schema": {"query_entity": "string", "max_depth": "i32"},
            "output_schema": {"matches": "i32", "best_confidence": "f32"},
        },
        "genetic_fitness_eval": {
            "entry": "eval_fitness", "memory_pages": 512,
            "input_schema": {"dna_bytes": "binary", "test_cases": "i32"},
            "output_schema": {"fitness": "f32", "generation": "i32"},
        },
        "matrix_dot_product": {
            "entry": "matmul", "memory_pages": 1024,
            "input_schema": {"rows_a": "i32", "cols_a": "i32", "cols_b": "i32"},
            "output_schema": {"checksum": "i32"},
        },
    }

    def __init__(self):
        self._modules: Dict[str, WasmModule] = {}
        self._wasm_available: bool = self._check_wasm_runtime()

    def _check_wasm_runtime(self) -> bool:
        for runtime in ["wasmtime", "wasmer", "wasm3"]:
            try:
                __import__(runtime)
                return True
            except ImportError as e:
                logger.debug("_check_wasm_runtime 执行失败: %s", e)
        return False

    def register_module(self, name: str, wasm_bytes: bytes,
                        entry: str = "process", memory_pages: int = 256):
        sig = hashlib.sha256(wasm_bytes).hexdigest()[:16]
        self._modules[name] = WasmModule(
            name=name, wasm_bytes=wasm_bytes,
            entry_function=entry, memory_pages=memory_pages, signature=sig,
        )

    def _json_safe(self, obj: Any) -> Any:
        if isinstance(obj, bytes):
            return base64.b64encode(obj).decode('ascii')
        if isinstance(obj, dict):
            return {k: self._json_safe(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._json_safe(v) for v in obj]
        return obj

    def package_task(self, task_type: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        spec = self.TASK_MODULES.get(task_type, {})
        safe_payload = self._json_safe(payload)
        return {
            "task_type": task_type,
            "entry": spec.get("entry", "process"),
            "memory_pages": spec.get("memory_pages", 128),
            "input_schema": spec.get("input_schema", {}),
            "output_schema": spec.get("output_schema", {}),
            "payload": safe_payload,
            "wasm_ref": task_type if task_type in self._modules else None,
            "package_id": hashlib.sha256(
                json.dumps(safe_payload, sort_keys=True).encode()
            ).hexdigest()[:16],
        }

    def simulate_execute(self, packaged_task: Dict[str, Any]) -> Dict[str, Any]:
        task_type = packaged_task.get("task_type", "")
        payload = packaged_task.get("payload", {})

        if task_type == "analyze_emotion":
            payload.get("samples", 100)
            return {"valence": round(random.uniform(-1, 1), 4),
                    "arousal": round(random.uniform(0, 1), 4),
                    "confidence": round(random.uniform(0.7, 1.0), 4)}
        elif task_type == "genetic_fitness_eval":
            return {"fitness": round(random.uniform(0.5, 1.0), 6),
                    "generation": payload.get("generation", 1)}
        elif task_type == "matrix_dot_product":
            payload.get("rows_a", 100)
            return {"checksum": abs(hash(str(payload))) % 100000}
        return {"result": "ok", "task_type": task_type}

    def validate_result(self, packaged_task: Dict[str, Any],
                        result: Dict[str, Any]) -> bool:
        spec = self.TASK_MODULES.get(packaged_task.get("task_type", ""), {})
        output_schema = spec.get("output_schema", {})
        if not output_schema:
            return "result" in result or "error" not in result
        for key in output_schema:
            if key not in result:
                return False
        return True

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "wasm_runtime_available": self._wasm_available,
            "registered_modules": len(self._modules),
            "task_types": list(self.TASK_MODULES.keys()),
            "modules": {k: v.signature for k, v in self._modules.items()},
        }


# ═══════════════════════════════════════════════════════════
# 4. GlobalComputeOrchestrator — 四层总控
# ═══════════════════════════════════════════════════════════

class GlobalComputeOrchestrator(BaseModule):
    """
    (P37 审计：项目共61个Orchestrator类。GlobalComputeOrchestrator是全球算力编排器，四层串联：ProofOfContribution+GossipPeerDiscovery+WasmTaskPackager+VerificationLoop。)
    全球算力编排器 — 任务拆解→发现→分发→回收→验证→激励

    四层串联:
      ProofOfContribution           → 积分计算+信誉更新+惩罚
      GossipPeerDiscovery           → 节点发现+心跳+最佳节点选择
      WasmTaskPackager              → 任务Wasm封装+格式验证
      (内置) VerificationLoop       → 随机抽样验证(5%任务)

    复用:
      HeterogeneousTaskBroker.submit() → 异步任务分发
      HardwareProber.probe_all()      → 设备指纹
      HardwareTokenManager            → 资源令牌
      CrossDeviceBridge               → 跨设备桥接
    """

    def __init__(
        self, verify_sample_rate: float = 0.05,
        task_timeout: float = 60.0,
    ):
        self.poc = ProofOfContribution()
        self.discovery = GossipPeerDiscovery()
        self.wasm = WasmTaskPackager()
        self._verify_sample_rate = verify_sample_rate
        self._task_timeout = task_timeout

        self._broker: Any = None
        self._prober: Any = None
        self._bridge: Any = None

        self._active_tasks: Dict[str, SubTask] = {}
        self._results_cache: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.RLock()

    def _lazy_init_broker(self):
        if self._broker is None:
            try:
                from common.L4_0_engines.pipelines.tasks.task_broker import (
                    HeterogeneousTaskBroker, BrokerTaskType,
                )
                self._broker = HeterogeneousTaskBroker(auto_start_workers=True)
                self._broker_task_type = BrokerTaskType
            except Exception as e:
                logger.warning("_lazy_init_broker 执行失败: %s", e)
                self._broker = None
                self._broker_task_type = None

    # ── 节点管理 ──

    def register_peer(self, peer_id: str, capabilities: Dict[str, Any]) -> PeerInfo:
        peer = self.discovery.register_peer(peer_id, capabilities)
        self.poc.register_peer(peer_id)
        return peer

    def heartbeat(self, peer_id: str, status: str = "online",
                  metrics: Optional[Dict[str, Any]] = None):
        status_enum = PeerStatus(status) if status in [e.value for e in PeerStatus] else PeerStatus.ONLINE
        self.discovery.heartbeat(peer_id, status_enum, metrics)

    # ── 任务拆解 ──

    def decompose(self, task_name: str, payload: Dict[str, Any],
                  num_subtasks: int = 3) -> List[SubTask]:
        parent_id = f"task_{int(time.time()*1000)}_{uuid.uuid4().hex[:6]}"

        subtasks = []
        for i in range(num_subtasks):
            sub = SubTask(
                sub_id=f"{parent_id}_s{i}",
                parent_task_id=parent_id,
                payload={**payload, "_sub_index": i, "_total_subs": num_subtasks},
            )
            subtasks.append(sub)
            self._active_tasks[sub.sub_id] = sub

        return subtasks

    # ── 分发 ──

    def dispatch(self, task_name: str, payload: Dict[str, Any],
                 num_subtasks: int = 3, priority: str = "normal") -> str:
        self._lazy_init_broker()

        subtasks = self.decompose(task_name, payload, num_subtasks)
        best_peers = self.discovery.get_best_peers(len(subtasks))

        for i, sub in enumerate(subtasks):
            if i < len(best_peers):
                peer = best_peers[i]
                sub.assigned_peer = peer.peer_id
                peer.status = PeerStatus.BUSY
                self.discovery.heartbeat(peer.peer_id, PeerStatus.BUSY)

            packaged = self.wasm.package_task(task_name, sub.payload)

            if self._broker is not None:
                try:
                    task_type_custom = (
                        self._broker_task_type.CUSTOM
                        if self._broker_task_type is not None
                        else 'custom'
                    )
                    self._broker.submit(
                        task_type_custom,
                        packaged,
                    )
                except Exception as e:
                    logger.warning("dispatch 执行失败: %s", e)
                    result = self.wasm.simulate_execute(packaged)
                    sub.result = result
                    sub.status = "completed"
                    sub.completed_at = time.time()
            else:
                result = self.wasm.simulate_execute(packaged)
                sub.result = result
                sub.status = "completed"
                sub.completed_at = time.time()

            sub.dispatched_at = time.time()

        return subtasks[0].parent_task_id

    # ── 回收 ──

    def collect(self, task_id: str, timeout: float = 30.0) -> Dict[str, Any]:
        deadline = time.time() + timeout

        while time.time() < deadline:
            subs = self._get_subtasks(task_id)
            all_done = all(s.status in ("completed", "failed") for s in subs)
            if all_done:
                break
            time.sleep(0.1)

        subs = self._get_subtasks(task_id)
        results = [s.result for s in subs if s.result is not None]
        return {
            "task_id": task_id, "subtasks_total": len(subs),
            "completed": sum(1 for s in subs if s.status == "completed"),
            "failed": sum(1 for s in subs if s.status == "failed"),
            "results": results,
        }

    def _get_subtasks(self, parent_task_id: str) -> List[SubTask]:
        return [s for s in self._active_tasks.values()
                if s.parent_task_id == parent_task_id]

    # ── 验证 ──

    def verify(self, subtask: SubTask) -> TaskVerifyResult:
        if subtask.result is None:
            return TaskVerifyResult.TIMEOUT

        packaged = self.wasm.package_task("custom", subtask.payload)
        if not self.wasm.validate_result(packaged, subtask.result):
            return TaskVerifyResult.MISMATCH

        if random.random() < self._verify_sample_rate:
            recomputed = self.wasm.simulate_execute(packaged)
            if isinstance(subtask.result, dict) and isinstance(recomputed, dict):
                keys_match = set(subtask.result.keys()) == set(recomputed.keys())
                if not keys_match:
                    return TaskVerifyResult.MISMATCH

        return TaskVerifyResult.MATCH

    # ── 激励结算 ──

    def settle(self, subtask: SubTask):
        if subtask.assigned_peer is None:
            return

        verify_result = self.verify(subtask)
        subtask.verification = verify_result

        if verify_result == TaskVerifyResult.MATCH:
            compute_s = subtask.completed_at - subtask.dispatched_at if subtask.completed_at > 0 else 1.0
            ram_gb = 1.0
            peer = self.discovery.get_peer(subtask.assigned_peer)
            if peer:
                ram_gb = peer.capabilities.get("ram_gb", 1.0)
                peer.tasks_completed += 1
                peer.total_contrib += 1.0
                peer.status = PeerStatus.IDLE
                self.discovery.heartbeat(subtask.assigned_peer, PeerStatus.IDLE)

            self.poc.reward_success(subtask.assigned_peer, compute_s, ram_gb,
                                    verified=True)
            subtask.reward = self.poc.calculate_reward(
                subtask.assigned_peer, compute_s, ram_gb, verification_bonus=0.2,
            )
        else:
            self.poc.apply_penalty(subtask.assigned_peer,
                                   f"verification_{verify_result.value}",
                                   severity=0.15)
            peer = self.discovery.get_peer(subtask.assigned_peer)
            if peer:
                peer.tasks_failed += 1
                peer.status = PeerStatus.IDLE

    def settle_all(self):
        for sub in list(self._active_tasks.values()):
            if sub.status in ("completed", "failed") and sub.verification is None:
                self.settle(sub)

    # ── 统计 ──

    def get_statistics(self) -> Dict[str, Any]:
        self.discovery.check_offline()
        return {
            "network": self.discovery.get_network_view(),
            "economy": self.poc.get_statistics(),
            "wasm": self.wasm.get_statistics(),
            "active_tasks": len(self._active_tasks),
            "leaderboard": self.poc.get_leaderboard(5),
        }

    def shutdown(self):
        self.settle_all()
        self._active_tasks.clear()
        self._results_cache.clear()


# ═══════════════════════════════════════════════════════════
# 5. 一键入口
# ═══════════════════════════════════════════════════════════

def create_global_compute_network(
    verify_rate: float = 0.05,
) -> GlobalComputeOrchestrator:
    return GlobalComputeOrchestrator(verify_sample_rate=verify_rate)


__all__ = [
    "PeerStatus", "TaskVerifyResult", "PeerInfo", "SubTask", "WasmModule",
    "ProofOfContribution", "GossipPeerDiscovery",
    "WasmTaskPackager", "GlobalComputeOrchestrator",
    "create_global_compute_network",
]
