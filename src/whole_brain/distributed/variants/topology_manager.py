"""分布式节点拓扑管理 — 从 exo-main 提取并精简

提供分布式推理系统的核心拓扑管理能力：
  - NodeInfo: 节点信息（算力/内存/网络/设备）
  - ShardPlacement: 分片放置方案
  - DistributedTopologyManager: 拓扑管理器（节点注册/健康检查/分片放置）
  - compute_ring_placement: 环形分片放置算法
  - estimate_memory_requirement: 内存需求估算

来源: exo-main (Apache 2.0, exo-explore)
适配: 移除 MLX/zenoh 硬依赖，抽象为通用框架
"""

import time
import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from enum import Enum


# ═══════════════════════════════════════════════
# 枚举与基础类型
# ═══════════════════════════════════════════════

from common.L0_0_adapters.hardware.device_factory import DeviceType


class NodeStatus(Enum):
    """节点状态"""
    ONLINE = "online"
    OFFLINE = "offline"
    BUSY = "busy"
    DEGRADED = "degraded"


class ConnectionType(Enum):
    """连接类型"""
    LOCAL = "local"          # 本地进程
    TCP = "tcp"              # TCP 网络
    RDMA = "rdma"            # RDMA 高速网络
    THUNDERBOLT = "thunderbolt"  # 雷电接口


# ═══════════════════════════════════════════════
# 节点信息
# ═══════════════════════════════════════════════

from common.L0_0_adapters.hardware.device_factory import DeviceInfo


@dataclass
class NetworkInfo:
    """网络信息"""
    address: str = "127.0.0.1"
    port: int = 0
    bandwidth_mbps: float = 1000.0   # 带宽（Mbps）
    latency_ms: float = 1.0           # 延迟（ms）
    connection_type: ConnectionType = ConnectionType.LOCAL


@dataclass
class NodeInfo:
    """节点信息

    描述集群中的一个计算节点，包含其硬件、网络和状态信息。
    """
    node_id: str
    hostname: str = ""
    status: NodeStatus = NodeStatus.ONLINE
    devices: List[DeviceInfo] = field(default_factory=list)
    network: NetworkInfo = field(default_factory=NetworkInfo)
    tags: Dict[str, str] = field(default_factory=dict)
    last_heartbeat: float = field(default_factory=time.time)
    registered_at: float = field(default_factory=time.time)

    @property
    def total_memory_bytes(self) -> int:
        """节点总内存（所有设备之和）"""
        return sum(d.memory_total_bytes for d in self.devices)

    @property
    def available_memory_bytes(self) -> int:
        """节点可用内存"""
        return sum(d.memory_available_bytes for d in self.devices)

    @property
    def total_compute_score(self) -> float:
        """节点总算力评分"""
        return sum(d.compute_capability for d in self.devices)

    def update_heartbeat(self):
        """更新心跳时间"""
        self.last_heartbeat = time.time()

    def is_alive(self, timeout_seconds: float = 30.0) -> bool:
        """检查节点是否存活"""
        return (time.time() - self.last_heartbeat) < timeout_seconds


# ═══════════════════════════════════════════════
# 分片放置
# ═══════════════════════════════════════════════

@dataclass
class ShardPlacement:
    """分片放置方案

    描述模型的一个分片应该放置在哪个节点的哪个设备上。
    """
    shard_id: int
    shard_name: str
    node_id: str
    device_id: int = 0
    memory_required_bytes: int = 0
    compute_weight: float = 1.0

    def to_dict(self) -> dict:
        return {
            "shard_id": self.shard_id,
            "shard_name": self.shard_name,
            "node_id": self.node_id,
            "device_id": self.device_id,
            "memory_required_bytes": self.memory_required_bytes,
            "compute_weight": self.compute_weight,
        }


@dataclass
class PlacementPlan:
    """放置计划

    整个模型的分片放置方案。
    """
    model_name: str
    num_shards: int
    shard_placements: List[ShardPlacement] = field(default_factory=list)
    strategy: str = "ring"       # ring, dp, tp, pp
    total_memory_required: int = 0

    @property
    def node_ids(self) -> List[str]:
        """涉及的节点 ID 列表"""
        return list({p.node_id for p in self.shard_placements})

    def get_shards_on_node(self, node_id: str) -> List[ShardPlacement]:
        """获取指定节点上的所有分片"""
        return [p for p in self.shard_placements if p.node_id == node_id]


# ═══════════════════════════════════════════════
# 内存估算
# ═══════════════════════════════════════════════

def estimate_memory_requirement(
    num_layers: int,
    hidden_size: int,
    num_heads: int,
    vocab_size: int,
    intermediate_size: Optional[int] = None,
    bits: int = 16,
    batch_size: int = 1,
    max_seq_len: int = 2048,
    kv_cache_ratio: float = 1.0,
) -> Dict[str, int]:
    """估算模型内存需求

    Args:
        num_layers: 层数
        hidden_size: 隐藏层维度
        num_heads: 注意力头数
        vocab_size: 词表大小
        intermediate_size: FFN 中间维度（默认=4*hidden_size）
        bits: 参数量化位数 (4, 8, 16, 32)
        batch_size: 批大小
        max_seq_len: 最大序列长度
        kv_cache_ratio: KV Cache 比例系数

    Returns:
        内存需求字典（字节）
          - params: 参数内存
          - kv_cache: KV Cache 内存
          - activations: 激活值内存
          - total: 总内存
    """
    if intermediate_size is None:
        intermediate_size = 4 * hidden_size

    bytes_per_param = bits / 8.0

    # 参数数量估算（标准 Transformer）
    # Embedding + Layer * N + LM Head
    embedding_params = vocab_size * hidden_size
    # 每层：SelfAttn(QKV+O) + FFN(up+down) + 2*RMSNorm
    attn_params = 3 * hidden_size * hidden_size + hidden_size * hidden_size  # QKV + O
    ffn_params = 2 * hidden_size * intermediate_size  # up + down (SwiGLU 是 3*，这里保守估 2*)
    norm_params = 2 * hidden_size  # 2 个 RMSNorm
    layer_params = attn_params + ffn_params + norm_params
    total_params = embedding_params + num_layers * layer_params + embedding_params  # LM head 复用 embedding

    params_memory = int(total_params * bytes_per_param)

    # KV Cache 内存
    head_dim = hidden_size // num_heads
    kv_cache_memory = int(
        2 * num_layers * num_heads * head_dim * batch_size * max_seq_len * bytes_per_param * kv_cache_ratio
    )

    # 激活值内存（粗略估算：约等于参数的 10-20%）
    activations_memory = int(params_memory * 0.15)

    total_memory = params_memory + kv_cache_memory + activations_memory

    return {
        "params": params_memory,
        "kv_cache": kv_cache_memory,
        "activations": activations_memory,
        "total": total_memory,
        "total_params": int(total_params),
    }


# ═══════════════════════════════════════════════
# 环形分片放置算法
# ═══════════════════════════════════════════════

def compute_ring_placement(
    num_shards: int,
    nodes: List[NodeInfo],
    memory_per_shard_bytes: int,
    prefer_same_device_type: bool = True,
) -> PlacementPlan:
    """计算环形分片放置方案

    将模型分片按环形顺序均匀分布到可用节点上，
    确保每个节点有足够的内存容纳其分片。

    算法：
      1. 筛选出有足够内存的节点
      2. 按算力排序（算力高的优先）
      3. 均匀分配分片到节点
      4. 每个节点内按设备均衡分配

    Args:
        num_shards: 分片数量
        nodes: 可用节点列表
        memory_per_shard_bytes: 每个分片的内存需求
        prefer_same_device_type: 是否偏好相同设备类型

    Returns:
        放置计划
    """
    # 筛选存活且有足够内存的节点
    alive_nodes = [n for n in nodes if n.is_alive()]
    if not alive_nodes:
        raise ValueError("No alive nodes available")

    # 检查总内存是否足够
    total_memory_needed = num_shards * memory_per_shard_bytes
    total_available = sum(n.available_memory_bytes for n in alive_nodes)
    if total_available < total_memory_needed:
        raise ValueError(
            f"Insufficient total memory: need {total_memory_needed} bytes, "
            f"have {total_available} bytes"
        )

    # 按总算力降序排序
    sorted_nodes = sorted(alive_nodes, key=lambda n: n.total_compute_score, reverse=True)

    # 优先选择设备类型一致的节点
    if prefer_same_device_type and len(sorted_nodes) > 1:
        primary_device = sorted_nodes[0].devices[0].device_type if sorted_nodes[0].devices else DeviceType.CPU
        same_type_nodes = [
            n for n in sorted_nodes
            if any(d.device_type == primary_device for d in n.devices)
        ]
        if len(same_type_nodes) >= 2:
            sorted_nodes = same_type_nodes + [
                n for n in sorted_nodes if n not in same_type_nodes
            ]

    # 分配分片到节点（贪心策略：尽量用最少的节点）
    placements: List[ShardPlacement] = []
    shards_remaining = num_shards

    for node in sorted_nodes:
        if shards_remaining <= 0:
            break

        # 计算这个节点最多能放多少分片
        max_shards_on_node = node.available_memory_bytes // memory_per_shard_bytes
        if max_shards_on_node <= 0:
            continue

        shards_to_assign = min(shards_remaining, max_shards_on_node)

        # 在节点内的设备间分配
        devices = sorted(
            node.devices,
            key=lambda d: d.memory_available_bytes,
            reverse=True,
        )

        shard_idx = num_shards - shards_remaining
        device_idx = 0
        for i in range(shards_to_assign):
            device = devices[device_idx % len(devices)] if devices else DeviceInfo(device_type=DeviceType.CPU)
            placements.append(
                ShardPlacement(
                    shard_id=shard_idx + i,
                    shard_name=f"layer_{shard_idx + i}",
                    node_id=node.node_id,
                    device_id=device.device_id,
                    memory_required_bytes=memory_per_shard_bytes,
                    compute_weight=1.0 / num_shards,
                )
            )
            device_idx += 1

        shards_remaining -= shards_to_assign

    if shards_remaining > 0:
        # 如果贪心不够，用所有节点平均分配
        placements = []
        num_nodes = len(sorted_nodes)
        for i in range(num_shards):
            node = sorted_nodes[i % num_nodes]
            devices = node.devices if node.devices else [DeviceInfo(device_type=DeviceType.CPU)]
            device = devices[i % len(devices)]
            placements.append(
                ShardPlacement(
                    shard_id=i,
                    shard_name=f"layer_{i}",
                    node_id=node.node_id,
                    device_id=device.device_id,
                    memory_required_bytes=memory_per_shard_bytes,
                    compute_weight=1.0 / num_shards,
                )
            )

    return PlacementPlan(
        model_name="model",
        num_shards=num_shards,
        shard_placements=placements,
        strategy="ring",
        total_memory_required=total_memory_needed,
    )


# ═══════════════════════════════════════════════
# 分布式拓扑管理器
# ═══════════════════════════════════════════════

class DistributedTopologyManager:
    """分布式拓扑管理器

    管理集群节点的注册、健康检查和分片放置决策。

    功能：
      - 节点注册/注销
      - 心跳维护与健康检查
      - 节点能力查询
      - 分片放置决策
      - 拓扑变更事件回调
    """

    def __init__(
        self,
        node_id: Optional[str] = None,
        heartbeat_timeout: float = 30.0,
    ):
        """
        Args:
            node_id: 本地节点 ID（不指定则自动生成）
            heartbeat_timeout: 心跳超时时间（秒）
        """
        if node_id is None:
            node_id = self._generate_node_id()

        self.local_node_id = node_id
        self.heartbeat_timeout = heartbeat_timeout
        self._nodes: Dict[str, NodeInfo] = {}
        self._on_node_join_callbacks: List = []
        self._on_node_leave_callbacks: List = []

    @staticmethod
    def _generate_node_id() -> str:
        """生成本地节点 ID"""
        import socket
        hostname = socket.gethostname()
        timestamp = str(time.time())
        raw = f"{hostname}-{timestamp}"
        return hashlib.md5(raw.encode()).hexdigest()[:12]

    # ─── 节点管理 ───

    def register_node(self, node: NodeInfo):
        """注册节点"""
        is_new = node.node_id not in self._nodes
        self._nodes[node.node_id] = node

        if is_new:
            self._fire_node_join(node)

    def unregister_node(self, node_id: str):
        """注销节点"""
        if node_id in self._nodes:
            node = self._nodes.pop(node_id)
            self._fire_node_leave(node)

    def get_node(self, node_id: str) -> Optional[NodeInfo]:
        """获取节点信息"""
        return self._nodes.get(node_id)

    def get_all_nodes(self) -> List[NodeInfo]:
        """获取所有节点"""
        return list(self._nodes.values())

    def get_alive_nodes(self) -> List[NodeInfo]:
        """获取所有存活节点"""
        return [n for n in self._nodes.values() if n.is_alive(self.heartbeat_timeout)]

    def update_node_heartbeat(self, node_id: str):
        """更新节点心跳"""
        node = self._nodes.get(node_id)
        if node:
            node.update_heartbeat()

    # ─── 节点查询 ───

    def get_nodes_by_device_type(self, device_type: DeviceType) -> List[NodeInfo]:
        """按设备类型筛选节点"""
        return [
            n for n in self.get_alive_nodes()
            if any(d.device_type == device_type for d in n.devices)
        ]

    def get_nodes_by_tag(self, key: str, value: str) -> List[NodeInfo]:
        """按标签筛选节点"""
        return [
            n for n in self.get_alive_nodes()
            if n.tags.get(key) == value
        ]

    def get_node_with_most_memory(self) -> Optional[NodeInfo]:
        """获取可用内存最多的节点"""
        alive = self.get_alive_nodes()
        if not alive:
            return None
        return max(alive, key=lambda n: n.available_memory_bytes)

    # ─── 分片放置 ───

    def plan_placement(
        self,
        num_shards: int,
        memory_per_shard_bytes: int,
        strategy: str = "ring",
        prefer_device_type: Optional[DeviceType] = None,
    ) -> PlacementPlan:
        """生成分片放置计划

        Args:
            num_shards: 分片数量
            memory_per_shard_bytes: 每个分片的内存需求
            strategy: 放置策略 (ring, dp, tp)
            prefer_device_type: 偏好的设备类型

        Returns:
            放置计划
        """
        nodes = self.get_alive_nodes()

        if prefer_device_type:
            typed_nodes = self.get_nodes_by_device_type(prefer_device_type)
            if typed_nodes:
                nodes = typed_nodes

        if strategy == "ring":
            return compute_ring_placement(
                num_shards=num_shards,
                nodes=nodes,
                memory_per_shard_bytes=memory_per_shard_bytes,
            )
        elif strategy == "dp":
            # 数据并行：所有节点复制完整模型
            return self._plan_dp_placement(num_shards, nodes, memory_per_shard_bytes)
        elif strategy == "tp":
            # 张量并行：一层内分片
            return self._plan_tp_placement(num_shards, nodes, memory_per_shard_bytes)
        else:
            raise ValueError(f"Unknown placement strategy: {strategy}")

    def _plan_dp_placement(
        self,
        num_shards: int,
        nodes: List[NodeInfo],
        memory_per_shard_bytes: int,
    ) -> PlacementPlan:
        """数据并行放置"""
        total_memory = num_shards * memory_per_shard_bytes
        eligible_nodes = [
            n for n in nodes
            if n.available_memory_bytes >= total_memory
        ]
        if not eligible_nodes:
            raise ValueError("No node has enough memory for full model replication")

        placements: List[ShardPlacement] = []
        for node in eligible_nodes:
            for i in range(num_shards):
                placements.append(
                    ShardPlacement(
                        shard_id=i,
                        shard_name=f"dp_{node.node_id}_layer_{i}",
                        node_id=node.node_id,
                        device_id=0,
                        memory_required_bytes=memory_per_shard_bytes,
                        compute_weight=1.0 / (num_shards * len(eligible_nodes)),
                    )
                )

        return PlacementPlan(
            model_name="model",
            num_shards=num_shards,
            shard_placements=placements,
            strategy="dp",
            total_memory_required=total_memory * len(eligible_nodes),
        )

    def _plan_tp_placement(
        self,
        num_shards: int,
        nodes: List[NodeInfo],
        memory_per_shard_bytes: int,
    ) -> PlacementPlan:
        """张量并行放置（单层内分片）"""
        # 简化版：与 ring 类似，但每层的分片放在同一组节点
        return compute_ring_placement(
            num_shards=num_shards,
            nodes=nodes,
            memory_per_shard_bytes=memory_per_shard_bytes,
        )

    # ─── 拓扑事件 ───

    def on_node_join(self, callback):
        """注册节点加入回调"""
        self._on_node_join_callbacks.append(callback)

    def on_node_leave(self, callback):
        """注册节点离开回调"""
        self._on_node_leave_callbacks.append(callback)

    def _fire_node_join(self, node: NodeInfo):
        for cb in self._on_node_join_callbacks:
            try:
                cb(node)
            except Exception as e:
                import logging
                logging.getLogger(__name__).debug("node join callback failed for %s: %s", node.id, e)

    def _fire_node_leave(self, node: NodeInfo):
        for cb in self._on_node_leave_callbacks:
            try:
                cb(node)
            except Exception as e:
                import logging
                logging.getLogger(__name__).debug("node leave callback failed for %s: %s", node.id, e)

    # ─── 状态输出 ───

    def get_cluster_summary(self) -> dict:
        """获取集群摘要信息"""
        alive = self.get_alive_nodes()
        offline = [n for n in self._nodes.values() if not n.is_alive(self.heartbeat_timeout)]

        total_memory = sum(n.total_memory_bytes for n in alive)
        available_memory = sum(n.available_memory_bytes for n in alive)
        total_compute = sum(n.total_compute_score for n in alive)

        device_counts: Dict[str, int] = {}
        for node in alive:
            for device in node.devices:
                key = device.device_type.value
                device_counts[key] = device_counts.get(key, 0) + 1

        return {
            "total_nodes": len(self._nodes),
            "alive_nodes": len(alive),
            "offline_nodes": len(offline),
            "total_memory_bytes": total_memory,
            "available_memory_bytes": available_memory,
            "total_compute_score": total_compute,
            "device_counts": device_counts,
            "local_node_id": self.local_node_id,
        }
