# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import List


class PartitionStrategy(Enum):
    HASH = "hash"
    RANGE = "range"
    REPLICATE = "replicate"


class NodeRole(Enum):
    MASTER = "master"
    WORKER = "worker"
    STORAGE = "storage"
    MIXED = "mixed"


@dataclass
class NodePartition:
    partition_id: str
    strategy: PartitionStrategy
    module_name: str
    node_range: str
    node_count: int
    cores_per_node: int
    ram_per_node_mb: int
    data_shard_key: str = ""
    expected_throughput: float = 0.0


@dataclass
class ClusterTopology:
    total_nodes: int
    total_cores: int
    total_ram_mb: int
    nodes_per_rack: int
    interconnect: str
    fs_type: str
    fs_mount_point: Path
    partitions: List[NodePartition] = field(default_factory=list)
