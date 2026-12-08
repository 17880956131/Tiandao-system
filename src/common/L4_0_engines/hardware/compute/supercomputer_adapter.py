# -*- coding: utf-8 -*-
"""
超级计算机适配器 — 分离架构→HPC分布式节点的硬件抽象层

三组件：
  NodePartitioner       — 认知管道→超算节点映射(哈希/范围/复制三种分区策略)
  SupercomputerAdapter  — 分布式FS桥接(Lustre/GPFS) + 拓扑感知 + SLURM/PBS
  SuperDeployOrchestrator — 一键部署到超算集群

设计原则：
  - 零侵入：不改动任何现有模块代码
  - 复用已有抽象：CrossDeviceBridge→指向分布式FS即完成对接
  - MPI友好：所有跨节点通信通过文件(JSON)，无需MPI/NCCL
  - 三个分区策略覆盖全部认知模块的并行需求

用法：
  from common.L4_0_engines.hardware.compute.supercomputer_adapter import SuperDeployOrchestrator

  sdo = SuperDeployOrchestrator()
  manifest = sdo.deploy()  # 自动检测→分片→生成SLURM脚本→启动
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import os
import hashlib
import logging
from pathlib import Path
from typing import Dict, Optional, Any, List

from ._types import PartitionStrategy, NodeRole, NodePartition, ClusterTopology

# [dynamic] from .tier import CrossDeviceBridge
from common.L2_0_tools.importer.dynamic import resolve, inject_locals, init
_logger = logging.getLogger(__name__)
inject_locals(globals(), "core.deployment_tier", "CrossDeviceBridge")

HAS_PSUTIL = False
try:
    import psutil
    HAS_PSUTIL = True
except ImportError as e:
    _logger.debug("supercomputer_adapter 执行失败: %s", e)


# ═══════════════════════════════════════════════════════════
# 1. NodePartitioner — 认知管道→超算节点映射
# ═══════════════════════════════════════════════════════════

class NodePartitioner(BaseModule):
    """
    节点分区器 — 将13个认知模块按三种策略映射到超算节点

    分区策略:
      HASH       — 知识图谱查询：按实体ID哈希→O(1)路由，负载均衡
      RANGE      — 时间坐标/特征切片：按时间范围分区，查询关联性强
      REPLICATE  — 反茧房/完整性自检：每节点独立副本，无状态同步
    """

    DEFAULT_PARTITIONS = [
        NodePartition("kg_shard",  PartitionStrategy.HASH,    "knowledge_graph",       "node[0-7]",     8,  4, 4096,  "entity_id"),
        NodePartition("src_layer", PartitionStrategy.HASH,    "kg_source_layer",       "node[0-7]",     8,  2, 2048,  "source_id"),
        NodePartition("time_rng",  PartitionStrategy.RANGE,   "time_coordinate_engine","node[8-11]",    4,  2, 2048,  "know_time"),
        NodePartition("feat_rng",  PartitionStrategy.RANGE,   "feature_slice",         "node[12-15]",   4,  2, 2048,  "timestamp"),
        NodePartition("conflict",  PartitionStrategy.REPLICATE,"kg_conflict_arbiter",  "node[16-19]",   4,  2, 2048),
        NodePartition("infer",     PartitionStrategy.REPLICATE,"kg_inference_chain",   "node[20-23]",   4,  4, 4096),
        NodePartition("bubble",    PartitionStrategy.REPLICATE,"anti_filter_bubble",   "node[24-27]",   4,  2, 4096),
        NodePartition("integrity", PartitionStrategy.REPLICATE,"integrity_checker",    "node[28-31]",   4,  1, 1024),
        NodePartition("cog_mat",   PartitionStrategy.REPLICATE,"cognitive_matrix",     "node[32-35]",   4,  2, 2048),
        NodePartition("composer",  PartitionStrategy.REPLICATE,"response_composer",    "node[36-43]",   8,  2, 4096),
        NodePartition("web_fetch", PartitionStrategy.REPLICATE,"real_web_fetcher",     "node[44-47]",   4,  1, 2048),
        NodePartition("learning",  PartitionStrategy.REPLICATE,"meta_learning",        "node[48-51]",   4,  2, 4096),
        NodePartition("llama",     PartitionStrategy.REPLICATE,"llama_cpp_engine",     "node[52-63]",  12,  4, 8192),
    ]

    def __init__(
        self,
        total_nodes: int = 64,
        cores_per_node: int = 4,
        ram_per_node_mb: int = 8192,
        fs_type: str = "lustre",
        fs_mount: str = "/lustre/tiandao",
        interconnect: str = "Infiniband",
    ):
        self.total_nodes = total_nodes
        self.cores_per_node = cores_per_node
        self.ram_per_node_mb = ram_per_node_mb
        self.fs_type = fs_type
        self.fs_mount = Path(fs_mount)
        self.interconnect = interconnect
        self.logger = logging.getLogger('NodePartitioner')

    def build_topology(self, enabled_modules: Optional[List[str]] = None) -> ClusterTopology:
        partitions = []
        if enabled_modules:
            part_map = {p.module_name: p for p in self.DEFAULT_PARTITIONS}
            partitions = [part_map[m] for m in enabled_modules if m in part_map]
        else:
            partitions = list(self.DEFAULT_PARTITIONS)

        used_nodes = max(
            (self._parse_node_count(p.node_range) for p in partitions),
            default=0,
        )
        nodes = max(self.total_nodes, used_nodes)

        total_cores = sum(p.node_count * p.cores_per_node for p in partitions)
        max_ram = max((p.ram_per_node_mb for p in partitions), default=self.ram_per_node_mb)

        return ClusterTopology(
            total_nodes=nodes,
            total_cores=total_cores,
            total_ram_mb=nodes * max_ram,
            nodes_per_rack=32,
            interconnect=self.interconnect,
            fs_type=self.fs_type,
            fs_mount_point=self.fs_mount,
            partitions=partitions,
        )

    def _parse_node_count(self, node_range: str) -> int:
        try:
            parts = node_range.replace("node[", "").replace("]", "").split("-")
            if len(parts) == 2:
                return int(parts[1]) - int(parts[0]) + 1
        except Exception as e:
            _logger.warning("_parse_node_count 执行失败: %s", e)
        return 0

    def route(self, shard_key: str, partition: NodePartition) -> int:
        if partition.strategy == PartitionStrategy.REPLICATE:
            return 0

        h = int(hashlib.md5(shard_key.encode()).hexdigest(), 16)
        if partition.strategy == PartitionStrategy.HASH:
            return h % partition.node_count

        return h % partition.node_count

    def get_node_list(self, partition: NodePartition) -> List[int]:
        offset = self._parse_node_range_start(partition.node_range)
        return list(range(offset, offset + partition.node_count))

    def _parse_node_range_start(self, node_range: str) -> int:
        try:
            return int(node_range.replace("node[", "").split("-")[0])
        except Exception as e:
            _logger.warning("_parse_node_range_start 执行失败: %s", e)
            return 0

    def get_statistics(self) -> Dict[str, Any]:
        topology = self.build_topology()
        return {
            "total_nodes": topology.total_nodes,
            "total_cores": topology.total_cores,
            "total_ram_gb": round(topology.total_ram_mb / 1024, 1),
            "interconnect": topology.interconnect,
            "fs": topology.fs_type,
            "fs_mount": str(topology.fs_mount_point),
            "partition_count": len(topology.partitions),
            "partitions": [
                {
                    "name": p.partition_id,
                    "strategy": p.strategy.value,
                    "module": p.module_name,
                    "nodes": p.node_count,
                }
                for p in topology.partitions
            ],
        }


# ═══════════════════════════════════════════════════════════
# 2. SupercomputerAdapter — 硬件抽象层
# ═══════════════════════════════════════════════════════════

class SupercomputerAdapter(BaseModule):
    """
    超算硬件抽象层 — 分布式FS桥接 + 拓扑感知 + SLURM/PBS作业生成

    三层封装:
      1. 文件系统桥接: CrossDeviceBridge.shared_dir → Lustre挂载点
      2. 作业调度器: 生成SLURM/PBS脚本 + 模块→节点绑定
      3. 容错与恢复: 每模块独立作业，单节点故障只影响一个模块

    不引入任何HPC特定依赖:
      - 通信: 复用 CrossDeviceBridge (JSON-over-file，Lustre天然支持)
      - 调度: 生成SLURM/PBS文本脚本（不调用，生成后用户自行sbatch）
      - 同步: 无需MPI/NCCL，文件锁足矣
    """

    def __init__(
        self,
        partitioner: Optional[NodePartitioner] = None,
        orchestrated_by: str = "slurm",
        fs_mount: str = "/lustre/tiandao",
    ):
        self.partitioner = partitioner or NodePartitioner()
        self.orchestrated_by = orchestrated_by
        self.fs_mount = Path(fs_mount)
        self._bridge: Optional[CrossDeviceBridge] = None
        self.logger = logging.getLogger('SupercomputerAdapter')

    def init_bridge(self) -> CrossDeviceBridge:
        bridge_dir = self.fs_mount / "bridge"
        bridge_dir.mkdir(parents=True, exist_ok=True)
        self._bridge = CrossDeviceBridge(
            mode="hpc", shared_dir=bridge_dir, timeout=120.0, poll_interval=0.05,
        )
        return self._bridge

    def get_bridge(self) -> Optional[CrossDeviceBridge]:
        return self._bridge

    def generate_slurm_script(
        self,
        job_name: str = "tiandao",
        output_dir: Optional[Path] = None,
        enable_modules: Optional[List[str]] = None,
        walltime: str = "24:00:00",
        partition: str = "compute",
        account: str = "tiandao",
    ) -> str:
        topology = self.partitioner.build_topology(enable_modules)
        output_dir = output_dir or Path.cwd() / "deployments/slurm"
        output_dir.mkdir(parents=True, exist_ok=True)

        lines = [
            "#!/bin/bash",
            f"#SBATCH --job-name={job_name}",
            f"#SBATCH --output={output_dir}/tiandao_%j.out",
            f"#SBATCH --error={output_dir}/tiandao_%j.err",
            f"#SBATCH --time={walltime}",
            f"#SBATCH --partition={partition}",
            f"#SBATCH --account={account}",
            f"#SBATCH --nodes={topology.total_nodes}",
            "#SBATCH --ntasks-per-node=1",
            f"#SBATCH --cpus-per-task={max(p.cores_per_node for p in topology.partitions)}",
            "",
            f"export TIANDAO_FS_MOUNT={self.fs_mount}",
            f"export TIANDAO_BRIDGE_DIR={self.fs_mount}/bridge",
            "export TIANDAO_TIER=cloud_super",
            "",
            "# 每节点加载自己的模块子集",
            "# 格式: node_id module1,module2,...",
            "",
        ]

        node_assignments: Dict[int, List[str]] = {}
        for part in topology.partitions:
            for node_id in self.partitioner.get_node_list(part):
                if node_id not in node_assignments:
                    node_assignments[node_id] = []
                node_assignments[node_id].append(part.module_name)

        for node_id in sorted(node_assignments.keys()):
            mods = ",".join(sorted(set(node_assignments[node_id])))
            lines.append(f"# NODE {node_id}: {mods}")

        lines.extend([
            "",
            "echo 'Tiandao HPC bootstrap...'",
            "srun --label python -m common.L5_0_core.deployment_tier --fs-mount $TIANDAO_FS_MOUNT",
            "",
            f"echo 'All {topology.total_nodes} nodes finished.'",
        ])

        script = "\n".join(lines)
        script_path = output_dir / f"tiandao_{job_name}.slurm"
        script_path.write_text(script)
        return script

    def generate_pbs_script(
        self,
        job_name: str = "tiandao",
        output_dir: Optional[Path] = None,
        enable_modules: Optional[List[str]] = None,
        walltime: str = "24:00:00",
        queue: str = "batch",
    ) -> str:
        topology = self.partitioner.build_topology(enable_modules)
        output_dir = output_dir or Path.cwd() / "deployments/pbs"
        output_dir.mkdir(parents=True, exist_ok=True)

        lines = [
            "#!/bin/bash",
            f"#PBS -N {job_name}",
            f"#PBS -o {output_dir}/tiandao.out",
            f"#PBS -e {output_dir}/tiandao.err",
            f"#PBS -l walltime={walltime}",
            f"#PBS -l select={topology.total_nodes}:ncpus={max(p.cores_per_node for p in topology.partitions)}",
            f"#PBS -q {queue}",
            "",
            f"export TIANDAO_FS_MOUNT={self.fs_mount}",
            f"export TIANDAO_BRIDGE_DIR={self.fs_mount}/bridge",
            "export TIANDAO_TIER=cloud_super",
            "",
            "echo 'Tiandao HPC (PBS)...'",
            f"mpiexec -n {topology.total_nodes} python -m common.L5_0_core.deployment_tier --fs-mount $TIANDAO_FS_MOUNT",
        ]

        script = "\n".join(lines)
        script_path = output_dir / f"tiandao_{job_name}.pbs"
        script_path.write_text(script)
        return script

    def health_check(self) -> Dict[str, Any]:
        issues = []
        warnings = []

        try:
            fs_usage = __import__('shutil').disk_usage(str(self.fs_mount))
            if fs_usage.free < 1024 * 1024 * 1024:
                warnings.append(f"FS剩余空间<1GB: {fs_usage.free // (1024**3)}GB")
        except Exception as e:
            _logger.warning("health_check 执行失败: %s", e)
            issues.append(f"无法访问分布式FS: {self.fs_mount}")

        bridge_dir = self.fs_mount / "bridge"
        if not bridge_dir.exists():
            try:
                bridge_dir.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                _logger.warning("health_check 执行失败: %s", e)
                issues.append("无法创建桥接目录")

        if self.orchestrated_by == "slurm":
            if "SLURM_JOB_ID" not in os.environ:
                warnings.append("SLURM环境变量未设置（可能在非调度器环境下测试）")
        elif self.orchestrated_by == "pbs":
            if "PBS_JOBID" not in os.environ:
                warnings.append("PBS环境变量未设置")

        return {
            "healthy": len(issues) == 0,
            "issues": issues,
            "warnings": warnings,
            "fs_mount": str(self.fs_mount),
            "orchestrator": self.orchestrated_by,
        }

    def get_statistics(self) -> Dict[str, Any]:
        partitioner_stats = self.partitioner.get_statistics()
        return {
            **partitioner_stats,
            "orchestrator": self.orchestrated_by,
            "bridge_ready": self._bridge is not None,
        }


# ═══════════════════════════════════════════════════════════
# 3. SuperDeployOrchestrator — 一键超算部署
# ═══════════════════════════════════════════════════════════

class SuperDeployOrchestrator(BaseModule):
    """
    (P37 审计：项目共61个Orchestrator类。SuperDeployOrchestrator是超算一键部署编排器，硬件自检→构建节点拓扑→初始化FS桥接→生成SLURM/PBS脚本。)

    超算一键部署编排器

    流程:
      1. 硬件自检 → 确认超算环境
      2. 构建节点拓扑 → 13模块→64节点映射
      3. 初始化分布式FS桥接 → CrossDeviceBridge → Lustre
      4. 生成SLURM/PBS作业脚本
      5. 可选：直接sbatch提交
    """

    def __init__(
        self,
        total_nodes: int = 64,
        orchestrated_by: str = "slurm",
        fs_mount: str = "/lustre/tiandao",
        auto_submit: bool = False,
    ):
        self.total_nodes = total_nodes
        self.orchestrated_by = orchestrated_by
        self.fs_mount = fs_mount
        self.auto_submit = auto_submit
        self.logger = logging.getLogger('SuperDeployOrchestrator')

        self.partitioner = NodePartitioner(
            total_nodes=total_nodes,
            fs_type="lustre" if "lustre" in fs_mount else "gpfs",
            fs_mount=fs_mount,
        )
        self.adapter = SupercomputerAdapter(
            partitioner=self.partitioner,
            orchestrated_by=orchestrated_by,
            fs_mount=fs_mount,
        )
        self._deployed = False

    def deploy(self, enable_modules: Optional[List[str]] = None) -> Dict[str, Any]:
        health = self.adapter.health_check()
        if not health["healthy"]:
            return {
                "status": "failed",
                "errors": health["issues"],
                "warnings": health["warnings"],
            }

        topology = self.partitioner.build_topology(enable_modules)

        self.adapter.init_bridge()

        if self.orchestrated_by == "slurm":
            script = self.adapter.generate_slurm_script(enable_modules=enable_modules)
        else:
            script = self.adapter.generate_pbs_script(enable_modules=enable_modules)

        self._deployed = True

        manifest = {
            "status": "deployed",
            "topology": {
                "total_nodes": topology.total_nodes,
                "total_cores": topology.total_cores,
                "total_ram_gb": round(topology.total_ram_mb / 1024, 1),
                "interconnect": topology.interconnect,
                "fs": topology.fs_type,
                "fs_mount": str(topology.fs_mount_point),
            },
            "partitions": [
                {
                    "id": p.partition_id,
                    "strategy": p.strategy.value,
                    "module": p.module_name,
                    "nodes": p.node_range,
                    "count": p.node_count,
                }
                for p in topology.partitions
            ],
            "script": str(script),
            "orchestrator": self.orchestrated_by,
            "warnings": health["warnings"],
        }

        self.logger.info(
            "超算部署就绪: %d节点/%d核, %s, 桥接=%s, 脚本=%s",
            topology.total_nodes, topology.total_cores,
            topology.interconnect,
            self.adapter._bridge is not None,
            script,
        )

        return manifest

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "adapter": self.adapter.get_statistics(),
            "deployed": self._deployed,
            "orchestrator": self.orchestrated_by,
            "fs_mount": self.fs_mount,
        }


def deploy_to_supercomputer(
    total_nodes: int = 64,
    orchestrated_by: str = "slurm",
    fs_mount: str = "/lustre/tiandao",
) -> Dict[str, Any]:
    """一键部署到超算"""
    sdo = SuperDeployOrchestrator(
        total_nodes=total_nodes,
        orchestrated_by=orchestrated_by,
        fs_mount=fs_mount,
    )
    return sdo.deploy()


__all__ = [
    "PartitionStrategy", "NodeRole", "NodePartition",
    "ClusterTopology", "NodePartitioner",
    "SupercomputerAdapter", "SuperDeployOrchestrator",
    "deploy_to_supercomputer",
]
