# -*- coding: utf-8 -*-
"""权重来源追溯系统 - Weight Provenance

追踪天道系统中每个权重的继承链条，记录:
  - 种子模型来源（原始 GGUF/SafeTensors 文件）
  - 父子关系（从哪个权重演化而来）
  - 变更历史（何时、通过什么方式修改）
  - 许可证继承（原始许可 → 衍生作品）

核心概念:
  ProvenanceNode: 单个权重的来源节点
  ProvenanceChain: 从种子到当前的完整继承链
  ProvenanceTracker: 追踪和管理所有权重来源

使用方式:
  tracker = ProvenanceTracker()
  tracker.register_seed("qwen-7b-seed", source_model="Qwen2.5-7B",
                         license_info={"type": "Apache-2.0"})
  tracker.derive("v1_iter_100", parent_id="qwen-7b-seed",
                 method="ppo_training", steps=100)
  tracker.derive("v1_iter_200", parent_id="v1_iter_100",
                 method="ppo_training", steps=100)
  chain = tracker.get_chain("v1_iter_200")
"""

from __future__ import annotations

import json
import os
import time
import hashlib
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from common.L2_0_tools.tools_core.tool_base import ToolBase


import logging
_logger = logging.getLogger(__name__)
class DerivationMethod(Enum):
    """衍生方法"""
    SEED_IMPORT = "seed_import"
    STDP_UPDATE = "stdp_update"
    PPO_TRAINING = "ppo_training"
    A2C_TRAINING = "a2c_training"
    DISTILLATION = "distillation"
    EVOLUTION_MUTATION = "evolution_mutation"
    GENETIC_CROSSOVER = "genetic_crossover"
    MANUAL_EDIT = "manual_edit"
    ARCHITECTURE_GRAFT = "architecture_graft"
    SELF_IMPROVE = "self_improve"
    UNKNOWN = "unknown"


@dataclass
class ProvenanceNode:
    """权重来源节点"""
    node_id: str
    parent_id: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    derivation_method: DerivationMethod = DerivationMethod.UNKNOWN
    generation: int = 0

    source_model: str = ""
    license_type: str = ""
    license_url: str = ""
    attribution: str = ""

    weight_hash: str = ""
    weight_shape: Optional[List[int]] = None
    weight_count: int = 0
    parameter_delta_norm: float = 0.0

    training_steps: int = 0
    total_reward: float = 0.0
    environment: str = ""

    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "parent_id": self.parent_id,
            "created_at": self.created_at,
            "derivation_method": self.derivation_method.value,
            "generation": self.generation,
            "source_model": self.source_model,
            "license_type": self.license_type,
            "license_url": self.license_url,
            "attribution": self.attribution,
            "weight_hash": self.weight_hash,
            "weight_shape": self.weight_shape,
            "weight_count": self.weight_count,
            "parameter_delta_norm": self.parameter_delta_norm,
            "training_steps": self.training_steps,
            "total_reward": self.total_reward,
            "environment": self.environment,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProvenanceNode":
        method_str = data.get("derivation_method", "unknown")
        try:
            method = DerivationMethod(method_str)
        except ValueError:
            method = DerivationMethod.UNKNOWN
        return cls(
            node_id=data["node_id"],
            parent_id=data.get("parent_id"),
            created_at=data.get("created_at", 0.0),
            derivation_method=method,
            generation=data.get("generation", 0),
            source_model=data.get("source_model", ""),
            license_type=data.get("license_type", ""),
            license_url=data.get("license_url", ""),
            attribution=data.get("attribution", ""),
            weight_hash=data.get("weight_hash", ""),
            weight_shape=data.get("weight_shape"),
            weight_count=data.get("weight_count", 0),
            parameter_delta_norm=data.get("parameter_delta_norm", 0.0),
            training_steps=data.get("training_steps", 0),
            total_reward=data.get("total_reward", 0.0),
            environment=data.get("environment", ""),
            metadata=data.get("metadata", {}),
        )


@dataclass
class ProvenanceChain:
    """完整来源链"""
    root_node: ProvenanceNode
    all_nodes: List[ProvenanceNode] = field(default_factory=list)
    chain_length: int = 0
    total_training_steps: int = 0
    seed_models: List[ProvenanceNode] = field(default_factory=list)
    leaf_node: Optional[ProvenanceNode] = None

    def summary(self) -> str:
        parts = [f"权重来源链 (长度={self.chain_length})"]
        if self.seed_models:
            parts.append(f"种子模型: {', '.join([s.source_model for s in self.seed_models])}")
        if self.root_node:
            parts.append(f"根节点: {self.root_node.node_id}")
        if self.leaf_node:
            parts.append(f"当前节点: {self.leaf_node.node_id}")
        parts.append(f"总训练步数: {self.total_training_steps}")
        return " | ".join(parts)

    def attribution_lineage(self) -> List[Tuple[str, str]]:
        """返回归属声明列表 [(模型名, 许可证), ...]"""
        seen = set()
        lineage = []
        for node in self.all_nodes:
            if node.source_model and node.source_model not in seen:
                seen.add(node.source_model)
                lineage.append((node.source_model,
                               node.license_type or node.attribution or ""))
        return lineage


class ProvenanceTracker(ToolBase):
    """权重来源追踪器"""

    def __init__(self, storage_dir: str = ""):
        super().__init__()
        self._nodes: Dict[str, ProvenanceNode] = {}
        self._children: Dict[str, List[str]] = {}

        if not storage_dir:
            base = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))))
            storage_dir = os.path.join(base, "data", "provenance")
        self._storage_dir = os.path.abspath(storage_dir)
        os.makedirs(self._storage_dir, exist_ok=True)
        self._db_path = os.path.join(self._storage_dir, "provenance_db.json")
        self._load()

    def _load(self):
        try:
            if os.path.exists(self._db_path):
                with open(self._db_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for raw in data.get("nodes", []):
                    node = ProvenanceNode.from_dict(raw)
                    self._nodes[node.node_id] = node
                    if node.parent_id:
                        if node.parent_id not in self._children:
                            self._children[node.parent_id] = []
                        self._children[node.parent_id].append(node.node_id)
        except (json.JSONDecodeError, IOError) as e:
            _logger.warning("_load 操作失败: %s", e)

    def _save(self):
        data = {
            "nodes": [n.to_dict() for n in self._nodes.values()],
            "updated_at": time.time(),
        }
        try:
            with open(self._db_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        except IOError as e:
            _logger.debug("_save 操作失败: %s", e)

    def _compute_weight_hash(self, weights: Dict[str, np.ndarray]) -> str:
        h = hashlib.sha256()
        for name in sorted(weights.keys()):
            h.update(name.encode())
            w = np.asarray(weights[name])
            h.update(w.tobytes())
        return h.hexdigest()[:16]

    def _compute_delta_norm(self, parent_weights: Dict[str, np.ndarray],
                             child_weights: Dict[str, np.ndarray]) -> float:
        total = 0.0
        count = 0
        common = set(parent_weights.keys()) & set(child_weights.keys())
        for key in common:
            pw = np.asarray(parent_weights[key]).flatten()
            cw = np.asarray(child_weights[key]).flatten()
            if pw.shape == cw.shape:
                total += float(np.sum((cw - pw) ** 2))
                count += pw.shape[0]
        if count == 0:
            return 0.0
        return float(np.sqrt(total / count))

    def register_seed(self, node_id: str, source_model: str = "",
                      license_type: str = "", license_url: str = "",
                      attribution: str = "", weights: Optional[Dict[str, np.ndarray]] = None,
                      metadata: Optional[Dict[str, Any]] = None) -> ProvenanceNode:
        """注册种子模型权重节点

        Args:
            node_id: 节点唯一 ID
            source_model: 原始模型名称
            license_type: 许可证类型
            license_url: 许可证 URL
            attribution: 原始归属
            weights: 权重字典（用于计算哈希）
            metadata: 额外元数据

        Returns:
            创建的 ProvenanceNode
        """
        node = ProvenanceNode(
            node_id=node_id,
            parent_id=None,
            derivation_method=DerivationMethod.SEED_IMPORT,
            generation=0,
            source_model=source_model,
            license_type=license_type,
            license_url=license_url,
            attribution=attribution,
            metadata=metadata or {},
        )

        if weights:
            node.weight_hash = self._compute_weight_hash(weights)
            sample_key = next(iter(weights.keys()))
            node.weight_shape = list(np.asarray(weights[sample_key]).shape)
            node.weight_count = len(weights)

        self._nodes[node_id] = node
        self._children.setdefault(node_id, [])
        self._save()
        return node

    def derive(self, node_id: str, parent_id: str,
               derivation_method: DerivationMethod = DerivationMethod.UNKNOWN,
               weights: Optional[Dict[str, np.ndarray]] = None,
               parent_weights: Optional[Dict[str, np.ndarray]] = None,
               training_steps: int = 0, total_reward: float = 0.0,
               environment: str = "", metadata: Optional[Dict[str, Any]] = None
               ) -> ProvenanceNode:
        """记录从父节点派生的新权重节点

        Args:
            node_id: 新节点 ID
            parent_id: 父节点 ID
            derivation_method: 衍生方法
            weights: 新权重的字典
            parent_weights: 父节点权重的字典（用于计算 delta）
            training_steps: 训练步数
            total_reward: 累计奖励
            environment: 训练环境描述
            metadata: 额外元数据

        Returns:
            创建的 ProvenanceNode
        """
        if parent_id not in self._nodes:
            raise ValueError(f"父节点 {parent_id} 不存在")

        parent = self._nodes[parent_id]
        generation = parent.generation + 1

        delta_norm = 0.0
        if weights and parent_weights:
            delta_norm = self._compute_delta_norm(parent_weights, weights)

        weight_hash = ""
        weight_shape = None
        weight_count = 0
        if weights:
            weight_hash = self._compute_weight_hash(weights)
            sample_key = next(iter(weights.keys()))
            weight_shape = list(np.asarray(weights[sample_key]).shape)
            weight_count = len(weights)

        node = ProvenanceNode(
            node_id=node_id,
            parent_id=parent_id,
            derivation_method=derivation_method,
            generation=generation,
            source_model=parent.source_model,
            license_type=parent.license_type,
            license_url=parent.license_url,
            attribution=parent.attribution,
            weight_hash=weight_hash,
            weight_shape=weight_shape,
            weight_count=weight_count,
            parameter_delta_norm=delta_norm,
            training_steps=training_steps,
            total_reward=total_reward,
            environment=environment,
            metadata=metadata or {},
        )

        self._nodes[node_id] = node
        if parent_id not in self._children:
            self._children[parent_id] = []
        self._children[parent_id].append(node_id)
        self._children.setdefault(node_id, [])
        self._save()
        return node

    def get_node(self, node_id: str) -> Optional[ProvenanceNode]:
        return self._nodes.get(node_id)

    def get_parent(self, node_id: str) -> Optional[ProvenanceNode]:
        node = self._nodes.get(node_id)
        if node and node.parent_id:
            return self._nodes.get(node.parent_id)
        return None

    def get_children(self, node_id: str) -> List[ProvenanceNode]:
        child_ids = self._children.get(node_id, [])
        return [self._nodes[cid] for cid in child_ids if cid in self._nodes]

    def get_ancestors(self, node_id: str) -> List[ProvenanceNode]:
        """获取所有祖先节点（从种子到当前）"""
        ancestors = []
        current = self._nodes.get(node_id)
        while current:
            ancestors.append(current)
            if current.parent_id:
                current = self._nodes.get(current.parent_id)
            else:
                break
        ancestors.reverse()
        return ancestors

    def get_descendants(self, node_id: str) -> List[ProvenanceNode]:
        """获取所有后代节点"""
        descendants = []
        queue = [node_id]
        while queue:
            cid = queue.pop(0)
            for child_id in self._children.get(cid, []):
                if child_id in self._nodes:
                    descendants.append(self._nodes[child_id])
                    queue.append(child_id)
        return descendants

    def get_chain(self, node_id: str) -> Optional[ProvenanceChain]:
        """获取从种子到当前节点的完整继承链"""
        ancestors = self.get_ancestors(node_id)
        if not ancestors:
            return None

        seed_models = [n for n in ancestors
                       if n.derivation_method == DerivationMethod.SEED_IMPORT]
        total_steps = sum(n.training_steps for n in ancestors)

        return ProvenanceChain(
            root_node=ancestors[0],
            all_nodes=ancestors,
            chain_length=len(ancestors),
            total_training_steps=total_steps,
            seed_models=seed_models,
            leaf_node=ancestors[-1] if ancestors else None,
        )

    def get_seed(self, node_id: str) -> Optional[ProvenanceNode]:
        """找到根种子节点"""
        current = self._nodes.get(node_id)
        while current and current.parent_id:
            parent = self._nodes.get(current.parent_id)
            if parent is None:
                break
            current = parent
        return current

    def generate_provenance_report(self, node_id: str) -> str:
        """生成可读的来源追溯报告"""
        chain = self.get_chain(node_id)
        if chain is None:
            return f"节点 {node_id} 无追溯记录"

        lines = [
            f"{'=' * 60}",
            f"  权重来源追溯报告",
            f"{'=' * 60}",
            f"",
            f"目标节点: {node_id}",
            f"继承链长度: {chain.chain_length} 代",
            f"总训练步数: {chain.total_training_steps}",
            f"",
            f"{'=' * 60}",
            f"  种子模型信息",
            f"{'=' * 60}",
        ]

        for seed in chain.seed_models:
            lines.append(f"  模型: {seed.source_model}")
            lines.append(f"  许可证: {seed.license_type}")
            lines.append(f"  归属: {seed.attribution}")
            lines.append(f"  导入时间: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(seed.created_at))}")
            lines.append("")

        lines.extend([
            f"{'=' * 60}",
            f"  演化历史",
            f"{'=' * 60}",
        ])

        for i, node in enumerate(chain.all_nodes):
            dt = time.strftime('%Y-%m-%d %H:%M', time.localtime(node.created_at))
            method_name = node.derivation_method.value
            lines.append(f"  Gen {node.generation}: [{dt}] {node.node_id}")
            lines.append(f"    方法: {method_name}")
            if node.training_steps > 0:
                lines.append(f"    训练步数: {node.training_steps}")
            if node.total_reward != 0:
                lines.append(f"    累计奖励: {node.total_reward:.4f}")
            if node.parameter_delta_norm > 0:
                lines.append(f"    参数变化: {node.parameter_delta_norm:.6f}")
            lines.append("")

        lines.extend([
            f"{'=' * 60}",
            f"  合规声明",
            f"{'=' * 60}",
        ])

        lineage = chain.attribution_lineage()
        for model_name, lic in lineage:
            lines.append(f"  - 基于 {model_name} ({lic})")

        lines.append("")
        lines.append("  此演化产物遵守所有原始种子模型的许可证条款。")
        lines.append(f"{'=' * 60}")

        return "\n".join(lines)

    def save_report_to_file(self, node_id: str,
                            output_path: str = "") -> str:
        report = self.generate_provenance_report(node_id)
        if not output_path:
            output_path = os.path.join(
                self._storage_dir, f"provenance_{node_id}.txt")
        try:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(report)
        except IOError as e:
            _logger.debug("save_report_to_file 操作失败: %s", e)
        return output_path

    def find_root_seeds(self) -> List[ProvenanceNode]:
        """找到所有种子节点（无父节点）"""
        return [n for n in self._nodes.values() if n.parent_id is None]

    def get_stats(self) -> Dict[str, Any]:
        seeds = len(self.find_root_seeds())
        max_gen = max((n.generation for n in self._nodes.values()), default=0)
        return {
            "total_nodes": len(self._nodes),
            "seed_models": seeds,
            "max_generation": max_gen,
            "storage_dir": self._storage_dir,
        }
