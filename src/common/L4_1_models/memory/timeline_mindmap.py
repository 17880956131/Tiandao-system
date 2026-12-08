# -*- coding: utf-8 -*-
"""时间戳思维导图组件 — TimelineMindmapComponent

定位（P441 补充）：记忆脑区缺失"时间轴检索/时间导航"能力。
HippocampusModule 只有 episodic buffer + semantic 检索，无法按时间戳回溯
（如"上周的暴雨场景"）。本组件为记忆脑区补充时间导航：
  - 时间戳节点：content + timestamp + importance + parent/children 关联
  - 时间导航：按时间范围 / 最近 N 条 / 时间点回溯（时间旅行）
  - 可训练嵌入投影：与全脑统一训练接轨（时间一致性对比损失）

约束：P373 五项接口；train_step 缺失输入零损失降级；纯结构操作不持锁。
"""

from __future__ import annotations

import logging
import time as _time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L1_0_definitions.trainer_types import TrainStepResult

logger = logging.getLogger("TimelineMindmapComponent")


@dataclass
class TimelineNode:
    """时间戳思维导图节点"""
    node_id: str
    content: str = ""
    timestamp: float = 0.0
    importance: float = 1.0
    parent_id: Optional[str] = None
    child_ids: List[str] = field(default_factory=list)
    link_ids: List[str] = field(default_factory=list)
    embedding: Optional[torch.Tensor] = None


class TimelineMindmapComponent(nn.Module):
    """时间戳思维导图（记忆脑区时间导航补充）

    结构：时间戳节点树（parent/children 层级 + link 横向关联）。
    训练：时间一致性对比损失——时间相近节点嵌入应接近，时间远离应分离。
    推理：add_node / navigate_to_time / get_range / get_recent。
    """

    def __init__(self, input_dim: int = 64, proj_dim: int = 64,
                 max_nodes: int = 1024, importance_decay: float = 0.01):
        super().__init__()
        self.input_dim = int(input_dim)
        self.proj_dim = int(proj_dim)
        self.max_nodes = int(max_nodes)
        self.importance_decay = float(importance_decay)
        self._nodes: Dict[str, TimelineNode] = {}
        self._order: List[str] = []
        self._input_proj = nn.Linear(input_dim, proj_dim)
        self._time_proj = nn.Linear(proj_dim, proj_dim)
        self._stats = {"node_count": 0, "navigation_count": 0,
                       "pruned_count": 0, "trained_steps": 0}

    # ── P373 五接口 ──
    def get_component_name(self) -> str:
        return "timeline_mindmap"

    def is_trainable(self) -> bool:
        return True

    def get_train_config(self):
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(
            name=self.get_component_name(), enabled=True,
            learning_rate=1e-4, weight_decay=1e-5, freeze=False,
            grad_clip=1.0, loss_weight=1.0,
        )

    def get_default_train_config(self):
        """[P441] 协议4方法契约：默认训练配置"""
        return self.get_train_config()

    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        emb = batch.get("memory_embeddings")
        ts = batch.get("memory_timestamps")
        if emb is None or ts is None or emb.numel() == 0 or ts.numel() == 0:
            dev = self._first_dev()
            return TrainStepResult(
                loss=torch.zeros(1, device=dev, requires_grad=True) * 0.0,
                metrics={"loss": 0.0, "skipped": "missing_timeline_input"})
        proj = self._input_proj(emb)
        n = proj.shape[0]
        if n < 2:
            dev = proj.device
            return TrainStepResult(
                loss=torch.zeros(1, device=dev, requires_grad=True) * 0.0,
                metrics={"loss": 0.0, "skipped": "single_node"})
        ts = ts.to(proj.device).float().reshape(-1)
        diff = torch.abs(ts[:, None] - ts[None, :])
        sim = F.cosine_similarity(proj[:, None, :], proj[None, :, :], dim=-1)
        # 时间相近样本对期望相似度高（时间差反比温度）
        temp = 1.0 / (diff + 1.0)
        target = temp / (temp.sum(dim=-1, keepdim=True) + 1e-8)
        loss = F.mse_loss(sim, target.detach())
        self._stats["trained_steps"] += 1
        return TrainStepResult(
            loss=loss,
            metrics={"loss": float(loss.detach()), "nodes": len(self._nodes)})

    def _first_dev(self):
        p = next(self.parameters(), None)
        return p.device if p is not None else torch.device("cpu")

    # ── 时间导航接口 ──
    def add_node(self, content: str, timestamp: Optional[float] = None,
                 parent_id: Optional[str] = None, importance: float = 1.0,
                 embedding: Optional[torch.Tensor] = None) -> str:
        """添加时间戳节点，返回 node_id"""
        if len(self._nodes) >= self.max_nodes:
            self._prune_low_importance()
        node_id = f"tn_{int(_time.time() * 1000)}_{len(self._nodes)}"
        ts = float(timestamp if timestamp is not None else _time.time())
        node = TimelineNode(node_id=node_id, content=content, timestamp=ts,
                            parent_id=parent_id, importance=float(importance))
        if embedding is not None:
            node.embedding = embedding.detach().cpu()
        if parent_id and parent_id in self._nodes:
            self._nodes[parent_id].child_ids.append(node_id)
        self._nodes[node_id] = node
        self._order.append(node_id)
        self._stats["node_count"] = len(self._nodes)
        return node_id

    def link_nodes(self, a_id: str, b_id: str) -> bool:
        """建立节点间横向关联"""
        if a_id not in self._nodes or b_id not in self._nodes:
            return False
        if b_id not in self._nodes[a_id].link_ids:
            self._nodes[a_id].link_ids.append(b_id)
        if a_id not in self._nodes[b_id].link_ids:
            self._nodes[b_id].link_ids.append(a_id)
        return True

    def navigate_to_time(self, timestamp: float,
                         tolerance: float = 1e-3) -> Optional[TimelineNode]:
        """时间点回溯：返回时间戳最接近的节点（时间旅行）"""
        if not self._nodes:
            return None
        target = float(timestamp)
        best = min(self._nodes.values(),
                   key=lambda nd: abs(nd.timestamp - target))
        if abs(best.timestamp - target) > float(tolerance):
            return None
        self._stats["navigation_count"] += 1
        return best

    def get_range(self, start_ts: float, end_ts: float) -> List[TimelineNode]:
        """按时间范围检索"""
        s, e = float(start_ts), float(end_ts)
        return [nd for nd in self._nodes.values() if s <= nd.timestamp <= e]

    def get_recent(self, count: int = 10) -> List[TimelineNode]:
        """最近 N 条（按时间倒序）"""
        n = max(1, int(count))
        return sorted(self._nodes.values(), key=lambda nd: nd.timestamp,
                      reverse=True)[:n]

    def get_node(self, node_id: str) -> Optional[TimelineNode]:
        return self._nodes.get(node_id)

    def node_count(self) -> int:
        return len(self._nodes)

    def serialize(self) -> Dict[str, Any]:
        """序列化（供记忆脑区持久化/恢复）"""
        return {
            "nodes": [
                {"node_id": nd.node_id, "content": nd.content[:200],
                 "timestamp": nd.timestamp, "importance": nd.importance,
                 "parent_id": nd.parent_id, "child_ids": nd.child_ids,
                 "link_ids": nd.link_ids}
                for nd in self._nodes.values()
            ],
            "stats": dict(self._stats),
        }

    def get_stats(self) -> Dict[str, Any]:
        return dict(self._stats)

    def _prune_low_importance(self) -> None:
        """修剪低重要性节点（最早插入 20% 中重要性最低者）"""
        if not self._order:
            return
        candidates = self._order[: max(1, len(self._order) // 5)]
        target = None
        min_imp = float("inf")
        for nid in candidates:
            nd = self._nodes.get(nid)
            if nd is not None and nd.importance < min_imp:
                min_imp = nd.importance
                target = nid
        if target is None:
            target = candidates[0]
        self._remove_node(target)

    def _remove_node(self, node_id: str) -> None:
        nd = self._nodes.pop(node_id, None)
        if nd is None:
            return
        self._order = [n for n in self._order if n != node_id]
        if nd.parent_id and nd.parent_id in self._nodes:
            self._nodes[nd.parent_id].child_ids = [
                c for c in self._nodes[nd.parent_id].child_ids
                if c != node_id]
        for other in self._nodes.values():
            other.link_ids = [lnk for lnk in other.link_ids
                              if lnk != node_id]
        self._stats["pruned_count"] += 1
        self._stats["node_count"] = len(self._nodes)
