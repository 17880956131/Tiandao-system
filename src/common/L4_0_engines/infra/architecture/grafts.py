# -*- coding: utf-8 -*-
"""
架构嫁接 — 大模型经典设计内化为天道认知引擎

三合一:
  CognitiveMoERouter    — 认知模块→MoE专家, 激活强度决定Top-k, 支持AoE自激+CoE迭代
  SparseActivationGate  — 硬件友好Top-k选择, 分数阈值+局部窗口, 认知模块激活裁剪
  TaskVectorOps         — 权重向量加减, 行为遗忘(task_vector减法), 基因融合(加权平均)

设计哲学:
  不是在重写现有的 mix_of_experts.py / sparse_attention.py,
  而是在"认知架构层"嫁接这些模式——
  让155个认知模块像MoE专家一样被路由,
  让注意力像硬件Top-k一样被裁剪,
  让权重切片像任务向量一样可加减。

关键不重复:
  - 已有 torch MoE (mix_of_experts.py)     → 本文件做的是"认知级路由", 不是网络级
  - 已有 sliding window (sparse_attention.py) → 本文件做的是"模块激活裁剪", 不是窗口
  - 已有 weight_snapshot_manager.py        → 本文件做的是"向量运算语义", 不是存储

用法:
  from common.L5_0_core.architecture_grafts import CognitiveMoERouter

  router = CognitiveMoERouter(module_activations={"kg": 0.9, "time": 0.3, ...})
  experts, weights = router.route(top_k=3)
  # → [("knowledge_graph", 0.40), ("cognitive_matrix", 0.30), ("source_layer", 0.18)]
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import time
import logging
import threading
from collections import deque, OrderedDict
from typing import Dict, Optional, Any, List, Tuple

import numpy as np

from ._types import RouteMode, ExpertSelection, TaskVector

logger = logging.getLogger('ArchitectureGrafts')


# ═══════════════════════════════════════════════════════════
# 1. CognitiveMoERouter — 认知模块→MoE专家路由
# ═══════════════════════════════════════════════════════════

class CognitiveMoERouter(BaseModule):
    """
    认知混合专家路由器 — 将155个认知模块视为MoE专家, 按激活强度路由

    三种模式:
      TOP_K    — 选激活最强的 k 个模块, softmax归一权重 (对应传统MoE)
      THRESHOLD — 激活 > τ 的模块全部参与, 权重=激活/Σ激活 (对应 AoE 自激活)
      CHAIN    — 专家链式迭代: 专家1输出→专家2输入→... (对应 Chain-of-Experts)

    关键创新: 路由基于"认知激活"而非"输入嵌入相似度"
      - 传统MoE: router = softmax(W_gate · input_embedding)
      - 认知MoE: router = softmax(concept_activation_vector)

    这意味着路由决策受认知矩阵状态(能量/注意力/熵)影响,
    而非单纯的数据驱动.
    """

    def __init__(
        self,
        module_registry: Optional[Dict[str, float]] = None,
        expert_capacity: float = 1.25,
        noise_epsilon: float = 0.01,
        load_balance_lambda: float = 0.01,
    ):
        self._activations: Dict[str, float] = module_registry or {}
        self._expert_capacity = expert_capacity
        self._noise_epsilon = noise_epsilon
        self._load_balance_lambda = load_balance_lambda
        self._usage_counts: Dict[str, int] = {}
        self._chain_cache: Dict[str, deque] = {}
        self._history: deque = deque(maxlen=200)
        self._lock = threading.RLock()

    # ── 激活注册 ──

    def set_activations(self, activations: Dict[str, float]):
        with self._lock:
            self._activations = dict(activations)

    def update_activation(self, module_name: str, activation: float):
        with self._lock:
            self._activations[module_name] = activation

    def get_activation(self, module_name: str) -> float:
        with self._lock:
            return self._activations.get(module_name, 0.0)

    # ── 路由 ──

    def route(
        self,
        top_k: int = 3,
        mode: RouteMode = RouteMode.TOP_K,
        threshold: float = 0.2,
        chain_order: Optional[List[str]] = None,
    ) -> Tuple[List[ExpertSelection], Dict[str, Any]]:
        with self._lock:
            if not self._activations:
                return [], {"mode": mode.value, "reason": "no_activations"}

            if mode == RouteMode.CHAIN and chain_order:
                selections, chain_meta = self._route_chain(chain_order, top_k)
                return selections, {"mode": mode.value, "chain_length": len(chain_order), **chain_meta}

            if mode == RouteMode.THRESHOLD:
                candidates = [
                    (name, act) for name, act in self._activations.items()
                    if act >= threshold
                ]
            elif mode == RouteMode.HYBRID:
                candidates = sorted(self._activations.items(), key=lambda x: x[1], reverse=True)[:top_k * 2]
                candidates = [(n, a) for n, a in candidates if a >= threshold]
            else:
                candidates = sorted(self._activations.items(), key=lambda x: x[1], reverse=True)[:top_k * 2]

            if not candidates:
                return [], {"mode": mode.value, "reason": "no_candidates"}

            noisy = [
                (name, act + np.random.randn() * self._noise_epsilon)
                for name, act in candidates
            ]
            noisy.sort(key=lambda x: x[1], reverse=True)

            selected = noisy[:top_k]
            acts = np.array([s[1] for s in selected], dtype=np.float64)
            exp_acts = np.exp(acts - acts.max())
            weights = exp_acts / exp_acts.sum()

            int(top_k * self._expert_capacity)
            load_penalties = {
                name: self._load_balance_lambda * (
                    self._usage_counts.get(name, 0) / max(sum(self._usage_counts.values()), 1)
                ) for name, _ in selected
            }

            results = []
            cum = 0.0
            for i, ((name, _), weight, (_, _)) in enumerate(zip(selected, weights, selected)):
                weight_adjusted = weight - load_penalties.get(name, 0) * 0.1
                weight_adjusted = max(0.0, weight_adjusted)
                cum += weight_adjusted
                self._usage_counts[name] = self._usage_counts.get(name, 0) + 1
                results.append(ExpertSelection(
                    expert_name=name, activation=self._activations.get(name, 0),
                    weight=weight_adjusted, cumulative=round(cum, 4),
                    is_primary=(i == 0),
                ))

            if cum > 0:
                for r in results:
                    r.weight = r.weight / cum

            self._history.append({
                "ts": time.time(), "mode": mode.value,
                "selected": [r.expert_name for r in results],
                "top_weight": results[0].weight if results else 0,
            })

            return results, {"mode": mode.value, "top_k": top_k}

    def _route_chain(
        self, chain_order: List[str], top_k: int
    ) -> Tuple[List[ExpertSelection], Dict[str, Any]]:
        results = []
        carry = 1.0
        for i, name in enumerate(chain_order):
            if name in self._activations:
                act = self._activations[name]
                weight = carry * act
                results.append(ExpertSelection(
                    expert_name=name, activation=act,
                    weight=weight, cumulative=sum(r.weight for r in results) + weight,
                    is_primary=(i == 0),
                ))
                carry = carry * (1.0 - max(0.05, act * 0.3))
            if len(results) >= top_k:
                break

        if results:
            total = sum(r.weight for r in results)
            if total > 0:
                for r in results:
                    r.weight = r.weight / total
        return results, {"mode": "chain", "chain_order": chain_order}

    def get_load_balance(self) -> Dict[str, float]:
        with self._lock:
            total = sum(self._usage_counts.values())
            if total == 0:
                return {}
            return {k: v / total for k, v in self._usage_counts.items()}

    def get_top_experts(self, n: int = 5) -> List[Tuple[str, float]]:
        with self._lock:
            return sorted(self._activations.items(), key=lambda x: x[1], reverse=True)[:n]

    def get_statistics(self) -> Dict[str, Any]:
        with self._lock:
            recent = list(self._history)[-20:]
            return {
                "registered_modules": len(self._activations),
                "top_activations": dict(self.get_top_experts(5)),
                "load_balance": self.get_load_balance(),
                "recent_top": [e.get("selected", [None])[0] for e in recent if e.get("selected")],
                "avg_top_weight": float(np.mean([e.get("top_weight", 0) for e in recent])) if recent else 0,
            }

    def reset_usage(self):
        with self._lock:
            self._usage_counts.clear()


# ═══════════════════════════════════════════════════════════
# 2. SparseActivationGate — 硬件友好Top-k激活裁剪
# ═══════════════════════════════════════════════════════════

class SparseActivationGate(BaseModule):
    """
    稀疏激活门 — 硬件友好的Top-k选择, 类似Spark Transformer的统计Top-k

    三种裁剪策略:
      HARD_TOP_K   — 只保留前k个最高激活, 其余归零 (最稀疏)
      THRESHOLD    — 保留激活 > τ 的所有模块 (AoE 自激活)
      MIXED        — 局部窗口(top_k) + 全局阈值(threshold)

    硬件特性考量:
      - 输出为稀疏向量(dict形式), 只存储非零激活
      - 适合神经形态芯片的事件驱动模式
      - 内存占用: O(active) 而非 O(all_modules)
    """

    def __init__(
        self,
        gate_type: str = "hard_top_k",
        top_k: int = 8,
        threshold: float = 0.15,
        warmup_steps: int = 10,
    ):
        self.gate_type = gate_type
        self.top_k = top_k
        self.threshold = threshold
        self.warmup_steps = warmup_steps
        self._step_count: int = 0
        self._activation_history: Dict[str, deque] = {}

    def gate(self, activations: Dict[str, float]) -> Tuple[Dict[str, float], Dict[str, Any]]:
        self._step_count += 1

        effective_k = min(
            self.top_k,
            max(2, int(self.top_k * min(1.0, self._step_count / self.warmup_steps))),
        )

        for name, act in activations.items():
            if name not in self._activation_history:
                self._activation_history[name] = deque(maxlen=20)
            self._activation_history[name].append(act)

        if self.gate_type == "hard_top_k":
            gated = self._hard_top_k(activations, effective_k)
        elif self.gate_type == "threshold":
            gated = self._threshold_gate(activations)
        else:
            gated = self._mixed_gate(activations, effective_k)

        return gated, {
            "gate_type": self.gate_type, "effective_k": effective_k,
            "input_count": len(activations), "output_count": len(gated),
            "sparsity": 1.0 - len(gated) / max(len(activations), 1),
            "step": self._step_count,
        }

    def _hard_top_k(self, activations: Dict[str, float], k: int) -> Dict[str, float]:
        sorted_items = sorted(activations.items(), key=lambda x: x[1], reverse=True)
        top = sorted_items[:k]
        total = sum(a for _, a in top)
        if total > 0:
            return OrderedDict((n, a / total) for n, a in top)
        return OrderedDict()

    def _threshold_gate(self, activations: Dict[str, float]) -> Dict[str, float]:
        adaptive_tau = self.threshold * max(
            0.5, 1.0 - self.threshold * min(self._step_count / 20.0, 1.0),
        )
        gated = {n: a for n, a in activations.items() if a >= adaptive_tau}
        total = sum(gated.values())
        if total > 0:
            return OrderedDict((n, a / total) for n, a in sorted(gated.items(), key=lambda x: x[1], reverse=True))
        return OrderedDict()

    def _mixed_gate(self, activations: Dict[str, float], k: int) -> Dict[str, float]:
        hard = self._hard_top_k(activations, k)
        thresholded = self._threshold_gate(activations)
        merged = dict(hard)
        for name, act in thresholded.items():
            if name not in merged:
                merged[name] = act * 0.5
        total = sum(merged.values())
        if total > 0:
            return OrderedDict((n, v / total) for n, v in sorted(merged.items(), key=lambda x: x[1], reverse=True))
        return OrderedDict()

    def get_activation_trend(self, module_name: str) -> List[float]:
        hist = self._activation_history.get(module_name, deque())
        return list(hist)

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "step": self._step_count,
            "gate_type": self.gate_type,
            "top_k": self.top_k,
            "threshold": self.threshold,
            "module_history_count": len(self._activation_history),
        }


# ═══════════════════════════════════════════════════════════
# 3. TaskVectorOps — 权重向量运算 (行为编辑+基因融合)
# ═══════════════════════════════════════════════════════════

class TaskVectorOps(BaseModule):
    """
    任务向量运算 — 权重空间视角下的行为操作

    三组核心操作 (参考 Task Vector / Model Soups / WISE 范式):
      ── 创建 ──
      create_task_vector(W_task, W_base) → TV = W_task - W_base
      create_from_snapshots(task_snap, base_snap) → TV

      ── 算术 ──
      add(TV_1, TV_2, α=0.5)        → 融合两个能力 (加权平均)
      subtract(W_current, TV_bad, λ) → 遗忘不良行为 (task_vector减法)
      scale(TV, factor)              → 调整能力强度

      ── 融合 ──
      gene_fusion(TVs, weights, base) → 基因融合 (MoE加权+EMA平滑)
      negate(TV)                      → 反转任务向量 (行为反转)

    应用场景:
      1. "遗忘"错误知识: W_new = W - 0.5 × TV_bad_apple
      2. "增强"中文:     W_new = W + 0.3 × TV_chinese_knowledge
      3. "基因融合":     W_new = 0.4·TV_kg + 0.3·TV_time + 0.3·TV_inference
      4. "渐进衰减":     W_new = 0.95·W + 0.05·(W - 0.1 × TV_negative)
    """

    def __init__(self, cache_max: int = 20):
        self._vectors: Dict[str, TaskVector] = {}
        self._cache_max = cache_max
        self._op_history: deque = deque(maxlen=100)

    # ── 创建 ──

    def create_task_vector(
        self, task_weights: Dict[str, np.ndarray],
        base_weights: Dict[str, np.ndarray],
        name: str = "", description: str = "",
    ) -> Optional[TaskVector]:
        flat_keys = set(task_weights.keys()) & set(base_weights.keys())
        if not flat_keys:
            return None

        all_deltas = []
        for key in sorted(flat_keys):
            delta = np.asarray(task_weights[key], dtype=np.float32) - np.asarray(base_weights[key], dtype=np.float32)
            all_deltas.append(delta.ravel())

        tv = TaskVector(
            name=name, vector=np.concatenate(all_deltas),
            description=description,
        )
        self._vectors[name or f"tv_{len(self._vectors)}"] = tv
        return tv

    def create_from_snapshot_pair(
        self, task_snapshot_id: str, base_snapshot_id: str,
        snap_mgr: Any, name: str = "",
    ) -> Optional[TaskVector]:
        try:
            task_w = snap_mgr.load_snapshot(task_snapshot_id)
            base_w = snap_mgr.load_snapshot(base_snapshot_id)
            if task_w and base_w:
                return self.create_task_vector(task_w, base_w, name)
        except Exception as e:
            logger.warning("create_from_snapshot_pair 执行失败: %s", e)
            logger.debug("TaskVector创建失败, 快照加载异常")
        return None

    # ── 算术 ──

    def add(self, tv_a: TaskVector, tv_b: TaskVector,
            alpha: float = 0.5, name: str = "") -> TaskVector:
        min_len = min(len(tv_a.vector), len(tv_b.vector))
        fused = alpha * tv_a.vector[:min_len] + (1.0 - alpha) * tv_b.vector[:min_len]
        return TaskVector(
            name=name or f"{tv_a.name}+{tv_b.name}", vector=fused.astype(np.float32),
        )

    def subtract(self, tv_keep: TaskVector, tv_remove: TaskVector,
                 lam: float = 0.5, name: str = "") -> TaskVector:
        """
        行为遗忘: W_new = W_current - λ × TV_bad
        lam=0.5→削弱50%的不良行为强度
        """
        min_len = min(len(tv_keep.vector), len(tv_remove.vector))
        result = tv_keep.vector[:min_len] - lam * tv_remove.vector[:min_len]
        return TaskVector(
            name=name or f"{tv_keep.name}-{tv_remove.name}", vector=result.astype(np.float32),
        )

    def scale(self, tv: TaskVector, factor: float, name: str = "") -> TaskVector:
        return TaskVector(
            name=name or f"{tv.name}×{factor:.1f}",
            vector=(tv.vector * factor).astype(np.float32),
        )

    def negate(self, tv: TaskVector) -> TaskVector:
        return TaskVector(
            name=f"¬{tv.name}", vector=(-tv.vector).astype(np.float32),
        )

    # ── 基因融合 ──

    def gene_fusion(
        self, task_vectors: List[TaskVector],
        weights: Optional[List[float]] = None,
        base_weights: Optional[np.ndarray] = None,
        ema_alpha: float = 0.9,
        name: str = "",
    ) -> TaskVector:
        if not task_vectors:
            raise ValueError("至少需要1个任务向量")

        if weights is None:
            weights = [1.0 / len(task_vectors)] * len(task_vectors)
        weights = np.array(weights, dtype=np.float64) / sum(weights)

        min_len = min(len(tv.vector) for tv in task_vectors)
        fused = np.zeros(min_len, dtype=np.float64)
        for tv, w in zip(task_vectors, weights):
            fused += w * tv.vector[:min_len].astype(np.float64)

        if base_weights is not None:
            base = base_weights[:min_len].astype(np.float64)
            fused = ema_alpha * base + (1 - ema_alpha) * fused

        self._op_history.append({
            "op": "gene_fusion", "n_vectors": len(task_vectors),
            "weights": weights.tolist(), "ts": time.time(),
        })

        return TaskVector(
            name=name or f"fusion_{len(task_vectors)}", vector=fused.astype(np.float32),
        )

    def progressive_decay(
        self, tv: TaskVector, target_tv: TaskVector,
        decay_rate: float = 0.95, steps: int = 1,
    ) -> TaskVector:
        min_len = min(len(tv.vector), len(target_tv.vector))
        result = tv.vector[:min_len].astype(np.float64).copy()
        for _ in range(steps):
            result = decay_rate * result + (1 - decay_rate) * target_tv.vector[:min_len].astype(np.float64)
        return TaskVector(
            name=f"{tv.name}→{target_tv.name}_d{decay_rate}", vector=result.astype(np.float32),
        )

    # ── 查询 ──

    def get_vector(self, name: str) -> Optional[TaskVector]:
        return self._vectors.get(name)

    def list_vectors(self) -> List[Dict[str, Any]]:
        return [
            {"name": k, "norm": round(v.norm, 2), "sparsity": round(v.sparsity, 3),
             "description": v.description, "created_at": v.created_at}
            for k, v in self._vectors.items()
        ]

    def similarity(self, tv_a: TaskVector, tv_b: TaskVector) -> float:
        a = tv_a.vector
        b = tv_b.vector
        min_len = min(len(a), len(b))
        return float(np.dot(a[:min_len], b[:min_len]) / (
            np.linalg.norm(a[:min_len]) * np.linalg.norm(b[:min_len]) + 1e-6
        ))

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "stored_vectors": len(self._vectors),
            "total_operations": len(self._op_history),
            "recent_operations": list(self._op_history)[-5:],
        }


# ═══════════════════════════════════════════════════════════
# 4. 一键入口
# ═══════════════════════════════════════════════════════════

def create_cognitive_routing_pipeline(
    module_activations: Dict[str, float],
    top_k: int = 3,
    threshold: float = 0.15,
) -> Tuple[CognitiveMoERouter, SparseActivationGate]:
    gate = SparseActivationGate(top_k=top_k, threshold=threshold)
    router = CognitiveMoERouter(module_registry=module_activations)
    return router, gate


__all__ = [
    "RouteMode", "ExpertSelection", "TaskVector",
    "CognitiveMoERouter", "SparseActivationGate", "TaskVectorOps",
    "create_cognitive_routing_pipeline",
]
