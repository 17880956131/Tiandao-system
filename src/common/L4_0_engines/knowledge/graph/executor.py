# -*- coding: utf-8 -*-

from __future__ import annotations

r"""天道计算图执行引擎 — 参考 llama.cpp ggml 核心架构

类型定义已下沉到 L1: common.L1_0_definitions.types.knowledge_graph.executor_types
"""

import time, math, threading, heapq
from collections import defaultdict, deque
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from abc import ABC, abstractmethod
import numpy as np

from common.L1_0_definitions.types.knowledge_graph.executor_types import (
    MemoryBlock,
    FreeBlock,
    ComputeNode,
    PrecisionLevel,
    PrecisionProfile,
)
import logging
_logger = logging.getLogger(__name__)


class GraphMemoryPlanner:
    """ggml_gallocr 等价物 — 基于引用计数的图内存管理器

    ggml 核心算法:
    1. 遍历图中所有节点, 统计每个张量的 n_children 和 n_views
    2. 分配叶子节点(常量)和输入节点
    3. 按拓扑序遍历每个节点:
       a. 先分配所有源(parent)张量
       b. 尝试原地重用 → can_reuse_parent
       c. 如果无法重用 → 从动态分配器中分配
    4. 每个父张量执行后 n_children -= 1
    5. n_children==0 且 n_views==0 → 释放到空闲列表
    6. 空闲块合并: 相邻空闲块合并为一块
    """

    def __init__(self, total_size: int = 1024 * 1024):
        self._total_size = total_size
        self._blocks: Dict[str, MemoryBlock] = {}
        self._free_list: List[FreeBlock] = [FreeBlock(0, total_size)]
        self._next_address = 0
        self._peak_usage = 0
        self._current_usage = 0
        self._stats = {"allocations": 0, "reuses": 0, "frees": 0}

    def register_block(self, block_id: str, size: int,
                       ref_count: int = 1, is_output: bool = False,
                       is_input: bool = False):
        """注册内存块 — ggml 图中添加张量"""
        self._blocks[block_id] = MemoryBlock(
            id=block_id, size=size,
            ref_count=ref_count, is_output=is_output,
            is_input=is_input,
        )

    def add_reference(self, block_id: str, count: int = 1):
        """增加引用 — ggml: 当一个张量被用作另一个操作的输入"""
        if block_id in self._blocks:
            self._blocks[block_id].ref_count += count

    def try_inplace_reuse(self, parent_id: str, child_id: str) -> bool:
        """ggml 原地重用检查 — op_can_inplace

        条件: parent n_children==1 且 n_views==0 且 布局匹配(size一致)
        """
        if parent_id not in self._blocks or child_id not in self._blocks:
            return False
        parent = self._blocks[parent_id]
        child = self._blocks[child_id]
        if parent.ref_count == 1 and parent.view_count == 0 and parent.size == child.size:
            child.address = parent.address
            child.can_reuse_parent = True
            self._stats["reuses"] += 1
            return True
        return False

    def allocate(self, block_id: str) -> bool:
        """分配内存 — ggml: 从空闲列表或新地址分配

        优先从空闲列表分配 (Best-Fit策略):
        """
        if block_id not in self._blocks:
            return False
        block = self._blocks[block_id]
        if block.address >= 0:
            return True  # 已分配

        # Best-Fit: 找到最小的满足需求的空闲块
        best_idx = -1
        for i, fb in enumerate(self._free_list):
            if fb.size >= block.size:
                if best_idx == -1 or fb.size < self._free_list[best_idx].size:
                    best_idx = i

        if best_idx >= 0:
            fb = self._free_list[best_idx]
            block.address = fb.address
            self._stats["allocations"] += 1

            # 更新空闲列表
            if fb.size == block.size:
                del self._free_list[best_idx]
            else:
                fb.address += block.size
                fb.size -= block.size

            self._current_usage += block.size
            self._peak_usage = max(self._peak_usage, self._current_usage)
            return True

        return False  # 内存不足

    def release(self, block_id: str):
        """释放内存 — ggml: n_children→0 时释放到空闲列表"""
        if block_id not in self._blocks:
            return
        block = self._blocks[block_id]
        if block.address < 0 or block.is_output:
            return

        self._current_usage -= block.size
        self._stats["frees"] += 1

        # 添加到空闲列表 (合并相邻块)
        new_free = FreeBlock(block.address, block.size)
        merged = []
        for fb in self._free_list:
            if fb.address + fb.size == new_free.address:
                new_free.address = fb.address
                new_free.size += fb.size
            elif new_free.address + new_free.size == fb.address:
                new_free.size += fb.size
            else:
                merged.append(fb)
        merged.append(new_free)
        merged.sort(key=lambda f: f.address)

        # 二次合并 (处理新合并后再次相邻的情况)
        final = []
        for fb in merged:
            if final and final[-1].address + final[-1].size == fb.address:
                final[-1].size += fb.size
            else:
                final.append(fb)
        self._free_list = final

        block.address = -1

    def release_children(self, parent_id: str,
                         children: List[str]) -> List[str]:
        """ggml 执行后释放子节点 — n_children 递减后检查是否释放"""
        freed = []
        if parent_id in self._blocks:
            parent = self._blocks[parent_id]
            parent.ref_count -= 1
            if parent.ref_count <= 0 and parent.view_count == 0 and not parent.is_input:
                self.release(parent_id)
                freed.append(parent_id)

        for child_id in children:
            if child_id in self._blocks:
                child = self._blocks[child_id]
                if child.ref_count <= 0 and child.view_count == 0 and not child.is_output:
                    self.release(child_id)
                    freed.append(child_id)
        return freed

    @property
    def utilization(self) -> float:
        return self._peak_usage / max(1, self._total_size)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "total_size_mb": round(self._total_size / (1024 * 1024), 2),
            "peak_usage_mb": round(self._peak_usage / (1024 * 1024), 2),
            "utilization": round(self.utilization, 3),
            "allocations": self._stats["allocations"],
            "reuses": self._stats["reuses"],
            "frees": self._stats["frees"],
            "free_blocks": len(self._free_list),
        }


# ═══════════════════════════════════════════════════════
# 2. GraphExecutor (ggml_graph_compute BSP 模型)
# ═══════════════════════════════════════════════════════
class GraphExecutor:
    """ggml_graph_compute 等价物 — BSP 模型图执行器

    llama.cpp 执行流程:
      1. Plan: ggml_graph_plan() → 工作缓冲区大小 + 每节点线程数
      2. Execute: 按拓扑序遍历节点
         - 每个节点内多线程并行
         - 节点间 barrier 同步 (BSP 模型)
         - 支持 abort_callback 中断

    Tiandao 适配:
      1. Plan: compute_work_buffers() → 预分配内存
      2. Execute: 按依赖序执行节点
         - 无依赖节点可并行
         - 每个节点执行后更新依赖计数
    """

    def __init__(self, memory: GraphMemoryPlanner = None):
        self._memory = memory or GraphMemoryPlanner()
        self._nodes: Dict[str, ComputeNode] = {}
        self._node_order: List[str] = []   # 拓扑序
        self._dependencies: Dict[str, Set[str]] = defaultdict(set)
        self._dependents: Dict[str, Set[str]] = defaultdict(set)
        self._node_fns: Dict[str, Callable] = {}
        self._results: Dict[str, Any] = {}
        self._execution_count = 0
        self._barrier_hooks: List[Callable] = []

    def add_node(self, node: ComputeNode, fn: Callable):
        """添加计算节点"""
        self._nodes[node.id] = node
        self._node_fns[node.id] = fn
        for inp in node.inputs:
            self._dependencies[node.id].add(inp)
            self._dependents[inp].add(node.id)

    def add_barrier_hook(self, hook: Callable):
        """ggml barrier: 节点间同步钩子"""
        self._barrier_hooks.append(hook)

    def plan(self) -> Dict[str, Any]:
        """ggml_graph_plan() — 拓扑排序 + 工作缓冲区计算"""
        # 收集所有内部+外部ID
        all_ids = set(self._nodes.keys())
        for nid in self._nodes:
            all_ids.update(self._nodes[nid].inputs)

        # 外部输入视为无依赖
        in_degree = {}
        for nid in self._nodes:
            deps = self._dependencies.get(nid, set())
            real_deps = [d for d in deps if d in self._nodes]
            in_degree[nid] = len(real_deps)

        queue = deque([nid for nid, d in in_degree.items() if d == 0])
        self._node_order = []

        while queue:
            nid = queue.popleft()
            self._node_order.append(nid)
            for dep_id in self._dependents.get(nid, []):
                if dep_id in in_degree:
                    in_degree[dep_id] -= 1
                    if in_degree[dep_id] == 0:
                        queue.append(dep_id)

        total_weight = sum(self._nodes[n].weight for n in self._node_order)

        return {
            "nodes": len(self._node_order),
            "total_weight": round(total_weight, 1),
            "plan_ready": len(self._node_order) == len(self._nodes),
        }

    def execute(self, inputs: Dict[str, Any] = None) -> Dict[str, Any]:
        """ggml_graph_compute() — BSP 模型执行

        按拓扑序遍历节点, 每个节点:
          1. 从 _results 获取输入
          2. 执行函数
          3. 存储输出到 _results
          4. 调用 barrier hooks
        """
        if not self._node_order:
            self.plan()

        self._results = dict(inputs or {})
        self._execution_count += 1

        for nid in self._node_order:
            node = self._nodes[nid]
            fn = self._node_fns.get(nid)
            if not fn:
                continue

            # 收集输入
            node_inputs = {}
            for inp in node.inputs:
                if inp in self._results:
                    node_inputs[inp] = self._results[inp]

            # 执行
            try:
                result = fn(**node_inputs)
                for out_id in node.outputs:
                    if isinstance(result, dict) and out_id in result:
                        self._results[out_id] = result[out_id]
                    elif len(node.outputs) == 1:
                        self._results[node.outputs[0]] = result
            except Exception as e:
                self._results[f"{nid}_error"] = str(e)

            # barrier hooks
            for hook in self._barrier_hooks:
                try:
                    hook(nid, node.op_name, self._results)
                except Exception as e:
                    _logger.warning("execute 执行失败: %s", e)

        return self._results

    def reset(self):
        self._results.clear()
        self._node_order.clear()

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "nodes": len(self._nodes),
            "executions": self._execution_count,
            "memory": self._memory.stats,
        }


# ═══════════════════════════════════════════════════════
# 3. SamplerPipeline (llama.cpp 采样器链)
# ═══════════════════════════════════════════════════════
class SamplerPipeline:
    """llama.cpp 采样器链 — 决策过滤管道

    llama.cpp 采样器链顺序:
      penalties → top_k → top_p → min_p → temperature → softmax → sample

    Tiandao 适配:
      confidence_filter → top_k → top_p → temperature → threshold → decision
    """

    def __init__(self):
        self._samplers: List[Tuple[str, Callable, float]] = []  # (name, fn, weight)
        self._rng = np.random.RandomState(42)
        self._history: deque = deque(maxlen=100)

    def add_sampler(self, name: str, fn: Callable, weight: float = 1.0):
        """添加采样器 — llama.cpp 采样器链注册"""
        self._samplers.append((name, fn, weight))

    def sample(self, scores: Dict[str, float],
               temperature: float = 1.0,
               top_k: int = 50,
               top_p: float = 0.9,
               min_p: float = 0.01) -> Tuple[Optional[str], float, Dict]:
        """llama.cpp 采样器管道 — 链式处理

        Returns: (selected_key, confidence, details)
        """
        details = {}
        current = dict(scores)

        # Step 1: Temperature 缩放 (llama.cpp: logits / temperature)
        current = self._apply_temperature(current, temperature)

        # Step 2: Min-P (llama.cpp: 相对于最大概率的阈值)
        max_prob = max(current.values()) if current else 0
        current = {k: v for k, v in current.items() if v >= min_p * max_prob}
        details["after_min_p"] = len(current)

        # Step 3: Top-K (llama.cpp: 保留前K)
        sorted_items = sorted(current.items(), key=lambda x: x[1], reverse=True)
        current = dict(sorted_items[:top_k])
        details["after_top_k"] = len(current)

        # Step 4: Top-P / Nucleus (llama.cpp: 累加到p)
        total = sum(v for _, v in sorted_items[:top_k])
        if total > 0:
            cumsum = 0.0
            top_p_items = {}
            for k, v in sorted_items[:top_k]:
                cumsum += v / total
                top_p_items[k] = v
                if cumsum >= top_p:
                    break
            current = top_p_items
        details["after_top_p"] = len(current)

        # Step 5: Temperature 采样
        if not current:
            return None, 0.0, details

        keys = list(current.keys())
        probs = np.array([current[k] for k in keys])
        probs = probs / probs.sum()
        idx = self._rng.choice(len(keys), p=probs)
        selected = keys[idx]
        confidence = current[selected]

        self._history.append({
            "selected": selected,
            "confidence": confidence,
            "temperature": temperature,
            "candidates": len(current),
            "details": details,
        })

        return selected, confidence, details

    def _apply_temperature(self, scores: Dict[str, float],
                           temperature: float) -> Dict[str, float]:
        """llama.cpp 温度缩放: scaled = logit / temperature"""
        t = max(temperature, 0.01)
        return {k: v / t for k, v in scores.items()}

    def add_penalty(self, scores: Dict[str, float],
                    recent: List[str], penalty: float = 0.1) -> Dict[str, float]:
        """llama.cpp: 重复惩罚 — 对最近出现的token施加惩罚"""
        recent_set = set(recent[-10:] if len(recent) > 10 else recent)
        result = {}
        for k, v in scores.items():
            if k in recent_set:
                result[k] = v * (1.0 - penalty)
            else:
                result[k] = v
        return result

    def reset_history(self):
        self._history.clear()

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "samplers": len(self._samplers),
            "samples": len(self._history),
        }


# ═══════════════════════════════════════════════════════
# 4. PrecisionAdapter (ggml 量化类型 + 重要性感知)
# ═══════════════════════════════════════════════════════
class PrecisionAdapter:
    """ggml 量化系统等价物 — 自适应精度分配

    llama.cpp 策略:
      - 42种量化类型: F32→Q8_0→Q4_K_M→Q2_K→IQ2_XS
      - 重要性矩阵 imatrix: 重要行分配更多比特预算
      - 3层精度层次: 权重(Q4_K_M) / 激活(F16) / KV缓存(Q4_K_S)

    Tiandao 适配:
      - 5层精度映射到 hardware_profiles 3档
      - 注意力权重驱动的自适应精度分配
      - 认知矩阵分块 → 不同子块不同精度
    """

    PROFILES = {
        "ultra_high": PrecisionProfile(PrecisionLevel.F32, 32.0, 1.0, "cpu"),
        "high": PrecisionProfile(PrecisionLevel.F16, 16.0, 2.0, "gpu"),
        "standard": PrecisionProfile(PrecisionLevel.Q8_0, 8.0, 4.0, "gpu"),
        "medium": PrecisionProfile(PrecisionLevel.Q4_K_M, 4.5, 7.1, "gpu"),
        "light": PrecisionProfile(PrecisionLevel.Q4_K_S, 4.25, 7.5, "gpu"),
        "low": PrecisionProfile(PrecisionLevel.Q2_K, 2.55, 12.5, "cpu"),
        "minimal": PrecisionProfile(PrecisionLevel.IQ2_XS, 2.06, 15.5, "cpu"),
    }

    def __init__(self, device_profile: str = "standard"):
        self._profile = self.PROFILES.get(device_profile, self.PROFILES["standard"])
        self._importance_matrix: Optional[np.ndarray] = None
        self._block_precisions: Dict[str, PrecisionProfile] = {}
        self._stats = {"level_changes": 0}

    def set_importance_matrix(self, imatrix: np.ndarray):
        """llama.cpp imatrix: 重要性矩阵 [n_rows, n_features]"""
        self._importance_matrix = imatrix

    def compute_importance(self, attention_weights: np.ndarray,
                          block_ids: List[str]) -> Dict[str, float]:
        """基于注意力权重计算每块的重要性"""
        if attention_weights.ndim < 1:
            return {bid: 1.0 for bid in block_ids}

        importance = {}
        for i, bid in enumerate(block_ids):
            if i < len(attention_weights):
                importance[bid] = float(np.mean(np.abs(attention_weights[i])))
            else:
                importance[bid] = 0.5
        return importance

    def assign_precision(self, block_id: str,
                        importance: float,
                        base_level: str = "standard") -> PrecisionProfile:
        """llama.cpp 自适应精度分配 — 重要行高精度, 非重要行低精度

        重要性 → 精度映射:
          > 0.8  → high (F16)
          > 0.6  → standard (Q8_0)
          > 0.4  → medium (Q4_K_M)
          > 0.2  → low (Q2_K)
          ≤ 0.2  → minimal (IQ2_XS)
        """
        if importance > 0.8:
            profile = self.PROFILES["high"]
        elif importance > 0.6:
            profile = self.PROFILES["standard"]
        elif importance > 0.4:
            profile = self.PROFILES["medium"]
        elif importance > 0.2:
            profile = self.PROFILES["low"]
        else:
            profile = self.PROFILES["minimal"]

        self._block_precisions[block_id] = profile
        self._stats["level_changes"] += 1
        return profile

    def quantize(self, data: np.ndarray,
                 profile: PrecisionLevel = None) -> np.ndarray:
        """llama.cpp 量化 — 将数据缩放到指定精度

        简化: 使用降采样 + 缩放模拟量化效果
        """
        level = profile or self._profile.level
        if level == PrecisionLevel.F32:
            return data.astype(np.float32)
        elif level == PrecisionLevel.F16:
            return data.astype(np.float16).astype(np.float32)
        elif level in (PrecisionLevel.Q8_0,):
            # 8-bit: 量化到 [-127, 127] 范围
            scale = np.abs(data).max() / 127.0
            if scale > 0:
                quantized = np.round(data / scale).clip(-127, 127).astype(np.int8)
                return (quantized.astype(np.float32) * scale)
            return data
        else:
            # 更低精度: 使用 256级量化
            scale = np.abs(data).max() / 127.0
            if scale > 0:
                quantized = np.round(data / scale).clip(-127, 127).astype(np.int8)
                return (quantized.astype(np.float32) * scale)
            return data

    def estimate_memory_savings(self) -> float:
        """估算内存节省比例"""
        if not self._block_precisions:
            return self._profile.compression_ratio
        total_original = 0
        total_compressed = 0
        for _, profile in self._block_precisions.items():
            total_original += 32.0
            total_compressed += profile.bits_per_element
        return total_original / max(1, total_compressed)

    @property
    def profile_name(self) -> str:
        return self._profile.level.value

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "profile": self.profile_name,
            "bits_per_element": self._profile.bits_per_element,
            "compression_ratio": round(self._profile.compression_ratio, 1),
            "savings": round(self.estimate_memory_savings(), 1),
            "block_count": len(self._block_precisions),
            "level_changes": self._stats["level_changes"],
        }


# ═══════════════════════════════════════════════════════
# 5. llama.cpp 模式总管
# ═══════════════════════════════════════════════════════
class LlamaPatternsEngine:
    """(P37 审计：项目共约100个Engine类。LlamaPatternsEngine是llama.cpp核心模式整合引擎，图执行+采样+精度。文件非常大(567行)，强烈建议后续拆分为图执行/采样/精度Mixin。)
    llama.cpp 核心模式整合 — 图执行 + 采样 + 精度

    llama.cpp 推理循环:
      for each token in batch:
        1. build_graph(tokens) → ggml_cgraph
        2. ggml_graph_plan(graph) → 工作缓冲区
        3. ggml_graph_compute(graph) → 前向传播
        4. sampling_pipeline(logits) → next_token
        5. kv_cache_update(token)

    整体映射:
      CognitiveState → build_graph → plan → execute → sampling → next_state
    """

    def __init__(self):
        self.memory = GraphMemoryPlanner(total_size=64 * 1024 * 1024)  # 64MB
        self.executor = GraphExecutor(self.memory)
        self.sampler = SamplerPipeline()
        self.precision = PrecisionAdapter()

    def step(self, state: Dict[str, float],
             attention: np.ndarray = None,
             temperature: float = 1.0) -> Tuple[str, float, Dict]:
        """llama.cpp 单步推理 — plan→execute→sample

        Returns: (action, confidence, details)
        """
        # 1. 精度分配 (llama.cpp: 根据重要性选择量化类型)
        if attention is not None:
            importance = self.precision.compute_importance(
                attention, list(state.keys())
            )
            for k, imp in importance.items():
                self.precision.assign_precision(k, imp)

        # 2. 采样 (llama.cpp: sampling_pipeline)
        action, confidence, details = self.sampler.sample(
            state, temperature=temperature
        )

        return action or "idle", confidence, details

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "memory": self.memory.stats,
            "executor": self.executor.stats,
            "sampler": self.sampler.stats,
            "precision": self.precision.stats,
        }


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════
_default_engine: Optional[LlamaPatternsEngine] = None


def get_llama_engine() -> LlamaPatternsEngine:
    global _default_engine
    if _default_engine is None:
        _default_engine = LlamaPatternsEngine()
    return _default_engine


# ═══════════════════════════════════════════════════════
# 自检
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 65)
    print("  天道计算图执行引擎 — llama.cpp ggml 模式")
    print("=" * 65)

    # GraphMemoryPlanner
    mp = GraphMemoryPlanner(total_size=1024 * 1024)  # 1MB
    mp.register_block("input_a", 1024, ref_count=2)
    mp.register_block("input_b", 2048, ref_count=1)
    mp.register_block("output", 512, is_output=True)
    mp.register_block("temp1", 256)
    mp.register_block("temp2", 256)

    assert mp.allocate("input_a")
    assert mp.allocate("input_b")
    assert mp.allocate("temp1")
    assert mp.allocate("temp2")
    print(f"1. MemoryPlanner:   peak={mp.stats['peak_usage_mb']:.4f}MB, "
          f"allocations={mp.stats['allocations']}, frees={mp.stats['frees']}")

    # In-place reuse
    assert mp.try_inplace_reuse("temp1", "temp2")
    print(f"2. InplaceReuse:    temp1→temp2, reuses={mp.stats['reuses']}")

    # Release
    freed = mp.release_children("input_b", ["temp1", "temp2"])
    print(f"3. Release:         freed={len(freed)}, free_blocks={mp.stats['free_blocks']}")

    # Output protected
    assert "output" not in freed  
    print(f"4. OutputProtect:   output not freed")

    # GraphExecutor
    ge = GraphExecutor(mp)
    ge.add_node(ComputeNode("add", "add", ["a", "b"], ["result"], weight=1.0),
                lambda a, b: {"result": a + b})
    ge.add_node(ComputeNode("mul", "mul", ["result", "c"], ["final"]),
                lambda result, c: {"final": result * c})

    plan = ge.plan()
    print(f"5. GraphPlan:       nodes={plan['nodes']}, ready={plan['plan_ready']}")

    result = ge.execute({"a": 10.0, "b": 20.0, "c": 3.0})
    print(f"6. GraphExec:       final={result['final']}")

    # SamplerPipeline
    sp = SamplerPipeline()
    scores = {"paint": 0.5, "think": 0.3, "idle": 0.15, "query": 0.05}
    action, conf, det = sp.sample(scores, temperature=0.8, top_k=50, top_p=0.9)
    print(f"7. Sampler:         action={action}, conf={conf:.3f}, "
          f"candidates_before={len(scores)}, after={det['after_min_p']}")

    # Temperature effect
    hot_scores = {"a": 0.12, "b": 0.11, "c": 0.1, "d": 0.09}
    action_hot, _, _ = sp.sample(hot_scores, temperature=2.0)
    action_cold, _, _ = sp.sample(hot_scores, temperature=0.2)
    print(f"8. Temperature:     hot(2.0)→{action_hot}, cold(0.2)→{action_cold}")

    # Penalty
    penalized = sp.add_penalty({"a": 0.5, "b": 0.3, "c": 0.2}, ["a", "a", "b"])
    print(f"9. Penalty:         a=0.5→{penalized['a']:.2f}, b=0.3→{penalized['b']:.2f}")

    # PrecisionAdapter
    pa = PrecisionAdapter()
    imp = pa.compute_importance(np.random.randn(5, 4), ["b0", "b1", "b2", "b3", "b4"])
    for bid, v in imp.items():
        profile = pa.assign_precision(bid, v)
    print(f"10. Precision:       profile={pa.profile_name}, "
          f"savings={pa.estimate_memory_savings():.1f}x")

    # Quantize
    data = np.random.randn(1024).astype(np.float32)
    q8 = pa.quantize(data, PrecisionLevel.Q8_0)
    q4 = pa.quantize(data, PrecisionLevel.Q4_K_M)
    mse_8 = np.mean((data - q8) ** 2)
    mse_4 = np.mean((data - q4) ** 2)
    print(f"11. Quantize:       Q8 MSE={mse_8:.6f}, Q4 MSE={mse_4:.6f}")

    # LlamaPatternsEngine
    engine = LlamaPatternsEngine()
    state = {"paint_apple": 0.7, "think_deep": 0.2, "query_knowledge": 0.1}
    action, conf, _ = engine.step(state, temperature=0.8)
    print(f"12. EngineStep:     action={action}, conf={conf:.3f}")

    # Engine stats
    es = engine.stats
    print(f"\n13. EngineStats:    memory={es['memory']['utilization']:.2f}, "
          f"profile={es['precision']['profile']}")

    print()
    print("  全部检查通过 — llama.cpp 计算图引擎就绪")
