# -*- coding: utf-8 -*-
"""动态网络拓扑 — STDP驱动的连接重布线 + 突触生灭

大脑式特性:
  1. 突触可塑性 (STDP): 前后脉冲时间差 → ±ΔW
     前→后=增强(LTP)  后→前=抑制(LTD)

  2. 突触生灭 (Synaptic Birth/Death):
     - 出生: 两神经元经常共同活跃但未连接 → 创建新连接
     - 死亡: 连接权重趋近0且持续N步 → 删除连接

  3. 小世界拓扑:
     - 初始: 局部连接 + 少量长程连接
     - 演化: STDP 强化有效通路 + 修剪无效通路
     - 结果: 高效的小世界图 (高聚类系数 + 短路径)

  4. 拓扑重排:
     - 每 N 步检测: 活跃集群 → 内部增强 → 集群间建立桥梁
     - 拓扑记忆: 已删除的连接位置记录, 避免"弹跳"重建

用法:
  topo = DynamicTopology(n_neurons=256, max_connections=1024)
  topo.update(pre_spikes, post_spikes, dt)
  topo.maybe_rewire()     # 每100步调用 → 拓扑演化
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

# [P371 2026-09-30] 状态：deprecated（numpy 研究原型，保留用于回退/参考）
# 液态突触可训练推理请走 torch 版：LiquidNeuronPopulationTorch（同目录 neuron.py，P213-SIOF 可增长）
import numpy as np

logger = logging.getLogger("Topology")

STDP_TAU_PRE = 20.0
STDP_TAU_POST = 20.0
STDP_A_PLUS = 0.01
STDP_A_MINUS = 0.012
MAX_WEIGHT = 3.0
MIN_WEIGHT = -3.0


class DynamicTopology(BaseModule):
    """STDP驱动的动态连接拓扑

    每个神经元的连接不是固定的——根据活动模式自动增减:
      高频共活跃 → 增强连接权重
      低频或无互动 → 衰减连接 → 最终删除
      未连接但常常共活跃 → 建立新连接

    类似大脑发育:
      婴儿期: 大量突触形成 (出生率高)
      青春期: 突触修剪 (删除率高)
      成年期: 稳定小世界图 (生灭平衡)
    """

    def __init__(self, n_neurons: int = 256,
                  max_connections: int = 4096,
                  birth_threshold: float = 0.3,
                  death_threshold: float = 0.001,
                  rewire_interval: int = 100):
        self.n_neurons = n_neurons
        self._max_conn = max_connections
        self._birth_thresh = birth_threshold
        self._death_thresh = death_threshold
        self._rewire_interval = rewire_interval

        self._synapses: Dict[Tuple[int, int], Synapse] = {}
        self._adj_in: Dict[int, Set[int]] = defaultdict(set)
        self._adj_out: Dict[int, Set[int]] = defaultdict(set)

        self._pre_trace: np.ndarray = np.zeros(n_neurons, dtype=np.float32)
        self._post_trace: np.ndarray = np.zeros(n_neurons, dtype=np.float32)
        self._coactive_count: np.ndarray = np.zeros(
            (n_neurons, n_neurons), dtype=np.float32)
        self._deleted_history: Set[Tuple[int, int]] = set()

        self._step = 0
        self._births = 0
        self._deaths = 0

        self._init_small_world()

    def _init_small_world(self):
        """初始化小世界拓扑: 局部环 + 随机长程"""
        k = max(2, self._max_conn // self.n_neurons)
        for i in range(self.n_neurons):
            for j in range(1, k + 1):
                target = (i + j) % self.n_neurons
                self._add_synapse(i, target, np.random.uniform(0.1, 0.5))
                self._add_synapse(target, i, np.random.uniform(0.1, 0.5))

        n_long = self._max_conn // 10
        for _ in range(n_long):
            pre = np.random.randint(0, self.n_neurons)
            post = np.random.randint(0, self.n_neurons)
            if pre != post:
                self._add_synapse(pre, post, np.random.uniform(0.05, 0.3))

    def _add_synapse(self, pre: int, post: int, weight: float):
        if len(self._synapses) >= self._max_conn:
            self._prune_oldest()
        key = (pre, post)
        if key in self._deleted_history:
            return
        self._synapses[key] = Synapse(
            pre=pre, post=post, weight=weight,
            last_modified=self._step, age=0)
        self._adj_out[pre].add(post)
        self._adj_in[post].add(pre)
        self._births += 1

    def _remove_synapse(self, pre: int, post: int):
        key = (pre, post)
        if key in self._synapses:
            del self._synapses[key]
            self._adj_out[pre].discard(post)
            self._adj_in[post].discard(pre)
            self._deleted_history.add(key)
            if len(self._deleted_history) > 10000:
                self._deleted_history.clear()
            self._deaths += 1

    def _prune_oldest(self):
        if not self._synapses:
            return
        oldest = min(self._synapses.items(),
                      key=lambda kv: kv[1].weight)
        self._remove_synapse(oldest[0][0], oldest[0][1])

    # ── 核心: STDP 更新 ──

    def update(self, pre_spikes: np.ndarray,
                post_spikes: np.ndarray) -> float:
        """一步 STDP 更新

        Args:
            pre_spikes: 前突触脉冲 [n_neurons]  (0/1)
            post_spikes: 后突触脉冲 [n_neurons] (0/1)

        Returns:
            avg_weight_change
        """
        self._step += 1

        dt = 1.0 / max(STDP_TAU_PRE, STDP_TAU_POST)
        self._pre_trace = self._pre_trace * (1.0 - dt) + pre_spikes * dt
        self._post_trace = self._post_trace * (1.0 - dt) + post_spikes * dt

        weight_changes = []

        for key, syn in list(self._synapses.items()):
            pre, post = key

            if syn.last_modified == self._step:
                continue

            pre_tr = self._pre_trace[pre]
            post_tr = self._post_trace[post]

            pre_now = pre_spikes[pre]
            post_now = post_spikes[post]

            # STDP: ΔW = A+·pre_trace·post_now - A-·pre_now·post_trace
            dw = (STDP_A_PLUS * pre_tr * post_now
                  - STDP_A_MINUS * pre_now * post_tr)

            syn.weight += dw
            syn.weight = np.clip(syn.weight, MIN_WEIGHT, MAX_WEIGHT)
            syn.age += 1
            syn.last_modified = self._step

            weight_changes.append(dw)

            # 死亡检查
            if abs(syn.weight) < self._death_thresh and syn.age > 50:
                self._remove_synapse(pre, post)

        # 共活跃追踪 (用于突触出生)
        coactive = np.outer(pre_spikes, post_spikes)
        self._coactive_count = (self._coactive_count * 0.95
                                 + coactive * 0.05)

        return float(np.mean(np.abs(weight_changes))) if weight_changes else 0.0

    def maybe_rewire(self) -> int:
        """周期性拓扑重布线

        Returns:
            新创建的连接数
        """
        if self._step % self._rewire_interval != 0:
            return 0

        births = 0
        co = self._coactive_count

        candidates = []
        for i in range(self.n_neurons):
            for j in range(self.n_neurons):
                if i == j:
                    continue
                if (i, j) in self._synapses:
                    continue
                if (i, j) in self._deleted_history:
                    continue
                if co[i, j] > self._birth_thresh:
                    candidates.append((i, j, float(co[i, j])))

        candidates.sort(key=lambda x: -x[2])
        n_birth = min(len(candidates), max(1, self._max_conn // 20))

        for pre, post, co_val in candidates[:n_birth]:
            if len(self._synapses) < self._max_conn:
                init_w = float(co_val) * 0.5
                self._add_synapse(pre, post, init_w)
                births += 1

        if births > 0:
            logger.debug("拓扑重布线: step=%d births=%d total_conn=%d",
                          self._step, births, len(self._synapses))

        return births

    # ── 读取 ──

    def get_weights(self) -> Dict[Tuple[int, int], float]:
        return {k: s.weight for k, s in self._synapses.items()}

    def get_adjacency(self) -> np.ndarray:
        adj = np.zeros((self.n_neurons, self.n_neurons), dtype=np.float32)
        for (pre, post), syn in self._synapses.items():
            adj[pre, post] = syn.weight
        return adj

    def get_outgoing(self, neuron_id: int) -> Dict[int, float]:
        return {post: self._synapses[(neuron_id, post)].weight
                for post in self._adj_out[neuron_id]
                if (neuron_id, post) in self._synapses}

    def forward_signal(self, pre_spikes: np.ndarray) -> np.ndarray:
        """脉冲通过当前拓扑传播"""
        post_pot = np.zeros(self.n_neurons, dtype=np.float32)
        for (pre, post), syn in self._synapses.items():
            post_pot[post] += pre_spikes[pre] * syn.weight
        return post_pot

    def get_topology_stats(self) -> TopologyStats:
        n_conn = len(self._synapses)
        density = n_conn / max(self.n_neurons * (self.n_neurons - 1), 1)
        avg_w = (np.mean([s.weight for s in self._synapses.values()])
                 if self._synapses else 0.0)

        # 聚类系数 (简化: 邻居间的连接密度)
        cc_sum = 0.0
        for i in range(min(self.n_neurons, 100)):
            neighbors = list(self._adj_out[i])
            k = len(neighbors)
            if k < 2:
                continue
            edge_count = sum(1 for a in neighbors for b in neighbors
                              if a != b and (a, b) in self._synapses)
            cc_sum += edge_count / max(k * (k - 1), 1)
        avg_cc = cc_sum / min(self.n_neurons, 100)

        return TopologyStats(
            n_neurons=self.n_neurons,
            n_connections=n_conn,
            max_connections=self._max_conn,
            density=round(density, 4),
            births=self._births,
            deaths=self._deaths,
            avg_weight=round(avg_w, 4),
            cluster_coefficient=round(avg_cc, 4),
            step=self._step,
        )

    def reset(self):
        self._synapses.clear()
        self._adj_in.clear()
        self._adj_out.clear()
        self._pre_trace = np.zeros(self.n_neurons, dtype=np.float32)
        self._post_trace = np.zeros(self.n_neurons, dtype=np.float32)
        self._coactive_count = np.zeros(
            (self.n_neurons, self.n_neurons), dtype=np.float32)
        self._step = 0
        self._births = 0
        self._deaths = 0
        self._init_small_world()


# 延迟导入 — 避免与 L1 types/research/liquid 包的循环导入:
# L1 _topology 薄壳会 from ...liquid.topology import DynamicTopology,
# 因此 DynamicTopology 必须先于本 import 完成定义。
from common.L1_0_definitions.types.research.liquid.topology_types import (
    Synapse,
    TopologyStats,
)
