# -*- coding: utf-8 -*-
"""液态耦合控制器 — 简化LTC用于模块间连接强度动态调节

核心方程 (简化版 LTC 耦合):
  ds/dt = 1/τ(s, I) * (-s + tanh(W_in * I + b))

  其中:
    s = 耦合强度 (0~1), 表示两个模块之间的连接权重
    I = 调制信号 [energy, attention, task_bias]
    τ = 自适应时间常数: 高能量→τ小→连接变化快; 低能量→τ大→连接稳定

与现有 liquid 包的关系:
  _neuron.py  : 完整 LTC 神经元 (RK2 ODE, 脉冲发放, 群体侧抑制)
  _topology.py: STDP 驱动的神经元级别拓扑演化
  _bridge.py  : 多神经网络信号桥接
  _coupling.py: ★ 模块级耦合强度控制 (新增, 编排层使用)

演化规则:
  连接生长 (Hebbian): 高注意力共同激活 → 输入电流增强 → 强度递增
  连接消退:        长时间未共同激活 → 指数衰减
  新连接生成:      认知矩阵检测新相关性 → 动态创建 LTC 单元 (限制上限)
  连接移除:        强度<阈值 (如 0.05) 且持续 T 步 → 删除

用法:
  from common.L4_0_engines.research.liquid import LTCCouplingUnit, DynamicCouplingController

  ctrl = DynamicCouplingController(max_connections=64)
  ctrl.ensure_connection("vision", "language")
  ctrl.ensure_connection("vision", "motor")

  coupling = ctrl.step_all(
      energy=0.8,
      attention_vector={"vision": 0.6, "language": 0.5, "motor": 0.2},
      task_bias={"vision_language": 0.3}
  )
  print(coupling[("vision", "language")])  # → 0.75
"""

from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.research.liquid_coupling_types import CouplingSnapshot

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

# [P371 2026-09-30] 状态：deprecated（numpy 研究原型，保留用于回退/参考）
# 液态突触可训练推理请走 torch 版：LiquidNeuronPopulationTorch（同目录 neuron.py，P213-SIOF 可增长）
import numpy as np

logger = logging.getLogger("LTC.Coupling")

MAX_COUPLING = 1.0
MIN_COUPLING = 0.0
PRUNE_THRESHOLD = 0.05
PRUNE_PERSIST_STEPS = 100
MAX_CONNECTIONS_DEFAULT = 128


class LTCCouplingUnit(BaseModule):
    """单个液态耦合单元 — 控制一对模块间的连接强度

    公式:
      τ = τ_base + τ_scale * σ(W_tau * I + b_tau)  (τ_min ≤ τ ≤ τ_max)
      ds/dt = 1/τ * (-s + tanh(W_in * I + b))

      欧拉离散:
      s_new = s + (dt / τ) * (-s + tanh(W_in * I + b))
      s_new = clip(s_new, 0, 1)
    """

    def __init__(self, name: str, n_input: int = 4,
                 tau_base: float = 15.0, dt: float = 0.1):
        self.name = name
        self.n_input = n_input
        self.tau_base = tau_base
        self.dt = dt

        self.tau_min = 2.0
        self.tau_max = 50.0

        s = np.sqrt(2.0 / (n_input + 1))
        self.W_in = np.random.randn(1, n_input).astype(np.float32) * s
        self.b = np.zeros(1, dtype=np.float32)

        self.W_tau = np.random.randn(1, n_input).astype(np.float32) * 0.3
        self.b_tau = np.ones(1, dtype=np.float32) * tau_base

        self._s = np.array([0.1], dtype=np.float32)
        self._below_count = 0

    def step(self, modulation: np.ndarray) -> float:
        """单步更新耦合强度

        Args:
            modulation: 调制信号 [energy, attention, co_activation, task_bias]

        Returns:
            coupling_strength (0~1)
        """
        mod = modulation.ravel().astype(np.float32)[:self.n_input]
        if len(mod) < self.n_input:
            mod = np.pad(mod, (0, self.n_input - len(mod)))

        tau_raw = self.W_tau @ mod + self.b_tau
        tau = float(np.clip(self.tau_base + tau_raw[0],
                             self.tau_min, self.tau_max))

        synaptic = float(self.W_in @ mod + self.b)
        target = float(np.tanh(synaptic))

        ds = (self.dt / tau) * (-float(self._s[0]) + target)
        self._s[0] = np.clip(self._s[0] + np.float32(ds),
                              MIN_COUPLING, MAX_COUPLING)

        if float(self._s[0]) < PRUNE_THRESHOLD:
            self._below_count += 1
        else:
            self._below_count = 0

        return float(self._s[0])

    @property
    def strength(self) -> float:
        return float(self._s[0])

    @property
    def can_prune(self) -> bool:
        return self._below_count >= PRUNE_PERSIST_STEPS

    def boost(self, amount: float = 0.15):
        self._s[0] = np.clip(self._s[0] + np.float32(amount),
                              MIN_COUPLING, MAX_COUPLING)

    def reset(self):
        self._s = np.array([0.1], dtype=np.float32)
        self._below_count = 0

    def get_params(self) -> Dict[str, np.ndarray]:
        return {
            "W_in": self.W_in.copy(),
            "b": self.b.copy(),
            "W_tau": self.W_tau.copy(),
            "b_tau": self.b_tau.copy(),
            "s": self._s.copy(),
        }

    def set_params(self, params: Dict[str, np.ndarray]):
        for key in ("W_in", "b", "W_tau", "b_tau", "s"):
            if key in params:
                setattr(self, key.lstrip("_"), params[key].astype(np.float32))


class DynamicCouplingController(BaseModule):
    """动态耦合控制器 — 管理全部模块对的液态连接

    与认知矩阵联动:
      - 能量 energy → 影响 τ (高能量→τ小→变化快)
      - 注意力向量 attention_vector → 作为输入 I, 决定哪些连接增强
      - 任务偏差 task_bias → 引导特定连接模式

    演化规则:
      1. 连接生长: 高频共同注意 → 增强
      2. 连接消退: 长期未共同激活 → 衰减
      3. 新连接生成: 认知矩阵检测新相关性 → 限制上限
      4. 连接移除: 强度<0.05且持续100步 → 删除
    """

    def __init__(self, max_connections: int = MAX_CONNECTIONS_DEFAULT,
                 dt: float = 0.1, n_modulation: int = 4):
        self.max_connections = max_connections
        self.dt = dt
        self.n_modulation = n_modulation

        self._units: Dict[Tuple[str, str], LTCCouplingUnit] = {}
        self._co_active: Dict[Tuple[str, str], float] = {}
        self._attention_history: Dict[str, deque] = {}
        self._step_count = 0
        self._births = 0
        self._deaths = 0

    def ensure_connection(self, src: str, dst: str,
                           tau_base: float = 15.0) -> LTCCouplingUnit:
        """确保存在连接 (不存在则创建)"""
        key = (src, dst)
        if key not in self._units:
            if len(self._units) >= self.max_connections:
                self._prune_weakest()
            unit = LTCCouplingUnit(f"{src}→{dst}", self.n_modulation,
                                    tau_base, self.dt)
            self._units[key] = unit
            self._co_active[key] = 0.0
            logger.debug("建立液态耦合: %s→%s", src, dst)
        return self._units[key]

    def remove_connection(self, src: str, dst: str):
        key = (src, dst)
        if key in self._units:
            del self._units[key]
            self._co_active.pop(key, None)
            self._deaths += 1

    def step_all(self, energy: float = 0.5,
                  attention_vector: Dict[str, float] = None,
                  task_bias: Dict[str, float] = None) -> Dict[Tuple[str, str], float]:
        """一步更新所有耦合强度

        Args:
            energy: 认知矩阵能量水平 (0~1)
            attention_vector: {module_name: attention_weight}
            task_bias: {connection_key: bias_value}

        Returns:
            {(src, dst): coupling_strength}
        """
        self._step_count += 1
        att_vec = attention_vector or {}
        task = task_bias or {}

        for module_name, att in att_vec.items():
            if module_name not in self._attention_history:
                self._attention_history[module_name] = deque(maxlen=50)
            self._attention_history[module_name].append(att)

        result = {}
        keys_to_prune = []

        for key, unit in list(self._units.items()):
            src, dst = key

            src_att = att_vec.get(src, 0.0)
            dst_att = att_vec.get(dst, 0.0)
            co_activation = float(src_att * dst_att)
            self._co_active[key] = (self._co_active.get(key, 0.0) * 0.9
                                     + co_activation * 0.1)

            conn_key = f"{src}_{dst}"
            bias = task.get(conn_key, 0.0)

            modulation = np.array([energy, src_att, dst_att, bias],
                                   dtype=np.float32)
            strength = unit.step(modulation)
            result[key] = strength

            if unit.can_prune:
                keys_to_prune.append(key)

        for key in keys_to_prune:
            self.remove_connection(*key)

        self._maybe_grow(att_vec)

        return result

    def step_pair(self, src: str, dst: str, energy: float,
                   src_attention: float, dst_attention: float,
                   task_bias: float = 0.0) -> float:
        """单对连接的更新"""
        unit = self.ensure_connection(src, dst)
        modulation = np.array([energy, src_attention, dst_attention, task_bias],
                               dtype=np.float32)
        return unit.step(modulation)

    def _maybe_grow(self, attention_vector: Dict[str, float]):
        """检测新相关性 → 创建新连接"""
        if len(self._units) >= self.max_connections:
            return

        modules = list(attention_vector.keys())
        for i, src in enumerate(modules):
            for dst in modules[i + 1:]:
                key = (src, dst)
                if key in self._units:
                    continue
                src_att = attention_vector.get(src, 0.0)
                dst_att = attention_vector.get(dst, 0.0)
                co_act = src_att * dst_att
                if co_act > 0.3 and len(self._units) < self.max_connections:
                    unit = self.ensure_connection(src, dst)
                    unit.boost(co_act * 0.5)
                    self._births += 1
                    logger.debug("新耦合连接: %s→%s (co_act=%.3f)",
                                  src, dst, co_act)

    def _prune_weakest(self):
        if not self._units:
            return
        weakest = min(self._units.items(), key=lambda kv: kv[1].strength)
        self.remove_connection(*weakest[0])

    def get_coupling_matrix(self, module_names: List[str]) -> np.ndarray:
        """获取模块间耦合矩阵 (n_modules × n_modules)"""
        n = len(module_names)
        matrix = np.zeros((n, n), dtype=np.float32)
        for i, src in enumerate(module_names):
            for j, dst in enumerate(module_names):
                key = (src, dst)
                if key in self._units:
                    matrix[i, j] = self._units[key].strength
        return matrix

    def get_coupling_map(self) -> Dict[Tuple[str, str], float]:
        return {k: u.strength for k, u in self._units.items()}

    def get_stats(self) -> Dict[str, Any]:
        strengths = [u.strength for u in self._units.values()]
        mean_s = float(np.mean(strengths)) if strengths else 0.0
        return {
            "step": self._step_count,
            "connections": len(self._units),
            "max_connections": self.max_connections,
            "births": self._births,
            "deaths": self._deaths,
            "mean_strength": round(mean_s, 4),
            "below_threshold": sum(1 for s in strengths if s < PRUNE_THRESHOLD),
        }

    def save_snapshot(self) -> CouplingSnapshot:
        import time
        return CouplingSnapshot(
            timestamp=time.time(),
            coupling_map=self.get_coupling_map(),
            active_count=sum(1 for u in self._units.values()
                              if u.strength > 0.1),
            total_connections=len(self._units),
            mean_strength=float(np.mean(
                [u.strength for u in self._units.values()]))
            if self._units else 0.0,
        )

    def save_weights(self, path: str):
        params = {f"{s}_{d}": u.get_params()
                   for (s, d), u in self._units.items()}
        np.savez_compressed(path, **{k.replace(".", "_"): v
                                      for k, v in params.items()})

    def load_weights(self, path: str):
        data = dict(np.load(path, allow_pickle=True))
        for key, params in data.items():
            src, dst = key.rsplit("_", 1)
            unit = self.ensure_connection(src, dst)
            unit.set_params(params.item())

    def reset(self):
        for unit in self._units.values():
            unit.reset()
        self._step_count = 0
        self._births = 0
        self._deaths = 0
