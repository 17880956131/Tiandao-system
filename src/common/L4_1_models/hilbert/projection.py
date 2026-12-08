# -*- coding: utf-8 -*-
"""
全局意识空间投影桥 — 局部空间 ↔ 全局主空间的统一基对齐（Phase 8-耦合-意识统一）

设计（用户拍板，2026-08-02）：
  1. 自适应统一维度：全局主空间 base_dim=256，各模块局部空间保持自身 dim 不动，
     通过"概念映射"（local_idx ↔ global_idx）在统一基上对齐——同概念同全局索引，
     Born 概率可全局比较、可聚合（概念级对齐，非数值向量投影）。
  2. 三策略（配置驱动 consciousness_registry.yaml）：
       full          局部融合 → 写回全局；全局整合 → 广播局部（实时双向）
       register_only 局部独立演化，仅概念注册走全局统一基
       off           完全独立运行（L8 降级兜底，与改造前一致）
  3. 旧代码零破坏：ProjectedSpace 用 __getattr__ 委托局部空间，
     原 register_concept / fuse_concepts / _concept_weights / get_state 接口全兼容。

依赖: hilbert_consciousness_space.py（不修改原文件）
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger("ConsciousnessProjection")


class ProjectedSpace:
    """局部投影空间：本地独立演化 + 概念基全局统一 + 可选状态同步

    对上层暴露 HilbertConsciousnessSpace 相同接口（未覆盖的走 __getattr__ 委托），
    但 register_concept / fuse_concepts 会按策略同步到全局主空间。
    """

    def __init__(self, registry: Any, module_key: str,
                 local_space: Any, policy: str = "register_only"):
        self._registry = registry
        self._module_key = module_key
        self._local = local_space
        self._policy = policy if policy in ("full", "register_only", "off") else "register_only"
        self.dim = local_space.dim
        self._map: Dict[int, int] = {}   # local_idx -> global_idx
        self._global_dim: int = registry.global_dim if registry is not None else local_space.dim

    # ── 委托：未覆盖接口全部走局部空间（接口兼容零破坏）──

    def __getattr__(self, name: str) -> Any:
        if name in ("_registry", "_module_key", "_local", "_policy", "_map", "_global_dim"):
            raise AttributeError(name)
        return getattr(self._local, name)

    # ── 态矢赋值委托（修复 2026-09-10：避免实例属性污染）──
    # ProjectedSpace 无 _state_vec setter 时，`H._state_vec = value` 会在实例上
    # 新建属性而非委托 local setter → 多线程共享 H 时 numpy/torch 竞态污染
    # （"Concatenation operation is not implemented for NumPy arrays"）。
    @property
    def _state_vec(self):
        return self._local._state_vec

    @_state_vec.setter
    def _state_vec(self, value):
        # 委托 local setter：numpy → torch + copy 到 _state_vec_param（无梯度污染）
        self._local._state_vec = value

    # ── 概念注册（覆盖委托：全局统一基 + 本地注册 + 映射）──

    def register_concept(self, name: str, embedding: Optional[torch.Tensor] = None,
                         prior_weight: float = 1.0) -> int:
        if self._policy == "off":
            # off 独立运行：不注册全局、不污染统一概念表（L8 兜底与改造前一致）
            return self._local.register_concept(name, embedding=embedding, prior_weight=prior_weight)
        if self._registry is None or not getattr(self._registry, "ok", False):
            return self._local.register_concept(name, embedding=embedding, prior_weight=prior_weight)
        gidx = self._registry.register_concept_global(name, prior_weight=prior_weight)
        lidx = self._local.register_concept(name, embedding=embedding, prior_weight=prior_weight)
        self._map[lidx] = gidx
        if self._policy == "full":
            self.push_to_global()
        return lidx

    # ── 态融合（覆盖委托：full 策略同步全局）──

    def fuse_concepts(self, external_vector: torch.Tensor) -> None:
        self._local.fuse_concepts(external_vector)
        if self._policy == "full" and self._registry is not None and getattr(self._registry, "ok", False):
            self.push_to_global()

    # ── 同步：局部 → 全局（写）──

    def push_to_global(self) -> None:
        if self._registry is None or not getattr(self._registry, "ok", False):
            return
        gs = self._registry.get_global_space()
        if gs is None:
            return
        try:
            # [设备对齐 2026-08-19] 权重张量统一到全局空间设备（修复
            # "投影同步[video_temporal] 局部→全局失败: xpu:0 and cpu"——
            # gs.fuse_concepts 期望 gweights 与全局概念权重同设备）
            dev = gs._concept_weights.device
            weights = self._local._concept_weights  # Born 概率 (local_dim,)
            if weights.device != dev:
                weights = weights.to(dev)
            gweights = torch.zeros(self._global_dim, dtype=torch.float64, device=dev)
            for lidx, gidx in self._map.items():
                if lidx < weights.numel() and 0 <= gidx < self._global_dim:
                    gweights[gidx] = weights[lidx]
            if gweights.sum() > 1e-12:
                gweights = gweights / gweights.sum()
                gs.fuse_concepts(gweights)
        except Exception as e:  # L8：同步失败不 crash 全局
            logger.warning("投影同步[%s] 局部→全局失败: %s", self._module_key, e)

    # ── 同步：全局 → 局部（读，full 策略广播）──

    def pull_from_global(self) -> None:
        if self._policy != "full":
            return
        if self._registry is None or not getattr(self._registry, "ok", False):
            return
        gs = self._registry.get_global_space()
        if gs is None:
            return
        try:
            # [设备对齐 2026-08-19] 权重统一到局部空间设备（跨设备索引赋值同修）
            dev = self._local._concept_weights.device
            gweights = gs._concept_weights
            if gweights.device != dev:
                gweights = gweights.to(dev)
            lweights = torch.zeros(self.dim, dtype=torch.float64, device=dev)
            for lidx, gidx in self._map.items():
                if gidx < gweights.numel() and lidx < self.dim:
                    lweights[lidx] = gweights[gidx]
            if lweights.sum() > 1e-12:
                lweights = lweights / lweights.sum()
                self._local.fuse_concepts(lweights)
        except Exception as e:  # L8
            logger.warning("投影同步[%s] 全局→局部失败: %s", self._module_key, e)

    def sync(self) -> None:
        """按策略同步一次"""
        if self._policy == "off":
            return
        self.push_to_global()
        self.pull_from_global()

    # ── 状态快照（委托增强：附统一基映射）──

    def get_state_snapshot(self) -> Dict[str, Any]:
        snap = self._local.get_state_snapshot()
        snap["module_key"] = self._module_key
        snap["policy"] = self._policy
        snap["global_dim"] = self._global_dim
        snap["concept_map_size"] = len(self._map)
        return snap


class ProjectionBridge:
    """投影桥：把任意局部空间挂接上全局注册中心（配置驱动的便捷入口）"""

    def __init__(self, registry: Any, module_key: str,
                 local_space: Any, policy: str = "register_only"):
        self.registry = registry
        self.module_key = module_key
        self.projected = ProjectedSpace(registry, module_key, local_space, policy)

    @staticmethod
    def attach(registry: Any, module_key: str, local_space: Any,
               policy: str = "register_only") -> ProjectedSpace:
        """挂接局部空间，返回投影空间（接口兼容局部空间）"""
        return ProjectedSpace(registry, module_key, local_space, policy)
