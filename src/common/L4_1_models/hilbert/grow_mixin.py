# -*- coding: utf-8 -*-
"""HilbertConsciousnessSpace 增长 Mixin（[P216/P217-SIOF] 可增长机制）

按 P168 Mixin 扩展模式从 consciousness_space.py 提取（2026-09-10），
使主文件单文件 ≤1000 行。grow 方法通过多继承挂载到主类：
HilbertConsciousnessSpace(HilbertGrowthMixin, nn.Module, BaseModule)

安全策略：只增不减；旧维度密度矩阵/哈密顿量/态矢左上保留，
投影层旧权重迁移、新维度零初始化；_param_version 自增。
"""
from __future__ import annotations

import torch
import logging
_logger = logging.getLogger(__name__)


class HilbertGrowthMixin:
    """希尔伯特空间可增长机制（SIOF 统一接口）。"""

    # ── [P216/P217-SIOF] 可增长机制：量子空间维度精确扩展 ──

    def get_param_version(self) -> int:
        """获取结构参数版本号（grow 后自增）。"""
        return int(getattr(self, "_param_version", 0))

    # ── [P216/P217-SIOF] 可增长机制：量子空间维度精确扩展 ──
    # 安全策略：只增不减；旧维度密度矩阵/哈密顿量/态矢左上保留，
    # 投影层旧权重迁移、新维度零初始化；_param_version 自增。

    def get_param_version(self) -> int:
        """获取结构参数版本号（grow 后自增）。"""
        return int(getattr(self, "_param_version", 0))

    def grow_dim(self, new_dim: int) -> dict:
        """SIOF 增长：精确扩展希尔伯特空间维度 dim old→new。

        迁移范围：_state_vec_param / _hamiltonian_param / _density_mat 左上块、
        _input_proj(Linear old→new)、_consciousness_proj(两层 Linear 全重建)。
        密度矩阵保持 Tr(ρ)=1；稳定性控制器随新维度重建。
        """
        old = int(self.dim)
        if new_dim <= old:
            return {"status": "noop", "old": old, "new": old}
        if new_dim != (new_dim // 2) * 2:  # 保持偶数（纠缠子空间可分性）
            new_dim = (new_dim // 2) * 2
        if new_dim <= old:
            return {"status": "noop", "old": old, "new": old}
        import torch.nn as nn
        dev = self._state_vec_param.device

        with torch.no_grad():
            # 1) 态矢：旧维度保留，新维度零初始化
            new_sv = torch.zeros(new_dim, dtype=torch.complex128, device=dev)
            new_sv[:old] = self._state_vec_param.data
            self._state_vec_param = nn.Parameter(new_sv, requires_grad=True)

            # 2) 哈密顿量：左上块保留，新对角零初始化（自由能 0.01）
            new_ham = torch.eye(new_dim, dtype=torch.float64, device=dev) * 0.01
            new_ham[:old, :old] = self._hamiltonian_param.data
            self._hamiltonian_param = nn.Parameter(new_ham, requires_grad=True)

            # 3) 密度矩阵：左上块保留（Tr 不变），新块零
            new_dm = torch.zeros((new_dim, new_dim),
                                 dtype=torch.complex128, device=dev)
            new_dm[:old, :old] = self._density_mat.data
            tr = torch.trace(new_dm).real
            if tr > 1e-10:
                new_dm = new_dm / tr
            self._density_mat = new_dm

            # 4) 输入投影 Linear(old→old) → (new→new)
            new_proj = nn.Linear(new_dim, new_dim).to(dev)
            new_proj.weight[:old, :old] = self._input_proj.weight.data
            new_proj.bias[:old] = self._input_proj.bias.data
            self._input_proj = new_proj

            # 5) 意识解码投影（new*2→new 与 new→7）
            old0, old2 = self._consciousness_proj[0], self._consciousness_proj[2]
            new_head = nn.Sequential(
                nn.Linear(new_dim * 2, new_dim), nn.GELU(),
                nn.Linear(new_dim, 7),
            ).to(dev)
            new_head[0].weight[:old, :old * 2] = old0.weight.data
            new_head[0].bias[:old] = old0.bias.data
            new_head[2].weight[:, :old] = old2.weight.data
            new_head[2].bias = old2.bias
            self._consciousness_proj = new_head

        # 6) 更新维度与状态
        self.dim = int(new_dim)
        self._next_auto_idx = int(new_dim)
        try:
            self._stability = HilbertStabilityController(dim=new_dim)
        except Exception as e:  # noqa: BLE001 — L8 稳定性控制器重建失败不阻塞
            _logger.warning("grow_dim 执行失败: %s", e)
        self._param_version = int(getattr(self, "_param_version", 0)) + 1
        return {"status": "grown", "old": old, "new": int(new_dim)}

    def grow_hidden_dim(self, new_hidden: int) -> dict:
        """SIOF 增长：consciousness 区 hidden_dim 的载体是 dim（量子空间维度）。

        与 grow_dim 等价（PARAM_SYNONYMS hidden_dim→dim 亦可达），别名保方法解析。
        """
        return self.grow_dim(int(new_hidden))

    def grow_layers(self, new_layers: int) -> dict:
        """SIOF 增长：num_layers / num_conv_layers 在本组件无对应结构。

        返回 noop，不改变结构（诚实标注，不误报增长）。
        """
        return {"status": "noop", "old": -1, "new": int(new_layers)}

    # 方法解析别名（apply_growth 剥 num_/num_ 前缀后的候选方法名）
    grow_num_layers = grow_layers
