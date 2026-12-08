# -*- coding: utf-8 -*-
"""
形象形态库 — 从纯几何到拟人化的渐变路径
======================================

形象演化路径：
  纯几何 ──→ 有机形态 ──→ 动物形态 ──→ 拟人化
  L0         L1            L2           L3

每个形态是一组几何参数模板 + 渲染参数的组合。
训练时 AvatarEvolutionTrainer 逐步将种子向量从当前形态推向目标形态。
"""


from __future__ import annotations
from common.L3_0_base import BaseModule

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L1_0_definitions.types.modeling.avatar_morph_types import MorphLevel


@dataclass
class MorphTarget:
    name: str
    level: MorphLevel
    seed: np.ndarray          # 16维种子向量
    core_radius_ratio: float = 0.35
    halo_layers: int = 4
    ray_count: int = 12
    symmetry: float = 0.8
    fractal_depth: int = 2
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "level": self.level.name,
            "seed": self.seed.tolist()[:8],
            "core_radius_ratio": round(self.core_radius_ratio, 3),
            "halo_layers": self.halo_layers,
            "ray_count": self.ray_count,
            "symmetry": round(self.symmetry, 3),
            "fractal_depth": self.fractal_depth,
            "description": self.description,
        }


class MorphLibrary(BaseModule):
    """形态过渡库

    预定义从抽象几何到人形的渐进形态链。
    训练时从一个形态向下一个形态平滑插值。
    """

    def __init__(self):
        self._targets: List[MorphTarget] = []
        self._init_library()

    def _init_library(self):
        rng = np.random.RandomState(42)

        # ── L0: 纯几何 ──
        self._targets.append(MorphTarget(
            name="圆环",
            level=MorphLevel.GEOMETRIC,
            seed=rng.randn(16).astype(np.float32),
            core_radius_ratio=0.2, halo_layers=3, ray_count=6,
            symmetry=0.95, fractal_depth=1,
            description="最简形态 — 中心圆 + 三层同心光环"
        ))
        self._targets.append(MorphTarget(
            name="碎形花",
            level=MorphLevel.GEOMETRIC,
            seed=rng.randn(16).astype(np.float32),
            core_radius_ratio=0.15, halo_layers=6, ray_count=24,
            symmetry=0.7, fractal_depth=4,
            description="高熵形态 — 六层光环 + 碎形递归 + 不对称"
        ))
        self._targets.append(MorphTarget(
            name="脉冲星",
            level=MorphLevel.GEOMETRIC,
            seed=rng.randn(16).astype(np.float32),
            core_radius_ratio=0.3, halo_layers=2, ray_count=36,
            symmetry=0.9, fractal_depth=1,
            description="高能形态 — 大核心 + 密集射线"
        ))

        # ── L1: 有机形态 ──
        self._targets.append(MorphTarget(
            name="叶形",
            level=MorphLevel.ORGANIC,
            seed=rng.randn(16).astype(np.float32),
            core_radius_ratio=0.25, halo_layers=4, ray_count=5,
            symmetry=0.5, fractal_depth=2,
            description="不对称椭圆形 — 叶脉状纹理"
        ))
        self._targets.append(MorphTarget(
            name="水母",
            level=MorphLevel.ORGANIC,
            seed=rng.randn(16).astype(np.float32),
            core_radius_ratio=0.2, halo_layers=5, ray_count=8,
            symmetry=0.65, fractal_depth=3,
            description="伞状轮廓 + 触手状延伸"
        ))
        self._targets.append(MorphTarget(
            name="眼睛雏形",
            level=MorphLevel.ORGANIC,
            seed=rng.randn(16).astype(np.float32),
            core_radius_ratio=0.22, halo_layers=3, ray_count=4,
            symmetry=0.75, fractal_depth=2,
            description="椭圆核 + 上下弧 — 单眼雏形"
        ))

        # ── L2: 生物轮廓 ──
        self._targets.append(MorphTarget(
            name="猫脸",
            level=MorphLevel.CREATURE,
            seed=rng.randn(16).astype(np.float32),
            core_radius_ratio=0.18, halo_layers=5, ray_count=6,
            symmetry=0.7, fractal_depth=3,
            description="椭圆面 + 三角耳 + 大眼区"
        ))
        self._targets.append(MorphTarget(
            name="猫头鹰",
            level=MorphLevel.CREATURE,
            seed=rng.randn(16).astype(np.float32),
            core_radius_ratio=0.2, halo_layers=4, ray_count=8,
            symmetry=0.8, fractal_depth=2,
            description="圆面 + 双眼区 + 喙状中心"
        ))
        self._targets.append(MorphTarget(
            name="狐狸",
            level=MorphLevel.CREATURE,
            seed=rng.randn(16).astype(np.float32),
            core_radius_ratio=0.16, halo_layers=6, ray_count=5,
            symmetry=0.65, fractal_depth=3,
            description="尖三角面 + 尖耳 + 狭长眼"
        ))

        # ── L3: 拟人化 ──
        self._targets.append(MorphTarget(
            name="人脸雏形",
            level=MorphLevel.HUMANOID,
            seed=rng.randn(16).astype(np.float32),
            core_radius_ratio=0.12, halo_layers=7, ray_count=4,
            symmetry=0.85, fractal_depth=4,
            description="椭圆面 + 双眼区对称 + T区分布"
        ))
        self._targets.append(MorphTarget(
            name="智者面容",
            level=MorphLevel.HUMANOID,
            seed=rng.randn(16).astype(np.float32),
            core_radius_ratio=0.1, halo_layers=8, ray_count=3,
            symmetry=0.9, fractal_depth=5,
            description="完整面部特征 — 眼/鼻/嘴区 + 发际线"
        ))

    # ── 查询接口 ──

    def list_all(self) -> List[MorphTarget]:
        return self._targets

    def by_level(self, level: MorphLevel) -> List[MorphTarget]:
        return [t for t in self._targets if t.level == level]

    def by_name(self, name: str) -> Optional[MorphTarget]:
        for t in self._targets:
            if t.name == name:
                return t
        return None

    def random_at_level(self, level: MorphLevel) -> MorphTarget:
        candidates = self.by_level(level)
        if not candidates:
            candidates = self._targets
        idx = np.random.randint(0, len(candidates))
        return candidates[idx]

    def next_level(self, current: MorphTarget) -> Optional[MorphTarget]:
        """获取下一进化等级的目标"""
        next_lv = MorphLevel(min(current.level.value + 1, 3))
        if next_lv == current.level:
            return None
        return self.random_at_level(next_lv)

    def interpolate(self, from_morph: MorphTarget, to_morph: MorphTarget,
                    t: float) -> MorphTarget:
        """在两个形态之间平滑插值 (t=0→from, t=1→to)"""
        t = max(0.0, min(1.0, t))
        blended_seed = (1 - t) * from_morph.seed + t * to_morph.seed
        return MorphTarget(
            name=f"{from_morph.name}→{to_morph.name}:{t:.2f}",
            level=from_morph.level if t < 0.5 else to_morph.level,
            seed=blended_seed.astype(np.float32),
            core_radius_ratio=(1 - t) * from_morph.core_radius_ratio + t * to_morph.core_radius_ratio,
            halo_layers=int(np.round((1 - t) * from_morph.halo_layers + t * to_morph.halo_layers)),
            ray_count=int(np.round((1 - t) * from_morph.ray_count + t * to_morph.ray_count)),
            symmetry=(1 - t) * from_morph.symmetry + t * to_morph.symmetry,
            fractal_depth=int(np.round((1 - t) * from_morph.fractal_depth + t * to_morph.fractal_depth)),
            description=f"渐变 {from_morph.name}→{to_morph.name}",
        )


__all__ = ["MorphLibrary", "MorphTarget", "MorphLevel"]
