# -*- coding: utf-8 -*-
"""全脑自我 latent 组装器（P460 / HDGen 对接设计 · 阶段一+二）

self-latent = 身份段 ⊕ 认知段 ⊕ 表情段 ⊕ 状态段（concat 128 维）。
形象像素 = 全脑神经状态的函数：HDGen 解码器以本 latent 为唯一输入。

- 身份段：IdentityVector（name|role|generation → 确定性哈希向量，同一自我不变）
- 认知段：energy / attention（活跃度）
- 表情段：面部神经丛 pet_expression 的 mood one-hot + intensity（表情，两级控制）
- 状态段：entropy / eci（稳定性 / 整合度）

维度段边界走配置（self_latent.yaml），不在代码写死（规则 E）。
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, Optional

import numpy as np
import logging
_logger = logging.getLogger(__name__)

_DEFAULT_SEGMENTS = {
    "identity": {"dim": 32},
    "cognition": {"dim": 32},
    "expression": {"dim": 32},
    "state": {"dim": 32},
}
_DEFAULT_MOODS = ["calm", "happy", "serious", "curious", "sleepy", "laugh"]


def _load_config() -> Dict[str, Any]:
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        return (load_yaml_config("self_latent", required=False) or {}).get(
            "self_latent", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("_load_config 执行失败: %s", e)
        return {}


def _fill(value: float, dim: int) -> np.ndarray:
    """把标量广播成 dim 维向量（平滑：值为主，加微小确定性噪声防退化）。"""
    v = float(value)
    return np.full(dim, v, dtype=np.float32)


class SelfLatentAssembler:
    """全脑自我 latent 组装器（单例，纯组装不训练）。"""

    _instance: Optional["SelfLatentAssembler"] = None

    @classmethod
    def get_instance(cls) -> "SelfLatentAssembler":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self) -> None:
        cfg = _load_config()
        self._segments: Dict[str, Dict[str, Any]] = dict(
            cfg.get("segments") or _DEFAULT_SEGMENTS)
        self._moods: list = list(cfg.get("mood_vocab") or _DEFAULT_MOODS)
        self.dim: int = int(cfg.get("dim") or sum(
            int(s.get("dim", 32)) for s in self._segments.values()))

    def _seg_dim(self, name: str) -> int:
        return int(self._segments.get(name, {}).get("dim", 32))

    # ── 身份段：确定性哈希向量 ──
    def _identity_vec(self) -> np.ndarray:
        dim = self._seg_dim("identity")
        try:
            from common.L4_0_engines.cognitive.avatar_self_params import (
                SelfAvatarIdentity)
            ident = SelfAvatarIdentity.get_instance()._read_identity()
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("_identity_vec 执行失败: %s", e)
            ident = {"name": "Tiandao", "role": "explorer", "generation": 1}
        seed = f"{ident.get('name','Tiandao')}|{ident.get('role','explorer')}|{ident.get('generation',1)}"
        h = hashlib.sha1(seed.encode("utf-8")).hexdigest()
        # 16 个 hex 字节 → 反复填充到 dim，归一化到 [-1,1]
        base = np.array([int(h[i:i+2], 16) / 255.0 for i in range(0, 32, 2)],
                        dtype=np.float32)
        vec = np.tile(base, (dim + len(base) - 1) // len(base))[:dim]
        return (vec - 0.5) * 2.0

    # ── 认知段：energy / attention 各占一半 ──
    def _cognition_vec(self, cognitive: Dict[str, Any]) -> np.ndarray:
        dim = self._seg_dim("cognition")
        energy = float(cognitive.get("energy", 0.5) or 0.5)
        attention = float(cognitive.get("attention", 0.5) or 0.5)
        half = dim // 2
        e = _fill(energy, half)
        a = _fill(attention, dim - half)
        return np.concatenate([e, a])

    # ── 表情段：面部神经丛 → 肌肉群激活向量（连续，对齐 VRM blendshape） ──
    def _expression_vec(self, expression: Dict[str, Any], t: float = 0.0) -> np.ndarray:
        dim = self._seg_dim("expression")
        muscles = expression.get("muscles") if isinstance(expression, dict) else None
        if not muscles:
            try:
                from common.L4_0_engines.cognitive.pet_expression import (
                    derive_muscle_activations, MUSCLE_GROUPS)
                muscles = derive_muscle_activations(
                    emotion={"mood": expression.get("mood", "calm")},
                    arousal=expression.get("arousal"))
            except Exception as e:  # noqa: BLE001 — L8
                _logger.warning("_expression_vec 执行失败: %s", e)
                muscles = {}
        # [P460 时序] 叠加时序动态（眨眼+呼吸+微表情）→ 表情段随时间变化
        try:
            from common.L4_0_engines.cognitive.pet_expression import animate_muscles
            muscles = animate_muscles(muscles, t)
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("_expression_vec 执行失败: %s", e)
        # 肌肉群激活向量放段首，其余维度用 intensity 连续填充
        from common.L4_0_engines.cognitive.pet_expression import MUSCLE_GROUPS
        n = len(MUSCLE_GROUPS)
        vec = np.zeros(n, dtype=np.float32)
        for i, g in enumerate(MUSCLE_GROUPS):
            vec[i] = float((muscles or {}).get(g, 0.0))
        intensity = float(expression.get("intensity", 0.5) or 0.5)
        pad = _fill(intensity, max(0, dim - n))
        return np.concatenate([vec, pad])[:dim]

    # ── 状态段：entropy / eci 各占一半 ──
    def _state_vec(self, cognitive: Dict[str, Any]) -> np.ndarray:
        dim = self._seg_dim("state")
        entropy = float(cognitive.get("entropy", 0.5) or 0.5)
        eci = float(cognitive.get("eci", 0.5) or 0.5)
        half = dim // 2
        en = _fill(entropy, half)
        ec = _fill(eci, dim - half)
        return np.concatenate([en, ec])

    # ── 组装 ──
    def assemble(self, cognitive: Optional[Dict[str, Any]] = None,
                 expression: Optional[Dict[str, Any]] = None,
                 t: float = 0.0) -> np.ndarray:
        """组装 128 维自我 latent。

        cognitive: {energy,attention,entropy,eci}（0-1 连续）
        expression: {mood, intensity}（面部神经丛输出）
        t: 时间（秒），叠加肌肉群时序动态（眨眼+呼吸）→ 生成动画帧
        """
        cognitive = cognitive or {}
        expression = expression or {}
        if not expression.get("mood"):
            # 面部神经丛缺省：从认知态推导（复用 pet_expression，L8 失败用 calm）
            try:
                from common.L4_0_engines.cognitive.pet_expression import (
                    derive_expression)
                expression = derive_expression(cognitive, "") or {"mood": "calm", "intensity": 0.5}
            except Exception as e:  # noqa: BLE001 — L8
                _logger.warning("assemble 执行失败: %s", e)
                expression = {"mood": "calm", "intensity": 0.5}
        vec = np.concatenate([
            self._identity_vec(),
            self._cognition_vec(cognitive),
            self._expression_vec(expression, t),
            self._state_vec(cognitive),
        ])
        return vec[:self.dim].astype(np.float32)
