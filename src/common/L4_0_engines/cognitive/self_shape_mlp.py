# -*- coding: utf-8 -*-
"""SelfShapeMLP — 可训练 latent→3D 高斯 MLP 映射（C 分期3 · 世界模型驱动形象）

把 128 维「自我 latent」数据驱动地映射为参数化关节球形体的 3D 高斯参数。
与分期1 的 ``SelfShapeGenerator``（纯推理、确定性规则、trainable=false）不同，
本组件是**可训练组件**：用 MLP 学习 latent→高斯映射，接入 WholeBrainTrainingEngine 统一训练。

输出格式（与渲染器共享公共接口，不得更改）：
    15 个 3D 高斯，每高斯 14 参数 = position[3] + opacity[1] + scale[3]
                                   + rotation[4] + color[3]
    形状 (B, 15, 14)，总 15×14 = 210。

P145 铁律：本组件**只实现** ``BaseTrainableComponent.train_step`` 接口；
    组件内不建优化器 / 训练循环 / 独立 backward，参数更新由统一引擎管。

教师方案（P102 诚实标注）：
    当前为**合成教师**——用 self_shape 确定性规则生成器的输出当参照目标，
    把"确定性 latent→高斯规则"蒸馏进可学习 MLP（与 Tier2 骨架验证同范式：
    先证明 latent→形体参数可学/可泛化，再换真实数据）。
    未采用 sd_bridge 的原因：sd_bridge 产 2D 图像 / CLIP [77,768] 文本特征，
    项目内无 image→15×14 高斯的可微拟合管线，直接当教师成本过高；
    待真实 3D 数据（或 smplx/TRELLIS）接入后替换 teacher.type。

L8 零回归：enabled=false / batch 缺键 / 配置加载失败 / 前向异常
    → 中性缺省高斯参数（读 self_shape.yaml 的 body_parts/neutral 确定性生成），
    loss 为可回传的零值张量（带 grad_fn），绝不抛异常打断主循环。

顶层 import 保持轻量（torch / numpy + BaseTrainableComponent）；
config_router / path_canon 在方法内延迟 import
（cognitive 包 __init__ 有 eager import 链，顶层不得再链入其包子模块）。

创建时间：2026-10-05。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L1_0_definitions.trainer_types import TrainStepResult
from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
import logging
_logger = logging.getLogger(__name__)

_CONFIG_NAME = "self_shape_mlp"
_SELF_SHAPE_CFG = "self_shape"

# 标准 batch 键优先级（P0-2：latent_state / multi_source_inputs 为标准键）
_LATENT_KEYS = ("latent_state", "multi_source_inputs", "self_latent", "latent")
_TARGET_KEYS = ("gaussian_target", "self_shape_target", "target", "labels")

# 内置兜底缺省（self_shape 配置加载失败时使用，与 self_shape.py 对齐）
_FALLBACK_NEUTRAL_COLOR = [0.45, 0.48, 0.62]
_FALLBACK_NEUTRAL_OPACITY = 0.85
_FALLBACK_BODY_PARTS: List[Dict[str, Sequence[float]]] = [
    {"position": [0.0, 0.90, 0.0], "scale": [0.14, 0.10, 0.10]},
    {"position": [0.0, 1.35, 0.0], "scale": [0.16, 0.22, 0.11]},
    {"position": [0.0, 1.78, 0.0], "scale": [0.11, 0.12, 0.11]},
    {"position": [-0.26, 1.48, 0.0], "scale": [0.055, 0.13, 0.055]},
    {"position": [0.26, 1.48, 0.0], "scale": [0.055, 0.13, 0.055]},
    {"position": [-0.34, 1.16, 0.0], "scale": [0.045, 0.12, 0.045]},
    {"position": [0.34, 1.16, 0.0], "scale": [0.045, 0.12, 0.045]},
    {"position": [-0.37, 0.90, 0.0], "scale": [0.04, 0.06, 0.04]},
    {"position": [0.37, 0.90, 0.0], "scale": [0.04, 0.06, 0.04]},
    {"position": [-0.10, 0.55, 0.0], "scale": [0.06, 0.16, 0.06]},
    {"position": [0.10, 0.55, 0.0], "scale": [0.06, 0.16, 0.06]},
    {"position": [-0.10, 0.25, 0.0], "scale": [0.05, 0.14, 0.05]},
    {"position": [0.10, 0.25, 0.0], "scale": [0.05, 0.14, 0.05]},
    {"position": [-0.10, 0.06, 0.04], "scale": [0.05, 0.035, 0.08]},
    {"position": [0.10, 0.06, 0.04], "scale": [0.05, 0.035, 0.08]},
]


def _lazy_load_config(name: str) -> Dict[str, Any]:
    """延迟加载路由配置（方法内 import，避免链入 whole_brain/cognitive 整包）。

    L8：路由不可用 / 解析失败 → 返回空 dict（走内置兜底）。
    """
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        data = load_yaml_config(name, required=False) or {}
        return data
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("_lazy_load_config 执行失败: %s", e)
        return {}


class SelfShapeMLP(BaseTrainableComponent):
    """可训练 latent→3D 高斯 MLP（世界模型驱动形象 · Tier2 可学映射）。

    仅实现 train_step 接口；优化器/训练循环由 WholeBrainTrainingEngine 统一负责。
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        super().__init__()

        # ── 读配置（P363：全走配置，禁止硬编码）──
        cfg = config if config is not None else _lazy_load_config(_CONFIG_NAME)
        self._cfg: Dict[str, Any] = (cfg or {}).get("self_shape_mlp", cfg or {}) or {}
        try:
            self.enabled: bool = bool(self._cfg.get("enabled", False))
            self.latent_dim: int = int(self._cfg.get("latent_dim", 128))
            self.num_gaussians: int = int(self._cfg.get("num_gaussians", 15))
            self.gaussian_params: int = int(self._cfg.get("gaussian_params", 14))
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("__init__ 执行失败: %s", e)
            self.enabled, self.latent_dim = False, 128
            self.num_gaussians, self.gaussian_params = 15, 14

        mlp_cfg = (self._cfg.get("mlp") or {}) if isinstance(self._cfg, dict) else {}
        hidden_dims: List[int] = list(mlp_cfg.get("hidden_dims", [256, 256, 128]))
        act_name: str = str(mlp_cfg.get("activation", "relu")).lower()

        loss_cfg = (self._cfg.get("loss") or {}) if isinstance(self._cfg, dict) else {}
        self._mse_weight: float = float(loss_cfg.get("mse_weight", 1.0))
        self._out_reg: float = float(loss_cfg.get("output_reg_weight", 0.0))

        out_dim = self.num_gaussians * self.gaussian_params

        # ── 搭建 MLP（latent → 210 原始通道）──
        act_layer = nn.Tanh if act_name == "tanh" else nn.ReLU
        layers: List[nn.Module] = []
        prev = self.latent_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, int(h)), act_layer()]
            prev = int(h)
        layers.append(nn.Linear(prev, out_dim))
        self.mlp = nn.Sequential(*layers)

        # ── 中性缺省高斯缓冲（确定性，detach，L8 降级用）──
        self.register_buffer(
            "neutral_gaussians",
            torch.from_numpy(self._build_neutral_np()).float(),
            persistent=False,
        )

    # ── 中性缺省（读 self_shape.yaml 的 body_parts/neutral；失败走内置兜底）──
    def _build_neutral_np(self) -> np.ndarray:
        """生成确定性中性缺省 (num_gaussians, gaussian_params) 高斯参数。

        布局：position[3] opacity[1] scale[3] rotation[4] color[3]。
        """
        ss = _lazy_load_config(_SELF_SHAPE_CFG).get("self_shape", {}) or {}
        neutral = ss.get("neutral") or {}
        ncol = list(neutral.get("color", _FALLBACK_NEUTRAL_COLOR))
        nopa = float(neutral.get("opacity", _FALLBACK_NEUTRAL_OPACITY))
        parts = ss.get("body_parts") or _FALLBACK_BODY_PARTS

        rows = np.zeros((self.num_gaussians, self.gaussian_params), dtype=np.float32)
        for i, p in enumerate(parts[: self.num_gaussians]):
            pos = list(p.get("position", [0.0, 0.0, 0.0]))
            scl = list(p.get("scale", [0.1, 0.1, 0.1]))
            rows[i, 0:3] = pos[0:3]
            rows[i, 3:4] = nopa
            rows[i, 4:7] = scl[0:3]
            rows[i, 7:11] = [1.0, 0.0, 0.0, 0.0]  # 单位四元数
            rows[i, 11:14] = ncol[0:3]
        return rows

    # ── 组件名 ──
    def get_component_name(self) -> str:
        return "self_shape_mlp"

    # ── 前向：原始 MLP 输出 → 物理约束的 (B,15,14) ──
    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        """latent (B, latent_dim) → 高斯参数 (B, num_gaussians, gaussian_params)。

        通道物理约束：
            position 自由；opacity sigmoid；scale softplus；
            rotation 单位四元数(归一化)；color sigmoid。
        """
        b = latent.shape[0]
        raw = self.mlp(latent)  # (B, 210)
        raw = raw.view(b, self.num_gaussians, self.gaussian_params)
        pos = raw[..., 0:3]
        opa = torch.sigmoid(raw[..., 3:4])
        scl = F.softplus(raw[..., 4:7])
        rot = raw[..., 7:11]
        rot = rot / (torch.linalg.norm(rot, dim=-1, keepdim=True) + 1e-8)
        col = torch.sigmoid(raw[..., 11:14])
        return torch.cat([pos, opa, scl, rot, col], dim=-1)

    # ── batch 键提取（P0-2：标准键优先，None/形状不符 → None）──
    @staticmethod
    def _extract(batch: Dict[str, Any], keys: Sequence[str]) -> Optional[torch.Tensor]:
        for k in keys:
            v = batch.get(k)
            if v is None:
                continue
            if isinstance(v, dict):
                for kk in ("latent", "latent_state", "features"):
                    if v.get(kk) is not None:
                        v = v[kk]
                        break
                else:
                    continue
            try:
                t = torch.as_tensor(v, dtype=torch.float32)
            except Exception as e:  # noqa: BLE001 — L8
                _logger.warning("_extract 执行失败: %s", e)
                continue
            if t.numel() > 0:
                return t
        return None

    # ── 训练步（统一引擎接口；组件内无优化器/循环）──
    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """单步训练：前向 → MSE(教师参照) + 可选输出正则 → TrainStepResult。

        L8：enabled=false / 缺键 / 配置失败 / 异常 → 中性缺省 + 零值回传 loss。
        """
        # 降级路径：组件被关 → 仍跑一次前向（零损失），保证 grad_fn 可回传
        try:
            latent = self._extract(batch, _LATENT_KEYS)
            target = self._extract(batch, _TARGET_KEYS)

            degraded = False
            if (not self.enabled) or latent is None:
                degraded = True
            else:
                if latent.dim() == 1:
                    latent = latent.unsqueeze(0)
                if latent.shape[-1] != self.latent_dim:
                    degraded = True

            if degraded:
                # 用零 latent 跑一次前向，loss = 0.0 * out.sum()（带 grad_fn 的零张量）
                z = torch.zeros(1, self.latent_dim, device=self.mlp[0].weight.device)
                out = self.forward(z)
                loss = out.sum() * 0.0
                return TrainStepResult(
                    loss=loss,
                    metrics={"loss": 0.0, "degraded": 1.0,
                             "note": "neutral fallback (enabled=false or missing keys)"},
                    auxiliary_losses={},
                )

            # 正常路径
            pred = self.forward(latent)  # (B,15,14)
            if target is None:
                # 缺教师目标：前向照常，零损失（不报错，等数据到位再训）
                loss = pred.sum() * 0.0
                return TrainStepResult(
                    loss=loss,
                    metrics={"loss": 0.0, "degraded": 1.0, "note": "no target in batch"},
                    auxiliary_losses={},
                )

            t = target
            if t.dim() == 2:
                t = t.unsqueeze(0)
            if t.shape[0] != pred.shape[0]:
                # batch 维不一致 → 对齐到 pred 的 batch（切片/广播取前 B）
                b = pred.shape[0]
                if t.shape[0] >= b:
                    t = t[:b]
                else:
                    t = t.repeat(b // t.shape[0] + 1, 1, 1)[:b]
            if t.shape[-2:] != (self.num_gaussians, self.gaussian_params):
                t = t.reshape(pred.shape)

            loss = self._mse_weight * F.mse_loss(pred, t)
            if self._out_reg > 0.0:
                loss = loss + self._out_reg * pred.pow(2).mean()

            return TrainStepResult(
                loss=loss,
                metrics={"loss": float(loss.detach().item()), "degraded": 0.0},
                auxiliary_losses={},
            )
        except Exception as e:  # noqa: BLE001 — L8：任何异常都不打断主循环
            try:
                z = torch.zeros(1, self.latent_dim)
                out = self.forward(z)
                loss = out.sum() * 0.0
            except Exception as e:  # noqa: BLE001 — 前向都挂了 → 真·常数零张量
                _logger.error("train_step 执行失败: %s", e)
                loss = torch.zeros((), requires_grad=True)
            return TrainStepResult(
                loss=loss,
                metrics={"loss": 0.0, "degraded": 1.0, "error": str(e)[:80]},
                auxiliary_losses={},
            )

    # ── 推理便捷入口（统一引擎/渲染器可直接调用）──
    @torch.no_grad()
    def gaussians(self, latent: torch.Tensor) -> torch.Tensor:
        """推理：latent → (B,15,14) 高斯参数（eval 模式，无梯度）。"""
        was_training = self.training
        self.eval()
        try:
            if latent.dim() == 1:
                latent = latent.unsqueeze(0)
            return self.forward(latent)
        finally:
            if was_training:
                self.train()


__all__ = ["SelfShapeMLP"]
