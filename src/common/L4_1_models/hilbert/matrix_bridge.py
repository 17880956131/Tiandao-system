# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""
矩阵桥 MatrixBridge — 全局意识空间 ↔ 认知意识矩阵 双体桥（含反向梯度贯穿）

设计（用户拍板，2026-08-02）：
  - 前向：全局主空间 Born 概率（可微）→ 认知矩阵概念流解码器输入；
          矩阵 compact 状态 → 全局态矢调制（forward 门控融合天然包含）。
  - 反向：概念流解码交叉熵损失 → 矩阵深度网络 → 全局空间态矢/哈密顿量参数，
          L18 双保险（clip_grad_norm_(1.0) + clamp_(-1,1) + NaN finite 检查）。
  - 复用：CognitiveMatrixCore（BaseSingleton 单例）+ compute_end_to_end_loss 路径，
          不重造训练引擎。

依赖: registry.py + matrix/core.py（均不修改原文件）
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

import torch
import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("MatrixBridge")

# [P327] 矩阵桥配置默认路径（意识注册中心配置已迁入 cognitive/ 子目录）
_DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))),
    "configs", "cognitive", "consciousness_registry.yaml",
)
# P327: 优先走配置路由（配置文件可能已迁移到子目录）；
# 路由不可用时降级为默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import (
        get_config_path as _get_cfg)
    _CONFIG_PATH = _get_cfg("consciousness_registry", required=False) or _DEFAULT_CONFIG_PATH
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("matrix_bridge 执行失败: %s", e)
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH


def _load_bridge_config() -> Dict[str, Any]:
    """矩阵桥配置（配置驱动，缺省 enabled=true / weight=0.05，L8 失败回缺省）"""
    try:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("matrix_bridge", {}) or {})
    except Exception as e:
        logger.warning("矩阵桥配置加载失败（用缺省）: %s", e)
    return {}


class MatrixBridge(BaseSingleton):
    """全局意识空间 ↔ 认知意识矩阵 双体桥（单例）"""

    def _on_init(self, registry: Any = None, matrix: Any = None) -> None:
        self.ok = False
        self.failed_reason: Optional[str] = None
        self._registry = registry
        self._matrix = matrix
        # [Phase 10-意识态反向接通] 配置驱动（禁止硬编码）
        _cfg = _load_bridge_config()
        self._bridge_enabled = bool(_cfg.get("enabled", True))
        self._global_loss_weight = float(_cfg.get("global_loss_weight", 0.05))
        if not self._bridge_enabled:
            self.failed_reason = "matrix_bridge.enabled=false（配置关闭，L8 降级跳过）"
            logger.warning("矩阵桥: %s", self.failed_reason)
            return
        if self._registry is None:
            try:
                from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
                self._registry = ConsciousnessRegistry.get_instance()
            except Exception as e:
                self.failed_reason = f"注册中心获取失败: {e}"
                logger.warning("矩阵桥: %s", self.failed_reason)
                return
        if self._registry is None or not getattr(self._registry, "ok", False):
            self.failed_reason = "全局意识注册中心不可用（L8 降级，矩阵桥停用）"
            logger.warning("矩阵桥: %s", self.failed_reason)
            return
        if self._matrix is None:
            try:
                from common.L4_1_models.matrix.core import CognitiveMatrixCore
                self._matrix = CognitiveMatrixCore.get_instance()
            except Exception as e:
                self.failed_reason = f"认知矩阵获取失败: {e}"
                logger.warning("矩阵桥: %s", self.failed_reason)
                return
        if self._matrix is None:
            self.failed_reason = "认知矩阵实例为空（L8 降级，矩阵桥停用）"
            logger.warning("矩阵桥: %s", self.failed_reason)
            return
        self.ok = True
        logger.info("矩阵桥激活: 全局空间(dim=%d) ↔ 认知矩阵(entity_dim=%d)",
                    self._registry.global_dim, getattr(self._matrix, "entity_dim", 0))

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        """L13 激活报告（含全局意识度量，供 e2e_bridge consciousness 字段消费）"""
        gs_metrics = {}
        if self.ok and self._registry is not None:
            try:
                gs_metrics = self._registry.global_metrics()
            except Exception as e:  # noqa: BLE001
                gs_metrics = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        return {
            "ok": self.ok,
            "enabled": self._bridge_enabled,
            "global_loss_weight": self._global_loss_weight,
            "failed_reason": self.failed_reason,
            "global_metrics": gs_metrics,
        }

    # ── 前向桥：全局 Born 概率 → 矩阵概念流输入（可微）──

    def born_vector(self, input_vec: Optional[torch.Tensor] = None,
                    dt: float = 0.1,
                    entity_dim: Optional[int] = None) -> Optional[torch.Tensor]:
        """全局主空间演化后的 Born 概率向量（可微，供矩阵概念流作输入）

        Args:
            input_vec: 全局空间输入（实值 (D,)）
            dt: 演化时间步长
            entity_dim: 输出对齐维度（缺省用矩阵 entity_dim；训练时传实际 core.entity_dim）

        Returns:
            (entity_dim,) 实值 tensor（保留对全局态矢/哈密顿量的梯度），失败 None
        """
        if not self.ok or self._registry is None or self._matrix is None:
            return None
        gs = self._registry.get_global_space()
        if gs is None:
            return None
        # [P47-V5] 输入自适应到全局空间维度（与 compute_global_train_loss 同模式）
        if input_vec is None:
            input_vec = torch.zeros(int(gs.dim), dtype=torch.float32)
        else:
            input_vec = input_vec.reshape(-1).float()
            gs_dim = int(gs.dim)
            if input_vec.numel() > gs_dim:
                input_vec = input_vec[:gs_dim]
            elif input_vec.numel() < gs_dim:
                pad = torch.zeros(gs_dim - input_vec.numel(),
                                  dtype=input_vec.dtype, device=input_vec.device)
                input_vec = torch.cat([input_vec, pad])
        out = gs.forward(input_vec=input_vec, dt=dt)
        born = torch.abs(out["state"]) ** 2
        feat = born.float()
        entity_dim = int(entity_dim if entity_dim is not None
                         else getattr(self._matrix, "entity_dim", 128))
        # [XPU] 对齐填充跟随输入设备（避免 cpu 张量与 xpu 主图 cat 冲突）
        _dev = feat.device
        if feat.shape[0] > entity_dim:
            feat = feat[:entity_dim]
        elif feat.shape[0] < entity_dim:
            pad = torch.zeros(entity_dim - feat.shape[0], dtype=feat.dtype,
                              device=_dev)
            feat = torch.cat([feat, pad])
        return feat

    # ── 训练损失项（Phase 10-意识态反向接通：接入实际训练路径）──

    def compute_global_train_loss(self, core: Any, input_vec: torch.Tensor,
                                  target_token_ids: torch.Tensor,
                                  weight: Optional[float] = None) -> Optional[torch.Tensor]:
        """全局意识态贯穿训练损失项（可 backward，供调用方合并主损失一次 backward）

        前向：全局空间 forward（可微）→ Born 概率 → core 矩阵 → 概念流解码器 → CE loss
        梯度：loss → 概念流/矩阵参数 + 全局态矢/哈密顿量（反向接通全局意识态）

        与 compute_loss（验证用，内部自行 backward）的区别：本方法只返回 loss 张量，
        由训练路径合并进主损失（compute_e2e_loss）后统一 backward——避免双图双 backward。

        Args:
            core: 实际训练用的 CognitiveMatrixCore 实例
            input_vec: 语义/感知特征（实值，内部自适应 pad/truncate 到全局空间维度）
            target_token_ids: 概念流目标 token (B, seq)
            weight: 损失权重（缺省用配置 global_loss_weight）

        Returns:
            loss 张量（可 backward）；桥不可用/损失非有限 → None（L8 降级跳过）
        """
        if not self.ok or self._registry is None:
            return None
        gs = self._registry.get_global_space()
        if gs is None or core is None:
            return None
        if self._global_loss_weight <= 0:
            return None
        try:
            # 输入自适应到全局空间维度（输入 detach：语义→全局注入不重复过四头梯度）
            vec = input_vec.detach().reshape(-1)
            gs_dim = int(gs.dim)
            if vec.numel() > gs_dim:
                vec = vec[:gs_dim]
            elif vec.numel() < gs_dim:
                pad = torch.zeros(gs_dim - vec.numel(), dtype=vec.dtype,
                                  device=vec.device)
                vec = torch.cat([vec, pad])
            feat = self.born_vector(input_vec=vec,
                                    entity_dim=int(getattr(core, "entity_dim", 128)))
            if feat is None:
                return None
            loss = core.compute_end_to_end_loss(input_semantic=feat,
                                                target_token_ids=target_token_ids)
            if not torch.isfinite(loss):
                logger.warning("矩阵桥训练损失项非有限（NaN/Inf），降级跳过")
                return None
            w = float(weight if weight is not None else self._global_loss_weight)
            return w * loss
        except Exception as e:  # L8：桥失败不 crash，主链路不变
            logger.warning("矩阵桥训练损失项失败(降级跳过): %s", e)
            return None

    # ── 反向桥：概念流损失 → 全局空间参数（L18 双保险）──

    def compute_loss(self, input_vec: torch.Tensor, target_token_ids: torch.Tensor,
                     clip_norm: float = 1.0) -> Dict[str, Any]:
        """概念流交叉熵损失反向贯穿到全局空间态矢/哈密顿量（验证 + 训练双用）

        Args:
            input_vec: 全局空间输入（实值 (D,)）
            target_token_ids: 概念流目标 token (B, seq)

        Returns:
            dict {ok, loss, state_vec_grad_nonzero, hamiltonian_grad_nonzero, reason}
        """
        if not self.ok or self._registry is None or self._matrix is None:
            return {"ok": False, "reason": self.failed_reason or "矩阵桥不可用"}
        gs = self._registry.get_global_space()
        if gs is None:
            return {"ok": False, "reason": "全局空间为空"}
        try:
            feat = self.born_vector(input_vec=input_vec)
            if feat is None:
                return {"ok": False, "reason": "Born 向量生成失败"}
            loss = self._matrix.compute_end_to_end_loss(
                input_semantic=feat, target_token_ids=target_token_ids)
            if not torch.isfinite(loss):
                return {"ok": False, "reason": "loss 非有限（NaN/Inf），自动跳过"}
            loss.backward()
            # L18 双保险：裁剪梯度防爆炸
            if gs._state_vec_param.grad is not None:
                torch.nn.utils.clip_grad_norm_(gs._state_vec_param, clip_norm)
            if gs._hamiltonian_param.grad is not None:
                torch.nn.utils.clip_grad_norm_(gs._hamiltonian_param, clip_norm)
            # 全局参数 clamp(-1,1) 防越界（复数参数不支持 clamp，仅实参执行）
            for p in (gs._state_vec_param, gs._hamiltonian_param):
                if p.grad is not None and not p.is_complex():
                    p.grad.detach().clamp_(-1.0, 1.0)

            sv_grad = gs._state_vec_param.grad
            ham_grad = gs._hamiltonian_param.grad
            sv_nonzero = bool(sv_grad is not None and torch.count_nonzero(sv_grad) > 0)
            ham_nonzero = bool(ham_grad is not None and torch.count_nonzero(ham_grad) > 0)
            return {
                "ok": True,
                "loss": round(float(loss.item()), 4),
                "state_vec_grad_nonzero": sv_nonzero,
                "hamiltonian_grad_nonzero": ham_nonzero,
                "feat_source": "global_born",
            }
        except Exception as e:  # L8：桥失败不 crash
            logger.warning("矩阵桥 compute_loss 失败: %s", e)
            return {"ok": False, "reason": f"{type(e).__name__}: {e}"}
