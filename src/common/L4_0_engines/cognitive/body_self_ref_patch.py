# -*- coding: utf-8 -*-
"""
P70 感知融合自指修复——体态专用旁路（Body Self-Reference Bypass）

P68 D2 缺口实锤：体态信号已进入感知通道（touch 液态向量跨体态 pairwise 0.8294
显著），但三模态拼接后经 `percept_proj`（随机权重 Linear）融合时体态信号被淹没，
语义级 fused=0.0——模型"感受不到自己的身体状态"（状态自指≈0）。

本补丁引入**体态专用旁路**（somatic-marker 类比）：touch（本体）通道向量经
近恒等可训练投影与融合语义相加——

    sem' = sem + bypass_weight * proj(body_vec)

- `proj`：Linear(body_dim, d_model)，**近恒等初始化**（对角=1、其余 0）——
  初始即原样保留体态差异（不被随机权重淹没），参数可训练（随训练自适应）。
- 配置驱动（configs/model/cognitive/body_self_ref.yaml）+ L8 降级：enabled=false / body_vec
  缺失 / 构建异常 → 返回原语义（零回归）。
- 数学零干扰 D1：旁路只叠加 body 相关分量（body 固定时是常量偏移），
  vision/audio 通道差异（D1 环境响应）不受影响。

接线（e2e_language_bridge.py ≤5 行）：_perception_to_semantic 捕获 touch 通道
body_vec → 融合投影后经 body_self_ref_enhance 加旁路。
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

import torch

logger = logging.getLogger(__name__)

# 桥实例上的缓存属性名（配置 + 旁路实例）
_CFG_ATTR = "_body_self_ref_cfg"
_REF_ATTR = "_body_self_ref"


class BodySelfRef:
    """体态自指旁路（P70）：sem' = sem + bypass_weight * proj(body_vec)

    proj 近恒等初始化（diag=1）——体态差异原样进入语义层，
    参数收梯度可训练（不再被随机融合淹没）。
    """

    def __init__(self, d_model: int, body_dim: int, bypass_weight: float = 1.0):
        self.d_model = int(d_model)
        self.body_dim = int(body_dim)
        self.bypass_weight = float(bypass_weight)
        self.proj = torch.nn.Linear(self.body_dim, self.d_model, bias=False)
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.weight.diagonal().fill_(1.0)  # 近恒等：保留体态信号

    def enhance(self, sem: torch.Tensor, body_vec: torch.Tensor) -> torch.Tensor:
        """sem' = sem + bypass_weight * proj(body_vec)（异常 → 原语义，L8）"""
        if sem is None or body_vec is None:
            return sem
        try:
            bv = body_vec.reshape(-1).to(dtype=sem.dtype, device=sem.device)
            if bv.numel() < self.body_dim:
                pad = torch.zeros(self.body_dim - bv.numel(),
                                  dtype=bv.dtype, device=bv.device)
                bv = torch.cat([bv, pad])
            bv = bv[:self.body_dim]
            return sem + self.bypass_weight * self.proj(bv.unsqueeze(0)).squeeze(0)
        except Exception as e:  # noqa: BLE001 — L8 降级原语义
            logger.debug("enhance 执行失败: %s", e)
            return sem


def load_body_self_ref_cfg() -> Dict[str, Any]:
    """读取 configs/model/cognitive/body_self_ref.yaml（路由优先，L8 降级）"""
    try:
        import yaml
        root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
        cfg_path = os.path.join(root, "configs", "cognitive", "body_self_ref.yaml")
        try:
            from common.L3_0_base.config.config_router import get_config_path
            routed = get_config_path("body_self_ref", required=False)
            if routed:
                cfg_path = routed
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("load_body_self_ref_cfg 执行失败: %s", e)
        if os.path.exists(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("body_self_ref", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8 缺配置 → 默认开启
        logger.warning("P70 配置读取失败(用默认): %s", str(e)[:80])
    return {}


def body_self_ref_enhance(bridge: Any, sem: torch.Tensor,
                          body_vec: Optional[torch.Tensor]) -> torch.Tensor:
    """桥接线（P70）：语义 + 体态旁路（配置驱动 + L8 降级原语义）

    首次调用读取配置缓存到 bridge（_body_self_ref_cfg），构建旁路实例
    （_body_self_ref）并登记激活报告。enabled=false / 异常 → 原语义零回归。
    """
    if body_vec is None:
        return sem
    try:
        cfg = getattr(bridge, _CFG_ATTR, None)
        if cfg is None:
            cfg = load_body_self_ref_cfg()
            setattr(bridge, _CFG_ATTR, cfg)
        if not cfg.get("enabled", True):
            return sem
        ref = getattr(bridge, _REF_ATTR, None)
        if ref is None:
            ref = BodySelfRef(
                d_model=int(getattr(bridge, "d_model", 64)),
                body_dim=int(cfg.get("body_dim", 64)),
                bypass_weight=float(cfg.get("bypass_weight", 1.0)))
            setattr(bridge, _REF_ATTR, ref)
            act = getattr(bridge, "_activation", None)
            if isinstance(act, dict):
                act["body_self_ref"] = {"ok": True, "error": None}
        return ref.enhance(sem, body_vec)
    except Exception as e:  # noqa: BLE001 — L8 降级原语义
        logger.warning("P70 体态旁路异常(降级原语义): %s", str(e)[:80])
        return sem


__all__ = ["BodySelfRef", "body_self_ref_enhance", "load_body_self_ref_cfg"]
