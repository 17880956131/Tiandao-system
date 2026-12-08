# -*- coding: utf-8 -*-
"""失配决策矩阵（设计 §3.4）。

比对「权重 meta 签名」与「当前脑区签名」产出处置动作：
  load        完全匹配 → 直接加载
  remap_load  键命名/版本可 remap → 键映射后校验加载
  cold_start  结构性失配（维度/层数不同）→ 该脑区种子冷启动（拒半加载）
  keyed_l8    无签名/老文件（meta_version=0）→ 退化为既有键级 L8 兼容行为

结构性失配判定：arch_signature 中两侧均非空的数值字段出现不等 → cold_start
（对齐 P48-R4「整体拒绝半加载」教训）。
纯函数，不抛异常；输入异常一律安全回落。
"""
from __future__ import annotations

from typing import Any, Dict

ACTIONS = ("load", "remap_load", "cold_start", "keyed_l8")

# 可 remap 的可预期差异范围（结构类字段即便不同也不进 remap → 冷启动）
_STRUCTURAL_KEYS = (
    "d_model", "d_k", "num_heads", "num_layers", "num_layers_raw",
    "entity_dim", "relation_dim", "state_dim", "time_steps", "hidden_dim",
)


def _meta_version(meta: Any) -> int:
    if isinstance(meta, dict):
        try:
            return int(meta.get("meta_version", 0) or 0)
        except Exception:  # noqa: BLE001
            return 0
    return 0


def _sig(meta_or_sig: Any) -> Dict[str, Any]:
    if not isinstance(meta_or_sig, dict):
        return {}
    if "arch_signature" in meta_or_sig:
        inner = meta_or_sig["arch_signature"]
        return dict(inner) if isinstance(inner, dict) else {}
    return dict(meta_or_sig)


def _structural_mismatch(weight_sig: Dict[str, Any],
                         current_sig: Dict[str, Any]) -> str:
    """返回首个结构性失配字段；无则空串。

    仅比较两侧均非空的数值字段；缺失侧不参与（宽容）。
    """
    for key in _STRUCTURAL_KEYS:
        wv = weight_sig.get(key)
        cv = current_sig.get(key)
        if wv is None or cv is None:
            continue
        try:
            if int(wv) != int(cv):
                return f"{key}({wv}!={cv})"
        except Exception:  # noqa: BLE001
            continue
    return ""


def decide_load(weight_meta: Any, current_signature: Any,
                allow_remap: bool = True) -> Dict[str, str]:
    """按 §3.4 决策矩阵输出处置动作。

    Args:
        weight_meta: 权重文件 meta（normalize_meta 输出 / 原始 dict）
        current_signature: 当前脑区签名（collect_region_signature 输出 / arch dict）
        allow_remap: 是否允许进入"需提纯映射"（Phase B 接线前默认 True）

    Returns:
        {"action": ACTIONS, "reason": str}
    """
    wv = _meta_version(weight_meta)
    if wv <= 0 or weight_meta is None or not isinstance(weight_meta, dict):
        return {"action": "keyed_l8", "reason": "meta_version=0（老文件/无签名）→ 键级 L8"}

    w_sig = _sig(weight_meta)
    c_sig = _sig(current_signature)

    # 1) 结构性失配 → 种子冷启动（拒半加载）
    bad = _structural_mismatch(w_sig, c_sig)
    if bad:
        return {"action": "cold_start",
                "reason": f"结构性失配 {bad} → 该脑区种子冷启动（拒半加载）"}

    # 2) 完全匹配（结构+键指纹+版本均一致）→ 直接加载
    w_fp = str(weight_meta.get("key_fingerprint", "") or "")
    c_fp = ""
    if isinstance(current_signature, dict):
        c_fp = str(current_signature.get("key_fingerprint", "") or "")
    w_ver = str(weight_meta.get("algorithm_version", "") or "")
    c_ver = ""
    if isinstance(current_signature, dict):
        c_ver = str(current_signature.get("algorithm_version", "") or "")
    if w_fp and c_fp and w_fp == c_fp \
            and (not w_ver or not c_ver or w_ver == c_ver):
        return {"action": "load", "reason": "签名完全匹配（结构+键指纹+版本）→ 直接加载"}

    # 3) 其余：键/版本差异 → 需提纯映射（允许则 remap，否则冷启动）
    if allow_remap:
        return {"action": "remap_load",
                "reason": "结构一致但键/版本差异 → 键映射+形状校验后加载"}
    return {"action": "cold_start",
            "reason": "结构一致但差异不可 remap → 种子冷启动"}
