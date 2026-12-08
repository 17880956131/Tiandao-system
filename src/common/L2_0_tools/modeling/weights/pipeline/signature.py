# -*- coding: utf-8 -*-
"""脑区架构签名 / 指纹采集（设计 §3.2）。

每脑区签名 = A 结构维度（组件实例数值属性，装配后采集） + B 算法版本（配置登记）
                + C 键指纹（state_dict 键集哈希）。

来源必须全部来自「当前源码+配置+架构」，绝不从权重文件读取 → 只用于比对决策。
本模块纯函数/轻依赖：不 import torch，state_dict 由调用方传入或组件提供 .state_dict()。
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

from .meta import key_fingerprint_of

# 语言区（标准层 + 矩阵）签名域：与 language_checkpoint._collect_arch_signature
# 输出等价（P48-R4 推广为全脑区域签名采集的语言区范例）。
LANGUAGE_SIG_FIELDS = (
    "d_model", "d_k", "num_heads", "num_layers",
    "entity_dim", "relation_dim", "state_dim",
)


def _scalar_of(component: Any, name: str) -> Optional[int]:
    try:
        val = getattr(component, name, None)
        # 允许 _four_head 上取层数等嵌套属性（保持与 _collect_arch_signature 一致能力）
        if val is None and "." in name:
            obj = component
            for part in name.split("."):
                obj = getattr(obj, part, None)
                if obj is None:
                    return None
            val = obj
        if isinstance(val, bool):
            return None
        if isinstance(val, (int, float)):
            return int(val)
    except Exception:  # noqa: BLE001 — L8 单个字段缺失跳过
        return None
    return None


def collect_region_signature(
        brain_region: str,
        component: Optional[Any] = None,
        arch_sig_fields: Optional[Iterable[str]] = None,
        extra_attr_paths: Optional[Dict[str, str]] = None,
        algorithm_version: str = "",
        state_dict: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """采集一个脑区/组件的当前架构签名。

    Args:
        brain_region: 脑区/组件登记名（中性命名，别名走既有映射表）
        component: 已装配组件实例（用于取 A 结构维度与 C 键指纹）
        arch_sig_fields: 参与比对的数值属性名（A 类）；语言区缺省 LANGUAGE_SIG_FIELDS
        extra_attr_paths: 可选 {字段名: 属性路径}；字段在 component 顶层缺失时，
            改按点分路径取值（如语言区 num_layers 在 _four_head 下）
        algorithm_version: B 算法版本（来自 weight_registry 脑区登记或区域配置）
        state_dict: 可选，显式传入 state_dict 计算键指纹；缺省用 component.state_dict()

    Returns:
        {"brain_region": …, "arch_signature": {A 非空字段}, "algorithm_version": B,
         "key_fingerprint": C, "complete": bool}
    """
    fields = list(arch_sig_fields) if arch_sig_fields is not None \
        else list(LANGUAGE_SIG_FIELDS)
    paths = dict(extra_attr_paths or {})

    arch: Dict[str, int] = {}
    if component is not None:
        for name in fields:
            val = _scalar_of(component, name)
            if val is None and name in paths:
                val = _scalar_of(component, paths[name])
            if val is not None and val > 0:
                arch[name] = val

    # C 键指纹：显式 state_dict > component.state_dict()（L8 缺失 → 空指纹）
    fp = ""
    sd = state_dict if isinstance(state_dict, dict) else None
    if not fp and sd:
        fp = key_fingerprint_of(sd)
    if not fp and component is not None:
        try:
            _sd = component.state_dict()
        except Exception:  # noqa: BLE001 — 非 nn.Module 组件无 state_dict
            _sd = None
        if isinstance(_sd, dict):
            fp = key_fingerprint_of(_sd)

    return {
        "brain_region": brain_region,
        "arch_signature": arch,
        "algorithm_version": algorithm_version or "",
        "key_fingerprint": fp,
        "complete": bool(arch) or bool(fp),
    }
