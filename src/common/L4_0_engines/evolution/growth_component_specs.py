# -*- coding: utf-8 -*-
"""SIOF 组件可增长规格自动提取（P6）— build_component_specs

从 configs/services/training/brain_trainable_components.yaml 的 kwargs 自动识别"数值型结构参数"
（dim/d_model/latent_dim/num_layers/...），生成可增长规格，避免逐组件人工定义
可调参数（这正是"逐个脑区研究"的低效来源）。

方向1 增强：kwargs 为空的组件（结构参数硬编码在类 __init__ 默认值里），
用反射（inspect.signature）读取构造函数的结构型数值默认值，补齐可增长规格。

设计来源：docs/design/自我递增优化框架设计专项.md §十四 P6。
"""
from __future__ import annotations

import importlib
import inspect
import os
import re
from typing import Any, Dict, List, Optional

import yaml

from common.L4_0_engines.hardware.whole_brain_auto_scaling import RegionSpec
import logging
_logger = logging.getLogger(__name__)

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
_COMPONENTS_YAML = os.path.join(_PROJECT_ROOT, "configs", "brain_trainable_components.yaml")

# 结构参数白名单：影响模型容量/形状的数值型参数（可增长）。
# 刻意排除超参数（lr/dropout/threshold/decay/tau/td_* 等，影响训练动力学而非容量）。
_STRUCT_PARAM_KEYS = {
    # 维度类
    "dim", "d_model", "d_k", "latent_dim", "hidden_dim", "hidden_size",
    "embedding_dim", "embed_dim", "state_dim", "entity_dim", "relation_dim",
    "input_dim", "output_dim", "input_size", "output_size", "unified_dim",
    "cognitive_dim", "action_dim", "physics_state_dim", "feature_dim", "cond_dim",
    "spike_dim", "cnn_dim", "align_dim", "emotion_dim",
    # 层数/深度类
    "num_layers", "n_layers", "depth", "max_layers",
    # 头数/专家类
    "num_heads", "n_heads", "num_experts", "top_k",
    # 时间步/帧类
    "steps", "time_steps", "num_frames", "n_frames", "spike_steps",
    # 神经元/规模类
    "num_neurons", "num_tokens", "num_classes", "num_intents",
    "tile_count", "weight_count", "n_mfcc_stats",
    # 图像/压缩类
    "img_size", "image_size", "patch_size", "channels", "max_dim",
    "compress_ratio", "max_seq_len",
}

# 结构参数名模式：反射时用于识别 __init__ 默认值里的"结构型"参数
# （含显式白名单之外的写法，如 subspace_dim / projection_depth）。
_STRUCT_KEY_PATTERNS = (
    re.compile(r"(^|_)dim$"),          # dim / d_model 外的 *_dim（subspace_dim/feature_dim）
    re.compile(r"^dim_"),
    re.compile(r"^(hidden|latent|state|entity|relation|embed)"),  # hidden_dim/latent_dim...
    re.compile(r"depth$"),            # projection_depth / depth
    re.compile(r"layers?$"),          # num_layers / n_layers / layers
    re.compile(r"heads?$"),           # num_heads / n_heads / heads
    re.compile(r"channels?$"),        # channels / out_channels
    re.compile(r"neurons?$"),         # num_neurons / neurons
    re.compile(r"experts?$"),         # num_experts / experts
    re.compile(r"^(input|output)_size$"),  # input_size / output_size
)

# 显式排除的超参数（影响训练动力学而非容量，反射时须剔除）
_HYPERPARAM_KEYS = {
    "batch_size", "dropout", "lr", "learning_rate", "weight_decay",
    "tau", "tau_pre", "tau_post", "threshold", "decay", "dt",
    "a_plus", "a_minus", "temperature", "gamma", "eps", "seed",
    "top_k", "refractory_period", "margin", "momentum", "beta",
    "inner_lr", "ema_decay", "warmup", "grad_clip", "num_workers",
}


class ComponentRegionSpec(RegionSpec):
    """自动提取的组件规格：estimate_params 用"结构参数乘积"做量级代理。

    各组件真实参数量公式不同，P6 用单调代理（结构越大→参数量越大）供
    derive_bounds 预算约束做相对约束；精确公式按需后续逐个补充。
    """

    def estimate_params(self, config: Dict[str, int]) -> float:
        prod = 1.0
        for v in config.values():
            prod *= max(int(v), 1)
        return prod / 1e6


def _is_struct_key(key: str) -> bool:
    """判断参数名是否为结构型参数（显式白名单 ∪ 模式匹配，排除超参数）。"""
    if key in _HYPERPARAM_KEYS:
        return False
    if key in _STRUCT_PARAM_KEYS:
        return True
    return any(p.search(key) for p in _STRUCT_KEY_PATTERNS)


def _to_tunable(value: Any) -> Optional[Dict[str, int]]:
    """把数值型结构参数转为 tunable_params 条目（min=一半, max=翻倍, step=1/8）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = int(value)
    if v <= 0:
        return None
    step = max(v // 8, 1)
    return {"min": max(v // 2, 1), "max": v * 2, "step": step, "current": v}


def _resolve_class(class_path: str, class_name: str) -> Optional[type]:
    """按 class_path/class_name 反射导入类（L8：导入失败返回 None，不崩溃）。"""
    try:
        module = importlib.import_module(class_path)
        cls = getattr(module, class_name, None)
        return cls if isinstance(cls, type) else None
    except Exception as e:  # noqa: BLE001 — L8 优雅降级
        _logger.debug("_resolve_class 执行失败: %s", e)
        return None


def reflect_init_params(class_path: str, class_name: str) -> Dict[str, Dict[str, int]]:
    """反射组件类构造函数，提取结构型数值默认值作为可增长参数。

    用于 kwargs 为空的组件——其结构参数（如 UniversalSubspace 的
    subspace_dim/num_heads/projection_depth）硬编码在 __init__ 默认值里。
    仅取"结构型"且有默认值的 int/float；无 self/可变参数/无默认值一律跳过。
    反射失败（导入错误/无签名）返回 {}，由调用方 L8 降级。
    """
    cls = _resolve_class(class_path, class_name)
    if cls is None:
        return {}
    try:
        sig = inspect.signature(cls.__init__)
    except (ValueError, TypeError) as e:  # 无内省签名（C 扩展/动态签名）
        _logger.warning("reflect_init_params 执行失败: %s", e)
        return {}

    tunable: Dict[str, Dict[str, int]] = {}
    for pname, param in sig.parameters.items():
        if pname == "self":
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL,
                          inspect.Parameter.VAR_KEYWORD):
            continue
        if param.default is inspect.Parameter.empty:  # 必填参数不是默认结构值
            continue
        if not _is_struct_key(pname):
            continue
        t = _to_tunable(param.default)
        if t is not None:
            tunable[pname] = t
    return tunable


def build_component_specs(components_yaml: Optional[str] = None,
                          reflect: bool = True) -> List[RegionSpec]:
    """从 brain_trainable_components.yaml 自动提取可增长规格。

    仅纳入 enabled 且 kwargs 含至少一个结构参数的组件；无结构参数的组件
    优先用反射（reflect=True）读取 __init__ 默认结构参数补齐；反射仍无结构
    参数（如纯逻辑桥接/无 kwargs）才跳过。
    """
    path = components_yaml or _COMPONENTS_YAML
    try:
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception as e:  # noqa: BLE001 — L8 优雅降级
        _logger.debug("build_component_specs 执行失败: %s", e)
        return []

    specs: List[RegionSpec] = []
    total = max(len(cfg.get("components") or {}), 1)
    for name, comp in (cfg.get("components") or {}).items():
        if not comp.get("enabled", True):
            continue
        adapter = comp.get("adapter", {}) or {}
        if adapter.get("not_trainable"):
            continue  # 纯逻辑桥接/基类无 forward/登记跳过，不纳入可增长集合
        kwargs = comp.get("kwargs", {}) or {}
        tunable: Dict[str, Dict[str, int]] = {}
        for k, v in kwargs.items():
            if _is_struct_key(k):
                t = _to_tunable(v)
                if t is not None:
                    tunable[k] = t
        # kwargs 无结构参数 → 反射构造函数默认值补齐（方向1）
        if not tunable and reflect:
            tunable = reflect_init_params(
                comp.get("class_path", ""), comp.get("class_name", ""))
        if not tunable:
            continue

        current_params_m = 1.0
        for t in tunable.values():
            current_params_m *= max(t["current"], 1)
        current_params_m /= 1e6

        specs.append(ComponentRegionSpec(
            region_id=name,
            name=name,
            importance_weight=1.0 / total,
            current_params_m=current_params_m,
            tunable_params=tunable,
        ))
    return specs


__all__ = ["ComponentRegionSpec", "build_component_specs", "reflect_init_params"]
