# -*- coding: utf-8 -*-
"""
全脑含参组件盘点工具（Phase 7.1 P0-1）

职责：
  - 扫描全脑组件装配配置（cognitive_matrix_assembly，走 config_router 路由）的脑区与组件
  - 静态识别代码层含可训练参数（nn.Parameter/Linear/Conv/Embedding 等）的组件
  - 非破坏性合并进 configs/services/training/brain_trainable_components.yaml
    （供训练链动态加载，非硬编码清单）

用法：
  python scripts/brain_trainable_inventory.py                  # 盘点并追加新增组件
  python scripts/brain_trainable_inventory.py --dry-run        # 只打印统计，不写文件
  from brain_trainable_inventory import load_brain_trainable_components   # 编程调用

设计约束（用户方法论）：
  - 组件清单从配置文件动态加载，禁止硬编码（全脑训练链 brain_train_chain.py 读取本清单）
  - [P348-P2B] 非破坏性合并：产物文件是权威人工产物（含头部标注 / 统计 / 接口适配 adapter
    与 exclude_grad_params），重新盘点只"追加"产物中尚不存在的组件条目，绝不整体覆盖；
    已存在条目的字段一律以既有文件为准（既存优先），从而保住人工登记内容与全部注释。
"""
from __future__ import annotations

import importlib
import inspect
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

import yaml

# 项目根目录（脚本位于 scripts/ 下）
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

for _p in (_PROJECT_ROOT, os.path.join(_PROJECT_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


import logging
_logger = logging.getLogger(__name__)
def _config_path(config_name: str, fallback_rel: str) -> str:
    """P327: 配置路径优先走配置路由，路由不可用时降级为项目内相对路径（L8 不崩）"""
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path(config_name, required=False)
        if routed:
            return routed
    except Exception as e:
        _logger.debug("_config_path 操作失败: %s", e)
    return os.path.join(_PROJECT_ROOT, *fallback_rel.split("/"))


# 全脑组件装配配置（源）
_SOURCE_CFG = _config_path("cognitive_matrix_assembly", "configs/model/cognitive/cognitive_matrix_assembly.yaml")
# 含参组件清单（产物，训练链动态加载用）
_OUTPUT_CFG = _config_path("brain_trainable_components", "configs/services/training/brain_trainable_components.yaml")

# 非脑区配置段（顶层 key 但非脑区）
_EXCLUDE_KEYS = {
    "version", "description", "matrix_core", "dynamic_activation",
    "information_flow", "consciousness_space", "state_management",
}

# [P348-P2B] 源配置声明 → 产物条目透传的声明式字段（训练链 brain_train_chain 认识的扩展键）
_PASSTHROUGH_KEYS = ("exclude_grad_params", "adapter", "note")

# 代码层可训练参数模式（静态扫描）：nn.Parameter 或常见可训练层
_PARAM_PAT = re.compile(
    r"nn\.(Parameter|Linear|Conv1d|Conv2d|Conv3d|ConvTranspose1d|ConvTranspose2d"
    r"|Embedding|EmbeddingBag|LSTM|GRU|RNN|MultiheadAttention|TransformerEncoder"
    r"|TransformerDecoder|TransformerEncoderLayer|TransformerDecoderLayer)"
)


def scan_brain_regions(cfg_path: str = _SOURCE_CFG) -> Dict[str, Any]:
    """读取全脑配置，返回 {脑区名: 该脑区组件列表}"""
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return {
        k: v for k, v in cfg.items()
        if isinstance(v, dict) and k not in _EXCLUDE_KEYS
    }


def module_has_trainable_params(class_path: str) -> bool:
    """静态扫描模块源码，判断是否含可训练参数模式（导入失败按无参数处理）"""
    try:
        mod = importlib.import_module(class_path)
        src = inspect.getsource(mod)
        return bool(_PARAM_PAT.search(src))
    except Exception:  # noqa: BLE001 — 模块导入失败（依赖缺失）视为不可训练
        return False


def _extract_kwargs(component: Dict[str, Any]) -> Dict[str, Any]:
    """从组件配置的 default_config 提取构造参数（非 dict/null 时返回空）"""
    dc = component.get("default_config")
    if isinstance(dc, dict):
        # 过滤掉 null 值，避免传 None 给构造器
        return {k: v for k, v in dc.items() if v is not None}
    return {}


def build_inventory(scan_result: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """盘点全脑含参组件，返回可写入配置文件的清单结构

    清单结构（兼容 ColdStartInitializer 的 spec 格式）：
      version / description / generated_at
      components:
        <组件名>: {brain_region, class_path, class_name, kwargs, enabled}
    """
    brain_regions = scan_result or scan_brain_regions()
    components: Dict[str, Dict[str, Any]] = {}
    stats = {"regions": 0, "total": 0, "trainable": 0, "not_trainable": 0,
             "import_fail": 0}

    for region, body in brain_regions.items():
        comps = body.get("components", [])
        stats["regions"] += 1
        for c in comps:
            stats["total"] += 1
            cp = c.get("class_path", "")
            if not cp:
                stats["not_trainable"] += 1
                continue
            if module_has_trainable_params(cp):
                name = c.get("name")
                if not name:
                    stats["not_trainable"] += 1
                    continue
                entry = {
                    "brain_region": region,
                    "class_path": cp,
                    "class_name": c.get("class_name", ""),
                    "kwargs": _extract_kwargs(c),
                    "enabled": True,
                }
                for extra in _PASSTHROUGH_KEYS:
                    if c.get(extra) is not None:
                        entry[extra] = c[extra]
                components[name] = entry
                stats["trainable"] += 1
            else:
                stats["not_trainable"] += 1

    return {
        "version": "1.0",
        "description": "全脑代码层含可训练参数组件清单（Phase 7.1 盘点产物）",
        "generated_at": "2026-08-02",
        "stats": stats,
        "components": components,
    }


def load_brain_trainable_components(
    yaml_path: str = _OUTPUT_CFG,
) -> Dict[str, Dict[str, Any]]:
    """读取含参组件清单，返回 {组件名: spec}（供 brain_train_chain.py 动态加载）"""
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg.get("components", {})


def _yaml_scalar(value: Any) -> str:
    """把标量渲染为行内 YAML 文本（复用 safe_dump 保证转义，规避文档级 `...` 尾标）"""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return repr(value)
    rendered = yaml.safe_dump({"_": value}, allow_unicode=True).strip()
    return rendered.split(":", 1)[1].strip()


def _render_component(name: str, spec: Dict[str, Any]) -> str:
    """把单个组件 spec 渲染为与既有产物风格一致的 YAML 文本块"""
    lines = [f"  {name}:"]
    for key in ("brain_region", "class_path", "class_name"):
        if spec.get(key) is not None:
            lines.append(f"    {key}: {_yaml_scalar(spec[key])}")
    kwargs = spec.get("kwargs")
    if isinstance(kwargs, dict) and kwargs:
        lines.append("    kwargs:")
        for k, v in kwargs.items():
            lines.append(f"      {k}: {_yaml_scalar(v)}")
    else:
        lines.append("    kwargs: {}")
    lines.append(f"    enabled: {_yaml_scalar(bool(spec.get('enabled', True)))}")
    for key in _PASSTHROUGH_KEYS:
        if spec.get(key) is not None:
            block = yaml.safe_dump({key: spec[key]}, allow_unicode=True, sort_keys=False)
            for ln in block.rstrip("\n").split("\n"):
                lines.append(f"    {ln}")
    return "\n".join(lines) + "\n"


def _find_components_block(text: str) -> Optional[Tuple[int, int]]:
    """定位顶层 `components:` 块的字符区间 [start, end)；未找到返回 None"""
    start: Optional[int] = None
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        if start is None:
            if stripped == "components:":
                start = offset + len(line)
        elif stripped and not line[:1].isspace() and not stripped.startswith("#"):
            return start, offset
        offset += len(line)
    if start is not None:
        return start, len(text)
    return None


def merge_inventory(
    inventory: Dict[str, Any], output_path: str = _OUTPUT_CFG
) -> Dict[str, Any]:
    """[P348-P2B] 非破坏性合并：只追加产物中尚不存在的组件，绝不覆盖既有内容

    既有产物为权威人工产物（头部标注 / 统计 / 接口适配 adapter / exclude_grad_params
    与全部注释）；已存在条目的字段一律以既有文件为准（既存优先）。
    """
    fresh = inventory.get("components", {}) or {}
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    if not os.path.exists(output_path):
        with open(output_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(inventory, f, allow_unicode=True, sort_keys=False)
        return {"mode": "bootstrap", "added": list(fresh), "existing": 0, "path": output_path}

    with open(output_path, "rb") as f:
        raw = f.read()
    has_bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    existing = (yaml.safe_load(text) or {}).get("components") or {}
    if not isinstance(existing, dict):
        existing = {}

    new_names = [n for n in fresh if n not in existing]
    if not new_names:
        return {"mode": "noop", "added": [], "existing": len(existing), "path": output_path}

    bounds = _find_components_block(text)
    if bounds is None:
        raise RuntimeError(f"未在产物中定位到顶层 components: 块，停止写入: {output_path}")
    start, end = bounds

    nl = "\r\n" if "\r\n" in text else "\n"
    block = text[:end]
    tail = text[end:]
    head = block.rstrip("\r\n")
    block_eol = block[len(head):]
    appended = "".join(_render_component(n, fresh[n]) for n in new_names).rstrip("\r\n")
    if nl != "\n":
        appended = appended.replace("\n", nl)
    if tail.strip():
        merged = f"{head}{nl}{appended}{nl}{tail}"
    else:
        merged = f"{head}{nl}{appended}{block_eol or nl}"

    out = merged.encode("utf-8")
    if has_bom:
        out = b"\xef\xbb\xbf" + out
    with open(output_path, "wb") as f:
        f.write(out)
    return {"mode": "merge", "added": new_names, "existing": len(existing), "path": output_path}


def generate_inventory(dry_run: bool = False) -> Optional[Dict[str, Any]]:
    """盘点并（可选）非破坏性合并进产物；返回清单结构"""
    inventory = build_inventory()
    stats = inventory["stats"]
    print(f"脑区数: {stats['regions']}")
    print(f"组件总数: {stats['total']}")
    print(f"  代码层含可训练参数: {stats['trainable']}")
    print(f"  无可训练参数/缺失: {stats['not_trainable']}")
    print(f"  脑区分布:")
    for region, body in scan_brain_regions().items():
        n_train = sum(
            1 for c in body.get("components", [])
            if module_has_trainable_params(c.get("class_path", ""))
        )
        print(f"    {region}: 组件 {len(body.get('components', []))} / 含参 {n_train}")

    if dry_run:
        print("\n[dry-run] 未写文件")
        return inventory

    result = merge_inventory(inventory)
    if result["mode"] == "noop":
        print(f"\n无新增组件，产物保持原样: {result['path']}（现有 {result['existing']} 个）")
    elif result["mode"] == "bootstrap":
        print(f"\n已初始化产物: {result['path']}（{len(result['added'])} 个含参组件）")
    else:
        print(f"\n已合并新增 {len(result['added'])} 个组件 → {result['path']}"
              f"（现有 {result['existing']} 个，既有条目保持不变）")
        for name in result["added"]:
            print(f"    + {name}")
    return inventory


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
    sys.path.insert(0, _PROJECT_ROOT)
    generate_inventory(dry_run="--dry-run" in sys.argv)
