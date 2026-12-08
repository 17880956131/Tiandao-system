# -*- coding: utf-8 -*-
"""Dashboard 组件配置加载器 — P168 代码长度治理提取"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import os
import yaml
import logging
from flask import jsonify

logger = logging.getLogger("Dashboard")


def _load_component_config(primary_file, fallback_file):
    config_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))), "configs")

    fc = {}
    fc_path = os.path.join(config_dir, primary_file)
    # P327: 优先走配置路由（配置文件可能已迁移到子目录）；
    # 路由不可用时降级为原路径（L8 不崩）。
    try:
        from common.L3_0_base.config.config_router import get_config_path
        _routed = get_config_path(
            os.path.splitext(primary_file)[0], required=False)
        if _routed:
            fc_path = _routed
    except Exception as e:
        logger.warning("_load_component_config 操作失败: %s", e)
    if fallback_file and not os.path.exists(fc_path):
        fc_path = os.path.join(config_dir, fallback_file)
    if os.path.exists(fc_path):
        with open(fc_path, "r", encoding="utf-8") as f:
            fc = yaml.safe_load(f) or {}

    sys_path = os.path.join(config_dir, "system_config.yaml")
    sys_disabled = set()
    if os.path.exists(sys_path):
        try:
            with open(sys_path, "r", encoding="utf-8") as f:
                sys_cfg = yaml.safe_load(f) or {}
            if sys_cfg.get("frontend", {}).get("disabled_components"):
                sys_disabled = set(sys_cfg["frontend"]["disabled_components"])
        except Exception as e:
            logger.warning("_load_component_config 操作失败: %s", e)

    # P327: 优先走配置路由；路由不可用时降级为 configs/common/weights/weight_registry.yaml
    weight_path = os.path.join(config_dir, "weight_registry.yaml")
    try:
        from common.L3_0_base.config.config_router import get_config_path
        weight_path = get_config_path("weight_registry", required=False) or weight_path
    except Exception as e:
        logger.warning("_load_component_config 操作失败: %s", e)
    weight_info = {}
    if os.path.exists(weight_path):
        try:
            with open(weight_path, "r", encoding="utf-8") as f:
                wr = yaml.safe_load(f) or {}
            for model_key, model_cfg in wr.get("models", {}).items():
                scan_order = model_cfg.get("scan_order", [])
                search_paths = model_cfg.get("search_paths", [])
                found = False
                for name in scan_order:
                    for sp in search_paths:
                        sp_expanded = sp.replace(
                            "${weights_root}",
                            wr.get("global", {}).get("weights_root", path_canon.canonicalize("data/weights")))
                        candidate = os.path.join(
                            sp_expanded, name) if "/" not in sp_expanded else os.path.join(sp, name)
                        if os.path.exists(candidate) or os.path.exists(
                            os.path.join(os.getcwd(), candidate)):
                            found = True
                            weight_info[model_key] = {"available": True, "path": candidate}
                            break
                    if found:
                        break
                if not found:
                    weight_info[model_key] = {"available": False}
        except Exception as e:
            logger.warning("_load_component_config 操作失败: %s", e)

    components = fc.get("components", [])
    for comp in components:
        if comp.get("id") in sys_disabled:
            comp["enabled"] = False
            comp["disabled_reason"] = "system_config"
            continue
        for dep in comp.get("depends_on", []):
            if dep.get("weight"):
                wk = dep["weight"]
                if wk in weight_info and not weight_info[wk].get("available", True):
                    comp["enabled"] = False
                    comp["disabled_reason"] = f"weight_missing:{wk}"

    result = {
        "version": fc.get("version", "1.0"),
        "interface_type": fc.get("interface_type", ""),
        "interface_name": fc.get("interface_name", ""),
        "page_title": fc.get("page_title", ""),
        "layout": fc.get("layout", {}),
        "theme": fc.get("theme", {}),
        "grid": fc.get("grid", {}),
        "global_settings": fc.get("global_settings", {}),
        "components": components,
        "system_info": {
            "weight_registry": weight_info,
            "disabled_from_config": list(sys_disabled),
        },
    }
    return jsonify({"status": "ok", "data": result})

