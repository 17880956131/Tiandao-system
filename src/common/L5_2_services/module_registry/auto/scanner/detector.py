# -*- coding: utf-8 -*-
"""ModuleAutoScanner 检测器相关功能"""

import json
import logging
import os
import re
from pathlib import Path
from typing import List

from .module_registry_auto_scanner_core import yaml_quote, yaml_list, normalize_python_path
from common.L4_0_engines.infra.module_collection.module_registry.auto._types import (
    ScanResult,
    ScanReport
)

_logger = logging.getLogger("ModuleAutoScanner")


def inject_into_yaml(
    new_results: List[ScanResult],
    target_config_path: str,
    registered_names: set,
    registered_paths: set,
) -> None:
    """将新扫描结果注入到 module_integration.yaml"""
    if not new_results or not target_config_path:
        return

    yaml_text = Path(target_config_path).read_text(encoding="utf-8")

    new_entries_block = "\n"
    new_order_entries: List[str] = []
    for sr in new_results:
        python_path = normalize_python_path(sr.python_path)
        entry_name = python_path.replace(".", "_").replace("tiandao_", "")
        save_name = entry_name
        counter = 1
        while save_name in registered_names:
            save_name = f"{entry_name}_{counter}"
            counter += 1

        deps_str = yaml_list(sr.dependencies)
        exports_str = yaml_list(sr.exports[:20])
        description = sr.description.replace("\\", "/")

        entry = (
            f"  {save_name}:\n"
            f"    module_id: {yaml_quote(python_path)}\n"
            f"    python_path: {yaml_quote(python_path)}\n"
            f"    description: {yaml_quote(description)}\n"
            f"    layer: {sr.layer}\n"
            f"    dependencies: {deps_str}\n"
            f"    exports: {exports_str}\n"
            f"    autoload: {str(sr.autoload).lower()}\n"
            f"    main_model: {str(sr.main_model).lower()}\n"
            f"    import_status: {yaml_quote(sr.import_status)}\n"
            f"    enabled: true\n"
        )
        new_entries_block += entry
        new_order_entries.append(save_name)
        registered_paths.add(python_path)
        registered_names.add(save_name)

    insert_marker = "# 二、子拓扑定义（topologies）"
    if insert_marker in yaml_text:
        yaml_text = yaml_text.replace(
            insert_marker,
            new_entries_block + "\n" + insert_marker,
        )
        yaml_text = append_init_order(yaml_text, new_order_entries)
        Path(target_config_path).write_text(yaml_text, encoding="utf-8")
        _logger.info("[注册] %d个新模块已注入配置文件", len(new_results))
    else:
        _logger.warning("[注册] 未找到topologies标记点，跳过注入")


def append_init_order(yaml_text: str, entries: List[str]) -> str:
    """追加模块到 init_order 列表"""
    if not entries:
        return yaml_text
    section_match = re.search(
        r"(^init_order:\n)(.*?)(^# =+\n# 五、硬件自适应配置)",
        yaml_text,
        re.MULTILINE | re.DOTALL,
    )
    if not section_match:
        return yaml_text
    body = section_match.group(2)
    existing = set(re.findall(r"^\s*-\s+([^\n]+)\s*$", body, re.MULTILINE))
    additions = "".join(f"  - {e}\n" for e in entries if e not in existing)
    if not additions:
        return yaml_text
    return (
        yaml_text[:section_match.end(2)]
        + additions
        + yaml_text[section_match.end(2):]
    )


def resolve_report_path(project_root: str, config: dict) -> str:
    """解析报告文件路径"""
    report_path = config.get("report_path", "logs/output/module_report.json")
    if os.path.isabs(report_path):
        return report_path
    return os.path.join(project_root, report_path)


def write_report(report: ScanReport) -> None:
    """写入扫描报告到 JSON 文件"""
    if not report.report_path:
        return
    data = {
        "total_files": report.total_files,
        "already_registered": report.already_registered,
        "newly_registered": report.newly_registered,
        "skipped": report.skipped,
        "errors": report.errors,
        "details": report.details,
    }
    path = Path(report.report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def normalize_python_path(*args, **kwargs):
    return None
