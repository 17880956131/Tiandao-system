# -*- coding: utf-8 -*-
"""
配置 schema 校验 — Phase 10-规则治理 P0-D（声明即契约）

规则体系缺陷（2026-08-05 审计）：配置驱动只有入口（用配置）没有出口
（配置即契约/schema/生命周期）——B1 阶段失配、B4 双配置冲突、B16 覆盖
失真的根因之一是配置无类型无校验。

本工具（静态）：
  - 内置关键配置 schema（类型/必填/取值范围）
  - 校验实际 yaml → 违规清单 + 通过/失败
  - 报告 data/training_cache/config_schema_report.json

用法：python src/common/L4_0_engines/cognitive/config_schema_check.py
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Callable, Dict, List, Optional

import yaml
import logging
_logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))


def _is_bool(v: Any) -> bool:
    return isinstance(v, bool)


def _is_int_ge(min_v: int) -> Callable[[Any], bool]:
    return lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= min_v


def _is_str(v: Any) -> bool:
    return isinstance(v, str)


def _is_list(v: Any) -> bool:
    return isinstance(v, list)


def _has_keys(v: Any, keys: List[str]) -> bool:
    return isinstance(v, dict) and all(k in v for k in keys)


# 关键配置 schema：{文件名: {顶层段: {字段: (类型校验器, 必填)}}}
SCHEMAS: Dict[str, Dict[str, Dict[str, tuple]]] = {
    "degradation_monitor.yaml": {
        "degradation_monitor": {
            "enabled": (_is_bool, True),
            "alert_threshold": (_is_int_ge(1), True),
            "alert_log_enabled": (_is_bool, False),
        },
    },
    "consumption_audit.yaml": {
        "consumption_audit": {
            "enabled": (_is_bool, True),
            "components": (_is_list, True),
        },
    },
    "brain_trainable_components.yaml": {
        "stats": {
            "regions": (_is_int_ge(1), True),
            "trainable": (_is_int_ge(0), True),
            "main_train_coverage": (lambda v: _has_keys(v, ["covered", "note"]),
                                    True),
        },
    },
    "weight_hot_switch.yaml": {
        "weight_hot_switch": {
            "enabled": (_is_bool, True),
            "check_interval_s": (_is_int_ge(1), False),
        },
    },
}

# P327: 已迁移到子目录的配置 → 降级兜底子目录（路由不可用时使用）。
# 未列出的配置子目录为空串，os.path.join 会退化为 configs/<文件名>。
_SUBDIR_FALLBACK: Dict[str, str] = {
    "degradation_monitor.yaml": "cognitive",
}


class ConfigSchemaCheck:
    """配置 schema 校验（静态工具）— 声明即契约"""

    def __init__(self, project_root: str = PROJECT_ROOT) -> None:
        self.root = project_root

    def run(self) -> Dict[str, Any]:
        results: List[Dict[str, Any]] = []
        violations: List[Dict[str, Any]] = []
        for fname, sections in SCHEMAS.items():
            # P327: 优先走配置路由（配置文件可能已迁移到子目录），
            # 未注册/路由不可用时降级为旧路径（configs/<文件名>）。
            config_name = fname[:-5] if fname.endswith(".yaml") else fname
            path: Optional[str] = None
            try:
                from common.L3_0_base.config.config_router import (
                    get_config_path)
                path = get_config_path(config_name, required=False)
            except Exception as e:  # noqa: BLE001 — L8
                _logger.warning("run 执行失败: %s", e)
                path = None
            if not path:
                subdir = _SUBDIR_FALLBACK.get(fname, "")
                path = os.path.join(self.root, "configs", subdir, fname)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
            except Exception as e:  # noqa: BLE001 — L8
                results.append({"file": fname, "ok": False,
                                "error": str(e)[:80]})
                violations.append({"file": fname, "error": str(e)[:80]})
                continue
            file_violations: List[Dict[str, Any]] = []
            for section, fields in sections.items():
                sec = data.get(section, {})
                for field, (validator, required) in fields.items():
                    if field not in sec:
                        if required:
                            file_violations.append({
                                "section": section, "field": field,
                                "issue": "必填缺失"})
                        continue
                    if not validator(sec[field]):
                        file_violations.append({
                            "section": section, "field": field,
                            "issue": f"类型/取值不合法: {sec[field]!r}"})
            results.append({"file": fname, "ok": not file_violations,
                            "violations": file_violations})
            violations.extend(file_violations)
        ok = all(r["ok"] for r in results) and not violations
        return {"ok": ok, "checks": results, "violations": violations}


def main() -> int:
    r = ConfigSchemaCheck().run()
    print("=== 配置 schema 校验（P0-D）===")
    for c in r["checks"]:
        mark = "✅" if c["ok"] else "❌"
        print(f"  {mark} {c['file']}"
              + (f" 违规={c['violations']}" if c.get("violations") else ""))
    if r["violations"]:
        print("\n⚠ 违规清单:")
        for v in r["violations"]:
            print(f"  {v}")
    os.makedirs(os.path.join(PROJECT_ROOT, "data", "cache"),
                exist_ok=True)
    path = os.path.join(PROJECT_ROOT, "data", "cache",
                        "config_schema_report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(r, f, ensure_ascii=False, indent=2)
    print(f"\n总判定: {'✅ 全部配置符合 schema' if r['ok'] else '❌ 存在违规'}")
    print(f"📄 报告已落盘: {path}")
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
