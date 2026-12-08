# -*- coding: utf-8 -*-
r"""PipelineValidator — 管道运行时可执行性验证引擎

问题: _pipelines.yaml 定义了6条管道14个模块, 但无运行时验证。
     模块名(screen_capture/cognitive_multimodal_loop等)是逻辑名,
     与TiandaoSystem上的实际属性可能不对齐。

方案:
  系统启动后, 加载管道配置, 验证每一步的module/action存在且可调用,
  返回可执行性报告。

使用:
  pv = PipelineValidator(system_obj)
  report = pv.validate_all()
  print(f"{report['executable']}/{report['total']} 步骤可执行")
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
from typing import Any, Dict, List, Optional, Set

_logger = get_logger("pipeline_validator")

try:
    from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
except ImportError as e:
    _logger.debug("validator 执行失败: %s", e)
    from pathlib import Path


class PipelineStepResult(BaseModule):
    def __init__(self, pipeline: str, step: int, module: str, action: str,
                 ok: bool, detail: str = ""):
        self.pipeline = pipeline
        self.step = step
        self.module = module
        self.action = action
        self.ok = ok
        self.detail = detail


class PipelineValidator(BaseModule):
    MODULE_ALIAS_MAP: Dict[str, str] = {}
    ACTION_ALIAS_MAP: Dict[str, List[str]] = {}
    _alias_loaded = False

    @classmethod
    def _load_aliases(cls):
        if cls._alias_loaded:
            return
        cls._alias_loaded = True
        try:
            import yaml
            from pathlib import Path
            cfg = PROJECT_ROOT / "configs" / "registries" / "alias_registry.yaml"
            # P327: 优先走配置路由（配置文件可能已迁移到子目录）；
            # 路由不可用时降级为默认路径（L8 自护，不崩）。
            try:
                from common.L3_0_base.config.config_router import get_config_path as _get_cfg
                _routed = _get_cfg("alias_registry", required=False)
                if _routed:
                    cfg = Path(_routed)
            except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
                _logger.debug("_load_aliases 执行失败: %s", e)
            data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
            cls.MODULE_ALIAS_MAP = data.get("pipeline_module_alias", {})
            cls.ACTION_ALIAS_MAP = data.get("pipeline_action_alias", {})
        except Exception as e:
            _logger.debug("_load_aliases 执行失败: %s", e)
            # v4 (2026-07-09 · 批次 C): fallback 已清空，yaml 为唯一真相源
            cls.MODULE_ALIAS_MAP = {}
            cls.ACTION_ALIAS_MAP = {}

    def __init__(self, system_obj: Any = None):
        self._system = system_obj
        self._results: List[PipelineStepResult] = []
        self._missing_modules: Set[str] = set()
        self._missing_actions: List[tuple] = []

    def set_system(self, system_obj: Any):
        self._system = system_obj

    def validate_all(self) -> Dict[str, Any]:
        PipelineValidator._load_aliases()
        if self._system is None:
            return {"total": 0, "executable": 0, "error": "no_system"}

        self._results = []
        self._missing_modules = set()
        self._missing_actions = []
        pipelines = self._load_pipelines()
        total_steps = 0
        executable = 0

        for pipe_name, pipe_def in pipelines.items():
            if not isinstance(pipe_def, dict):
                continue
            if not pipe_def.get("enabled", True):
                continue
            for step in pipe_def.get("steps", []):
                total_steps += 1
                step_num = step.get("step", 0)
                module_name = step.get("module", "")
                action_name = step.get("action", "")
                ok, detail = self._validate_step(module_name, action_name)
                if ok:
                    executable += 1
                self._results.append(PipelineStepResult(
                    pipe_name, step_num, module_name, action_name, ok, detail))

        for module_name in sorted(self._missing_modules):
            _logger.debug("[Pipeline] 未绑模块: %s", module_name)
        for pipe_name, step_num, action in self._missing_actions[:5]:
            _logger.debug("[Pipeline] %s 步骤%d: 缺少动作 '%s'", pipe_name, step_num, action)

        return {
            "total": total_steps,
            "executable": executable,
            "rate": round(executable / max(total_steps, 1) * 100, 1),
            "missing_modules": sorted(self._missing_modules),
            "missing_actions_count": len(self._missing_actions),
            "results": [
                {"pipeline": r.pipeline, "step": r.step, "module": r.module,
                 "action": r.action, "ok": r.ok, "detail": r.detail}
                for r in self._results
            ],
        }

    def _validate_step(self, module_name: str, action_name: str) -> tuple:
        attr_name = self.MODULE_ALIAS_MAP.get(module_name, module_name)
        obj = getattr(self._system, attr_name, None)
        if obj is None:
            self._missing_modules.add(module_name)
            return False, f"module_not_found:{attr_name}"

        candidate_actions = self.ACTION_ALIAS_MAP.get(action_name, [action_name])
        for action in candidate_actions:
            if hasattr(obj, action) and callable(getattr(obj, action, None)):
                return True, f"{attr_name}.{action}"
        self._missing_actions.append((module_name, action_name, action_name))
        return False, f"action_not_found:{action_name}"

    def _load_pipelines(self) -> Dict[str, Any]:
        try:
            import yaml
            from pathlib import Path
            cfg_path = PROJECT_ROOT / "configs" / "modules" / "_pipelines.yaml"
            if cfg_path.exists():
                data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
                return data.get("pipelines", {})
        except Exception as e:
            _logger.warning("_load_pipelines 执行失败: %s", e)
        return {}

    def exec_summary(self) -> str:
        if not self._results:
            return "未验证"
        total = len(self._results)
        ok = sum(1 for r in self._results if r.ok)
        return f"{ok}/{total} 步骤可执行"

    @staticmethod
    def get_concept_duplicates() -> List[Dict[str, Any]]:
        PipelineValidator._load_aliases()
        try:
            import yaml
            from pathlib import Path
            cfg = PROJECT_ROOT / "configs" / "registries" / "alias_registry.yaml"
            # P327: 优先走配置路由（配置文件可能已迁移到子目录）；
            # 路由不可用时降级为默认路径（L8 自护，不崩）。
            try:
                from common.L3_0_base.config.config_router import get_config_path as _get_cfg
                _routed = _get_cfg("alias_registry", required=False)
                if _routed:
                    cfg = Path(_routed)
            except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
                _logger.debug("get_concept_duplicates 执行失败: %s", e)
            data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
            dupes = data.get("concept_duplicates", {})
            result = []
            for concept, info in dupes.items():
                entry = {
                    "concept": concept,
                    "description": info.get("description", ""),
                    "primary": info.get("primary", ""),
                    "used_by_system": info.get("used_by_system", ""),
                    "merge_status": info.get("merge_status", ""),
                    "priority": info.get("priority", "low"),
                    "variant_count": len(info.get("variants", [])),
                    "equivalent_count": sum(1 for v in info.get("variants", [])
                                            if v.get("equivalent", False)),
                }
                result.append(entry)
            return sorted(result, key=lambda x: (
                {"critical": 0, "high": 1, "medium": 2, "low": 3}.get(x["priority"], 4),
                -x["equivalent_count"]))
        except Exception as e:
            _logger.warning("get_concept_duplicates 执行失败: %s", e)
            return []

    @staticmethod
    def get_concept_duplicate_summary() -> str:
        dupes = PipelineValidator.get_concept_duplicates()
        if not dupes:
            return "无重复概念记录"
        total_variants = sum(d["variant_count"] for d in dupes)
        total_equivalent = sum(d["equivalent_count"] for d in dupes)
        merged = sum(1 for d in dupes if d["merge_status"] not in ("not_merged", ""))
        lines = [f"共 {len(dupes)} 个概念有重复实现:"]
        for d in dupes:
            lines.append(f"  {d['priority']:8s} {d['concept']:25s} "
                         f"primary={d['primary']} "
                         f"variants={d['variant_count']} eq={d['equivalent_count']} "
                         f"used_by={d['used_by_system']} "
                         f"[{d['merge_status']}]")
        lines.append(f"  合计: {total_variants} 个变体实现, {total_equivalent} 个等效, "
                     f"{merged}/{len(dupes)} 已合并")
        return "\n".join(lines)


def attach_pipeline_validator(system_obj: Any) -> PipelineValidator:
    pv = PipelineValidator(system_obj)
    report = pv.validate_all()
    _logger.info(
        "[Pipeline] 管道验证: %d/%d 步骤可执行 (%.1f%%), %d个未绑模块",
        report["executable"], report["total"], report["rate"],
        len(report["missing_modules"]))
    return pv
