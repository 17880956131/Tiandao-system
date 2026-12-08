# -*- coding: utf-8 -*-
"""
配置驱动任务模板规划器 — Phase 10-补丁 P0-2

参考第三方 agent 任务分解/子任务编排（HuggingGPT 规划器 / TaskWeaver）：
  模板 = 匹配关键词 + 步骤序列 + API 预算，配置驱动，禁止硬编码。
语言中枢未达可用前，模板匹配代替自由自然语言分解（诚实定位，后续可升级）。

L8：配置缺失/加载失败 → is_available()=False，调用方回退原逻辑不 crash。
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import yaml

logger = logging.getLogger("TaskTemplatePlanner")

_DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))),
    "configs", "task_templates.yaml",
)

# P327: 优先走配置路由（task_templates.yaml 已迁移到 configs/pipelines/）；
# 路由不可用时降级为 configs/ 根目录默认路径（L8 自护，不崩）。
_CONFIG_PATH = _DEFAULT_CONFIG_PATH
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _CONFIG_PATH = _get_cfg("task_templates", required=False) or _DEFAULT_CONFIG_PATH
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("task_template_planner 执行失败: %s", e)


class TaskTemplatePlanner:
    """配置驱动任务分解（轻量，非单例；可用性经 is_available 检查）"""

    def __init__(self, config_path: Optional[str] = None):
        self.ok = False
        self.failed_reason: Optional[str] = None
        self._templates: List[Dict[str, Any]] = []
        self._load(config_path or _CONFIG_PATH)

    def _load(self, path: str) -> None:
        try:
            if not os.path.exists(path):
                self.failed_reason = f"配置缺失: {path}"
                logger.warning("任务模板规划器: %s", self.failed_reason)
                return
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            section = data.get("task_templates", {}) or {}
            if not section.get("enabled", True):
                self.failed_reason = "task_templates.enabled=false"
                logger.warning("任务模板规划器: %s", self.failed_reason)
                return
            self._templates = [
                t for t in (section.get("templates") or [])
                if isinstance(t, dict) and t.get("steps")
            ]
            if not self._templates:
                self.failed_reason = "无模板定义"
                logger.warning("任务模板规划器: %s", self.failed_reason)
                return
            self.ok = True
            logger.info("任务模板规划器激活: %d 模板",
                        len(self._templates))
        except Exception as e:  # noqa: BLE001 — L8
            self.failed_reason = f"配置加载失败: {e}"
            logger.warning("任务模板规划器: %s", self.failed_reason)

    def is_available(self) -> bool:
        return self.ok

    def plan(self, task: str,
             context: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """关键词命中打分 → {template_name, steps, api_calls}；全部不命中 → generic 兜底"""
        if not self.ok or not task:
            return None
        task_lower = task.lower()
        best = None
        best_score = 0
        for tpl in self._templates:
            keywords = [str(k).lower() for k in (tpl.get("keywords") or [])]
            if not keywords:
                continue  # generic 兜底特殊处理
            score = sum(1 for k in keywords if k in task_lower)
            if score > best_score:
                best, best_score = tpl, score
        if best is None:
            # generic 兜底（无关键词模板）
            best = next(
                (t for t in self._templates if not (t.get("keywords") or [])),
                None,
            )
            if best is None:
                return None
        steps = [dict(s) for s in (best.get("steps") or [])]
        # {task} 槽位替换（任务文本注入步骤参数）
        task_slot = task[:120]
        for s in steps:
            for key in ("action", "params"):
                v = s.get(key)
                if isinstance(v, str) and "{task}" in v:
                    s[key] = v.replace("{task}", task_slot)
                elif isinstance(v, dict):
                    s[key] = {
                        kk: (vv.replace("{task}", task_slot)
                             if isinstance(vv, str) and "{task}" in vv else vv)
                        for kk, vv in v.items()
                    }
        return {
            "template_name": best.get("name", "generic"),
            "steps": steps,
            "api_calls": int(best.get("api_calls", 1)),
        }

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "TaskTemplatePlanner (Phase 10-补丁 P0-2)",
            "ok": self.ok,
            "n_templates": len(self._templates),
            "template_names": [t.get("name") for t in self._templates],
            "failed_reason": self.failed_reason,
        }


__all__ = ["TaskTemplatePlanner"]
