# -*- coding: utf-8 -*-
"""ConfigCacheMixin — 通用 yaml 段缓存加载

从 WholeBrainTrainingEngine 拆分（2026-09-18），消除 3 处重复的
"读 unified_training.yaml + 缓存到实例属性 + L8 异常回退空 dict"模式：
  - _wb_config（whole_brain 段）
  - _opt_merge_config（unified_engine.optimizer_merge 段）
  - _wbc_config（whole_brain_chain 段）

提供通用方法 _load_cached_yaml_section()，各 Mixin 调用即可。
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class ConfigCacheMixin:
    """通用 yaml 段缓存加载 Mixin

    用法：主类继承本 Mixin，即可获得带缓存的 yaml 配置段加载能力。
    依赖主类持有 _ROOT 路径常量。
    """

    def _load_cached_yaml_section(self, section_path: str,
                                  cache_attr: str) -> Dict[str, Any]:
        """通用 yaml 段缓存加载（L8：异常回退空 dict）。

        Args:
            section_path: 配置段路径，如 "whole_brain" 或 "unified_engine.optimizer_merge"
            cache_attr: 实例缓存属性名，如 "_wb_cfg_cache"

        Returns:
            配置段 dict（缓存后第二次起零 I/O）
        """
        cached = getattr(self, cache_attr, None)
        if cached is not None:
            return cached
        try:
            # [P462 修复] 优先走配置路由（unified_training 实际在
            # configs/services/training/unified/，根 configs/unified_training.yaml 不存在，
            # 硬编码根路径会 L8 空 dict → whole_brain 段读不到 → 训练步降级）；失败回退旧路径。
            from common.L3_0_base.config.config_router import load_yaml_config
            c = load_yaml_config("unified_training") or {}
        except Exception:
            try:
                import yaml
                with open(os.path.join(self._ROOT, "configs", "unified_training.yaml"),
                          "r", encoding="utf-8") as f:
                    c = yaml.safe_load(f) or {}
            except Exception:
                c = {}
        # 支持点分路径：unified_engine.optimizer_merge → c["unified_engine"]["optimizer_merge"]
        for part in section_path.split("."):
            c = c.get(part, {}) if isinstance(c, dict) else {}
        result = c or {}
        setattr(self, cache_attr, result)
        return result

    def _wb_config(self) -> Dict[str, Any]:
        """whole_brain 段（unified_training.yaml）缓存读取。

        [P462 修复] 2026-09-18 从 WholeBrainTrainingEngine 拆分本 Mixin 时，
        `_wb_config()` 方法本体漏移——unified_step_strategy.py:216 与
        merged_optimizer_mixin.py:165 均调用 `self._wb_config()`，缺失导致
        `run_unified_step` AttributeError → 运行时持续学习（ServeTrainCoordinator
        `_train_step`）无法启动、神经激活数据不采集。用通用段缓存加载补齐。
        """
        return self._load_cached_yaml_section("whole_brain", "_wb_cfg_cache")
