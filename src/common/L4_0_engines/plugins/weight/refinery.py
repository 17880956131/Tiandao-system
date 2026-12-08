"""权重精炼插件 — 启动加载 + 关闭精炼 + 五种智能触发

提升归位记录（2026-07-07，P2-3）：
  原位置: common.L2_0_tools.plugins.plugin.weight.refinery
  新位置: common.L4_0_engines.plugins.weight.refinery  (本文件)
  原因:   AlgorithmPlugin 子类是行为类，应在 L4 引擎层而非 L2 工具层
  原 L2 路径已替换为薄壳重导出，向后兼容旧 import。

生命周期:
  startup: 检查 data/weights/refined/ → 有精炼版本 → 加载精炼权重
  runtime: 根据 cron/idle/backlog/增量/去重 智能触发精炼
  shutdown: 将 data/weights/ 原始权重精炼为 ~200MB

触发策略:
  1. 定时触发:   cron_expr = "0 2 * * *"  (每天凌晨2点)
  2. 空闲触发:   CPU < 10% AND GPU < 30%
  3. 积压触发:   未精炼文件数 > 10
  4. 增量精炼:   仅处理变更的文件 (SHA256 diff)
  5. 去重:       跳过与已有版本 L2 距离 < 0.05 的精炼

配置 (plugins.yaml):
  - id: "weight_refinery"
    config:
      cron_expr: "0 2 * * *"
      idle_cpu_threshold: 10
      idle_gpu_threshold: 30
      backlog_max_files: 10
      incremental_refine: true
      l2_duplicate_threshold: 0.05
      auto_refine_on_shutdown: true
"""

from __future__ import annotations

import atexit
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT

from common.L4_0_engines.plugins.strip.rcnn.plugin import (
    AlgorithmPlugin, PluginContext)
_logger = logging.getLogger(__name__)

try:
    from common.L2_0_tools.training.weight_refinery import (
        RefineConfig, run_refinery, load_refined_weights,
        has_refined_version, get_refined_version, scan_raw_weights,
        should_run_by_cron, is_system_idle, should_run_by_backlog,
        incremental_refine, is_duplicate_version,
        should_trigger_refine, TriggerDecision,
        smart_snapshot_hash)
except ImportError as e:
    _logger.debug("refinery 执行失败: %s", e)
    RefineConfig = type('RefineConfig', (), {})
    run_refinery = load_refined_weights = lambda *a, **kw: None
    has_refined_version = lambda *a, **kw: False
    get_refined_version = scan_raw_weights = lambda *a, **kw: None
    should_run_by_cron = is_system_idle = should_run_by_backlog = lambda *a, **kw: False
    incremental_refine = is_duplicate_version = lambda *a, **kw: False
    should_trigger_refine = lambda *a, **kw: (False, "")
    TriggerDecision = type('TriggerDecision', (), {})
    smart_snapshot_hash = lambda *a, **kw: ""

logger = logging.getLogger("Plugin.WeightRefinery")

_REFINERY_REGISTERED = False


class WeightRefineryPlugin(AlgorithmPlugin):
    plugin_id = "weight_refinery"
    phase = "post_action"
    priority = 999
    max_memory_mb = 2048
    standalone = False

    def __init__(self):
        super().__init__()
        self._config: dict = {}
        self._last_run: float = 0.0
        self._last_snapshot: str = ""

    def initialize(self, config: dict = None) -> bool:
        config = config or {}
        self._config = config
        project_root = config.get("project_root") or str(PROJECT_ROOT)

        if has_refined_version(project_root):
            ver = get_refined_version(project_root)
            logger.info(
                "检测到精炼权重版本: size=%s MB, 时间=%s, pipeline=%s",
                ver.get("refined_size_mb", "?"),
                ver.get("refined_at_iso", "?"),
                ver.get("pipeline", "?"))

        incremental_mode = config.get("incremental_refine", False)
        if incremental_mode:
            self._last_snapshot = smart_snapshot_hash(project_root)
            logger.info("增量精炼模式: 初始快照=%s", self._last_snapshot)

        if config.get("auto_refine_on_shutdown", True):
            self._register_shutdown_hook(config)

        return True

    def _register_shutdown_hook(self, config: dict):
        global _REFINERY_REGISTERED
        if _REFINERY_REGISTERED:
            return
        _REFINERY_REGISTERED = True

        cfg = RefineConfig(
            prune_threshold=config.get("prune_threshold", 0.005),
            prune_percentile=config.get("prune_percentile", 5.0),
            quant_bits=config.get("quant_bits", 16),
            target_size_mb=config.get("target_size_mb", 200),
            source_dirs=list(config.get("source_dirs",
                                         ["data/weights", "data/weights/current"])),
            keep_raw_after_refine=config.get("keep_raw", True),
        )
        project_root = config.get("project_root") or str(PROJECT_ROOT)

        @atexit.register
        def _distill():
            logger.info("系统关闭 → 触发权重精炼...")
            try:
                report = run_refinery(cfg, project_root)
                ver = report.get("version", {})
                logger.info(
                    "精炼完成: %.1f→%.1f MB (-%.1f%%), %.1fs",
                    ver.get("source_size_mb", 0),
                    ver.get("refined_size_mb", 0),
                    ver.get("reduction_total_pct", 0),
                    report.get("total_elapsed_s", 0))
            except Exception as e:
                logger.warning("精炼失败: %s", str(e)[:200])

    def on_post_action(self, result, ctx: PluginContext):
        interval = self._config.get("refine_interval_ticks", 0)

        if interval > 0 and ctx.tick % interval != 0:
            return result

        project_root = self._config.get("project_root") or str(PROJECT_ROOT)

        decision = should_trigger_refine(
            self._config, project_root, self._last_run)

        if not decision.should_run:
            if interval > 0:
                logger.debug("跳过精炼 tick=%d: %s", ctx.tick, decision.reason)
            return result

        incremental_mode = self._config.get("incremental_refine", False)

        if incremental_mode:
            current_snapshot = smart_snapshot_hash(project_root)
            if current_snapshot == self._last_snapshot:
                logger.debug("快照未变，跳过精炼: %s", current_snapshot)
                return result
        else:
            current_snapshot = ""

        l2_threshold = self._config.get("l2_duplicate_threshold", 0.05)
        if l2_threshold > 0:
            refined_dir = Path(project_root) / "data/weights/refined"
            manifest_path = refined_dir / "manifest.json"
            if manifest_path.exists():
                import json as _json
                with open(manifest_path, "r") as f:
                    existing = _json.load(f)
                is_dup, dup_info = is_duplicate_version(
                    existing, project_root, l2_threshold)
                if is_dup:
                    logger.info(
                        "跳过精炼 — 与上一版本相似: %s", dup_info["reason"])
                    return result

        logger.info(
            "智能触发精炼 tick=%d | cron=%s idle=%s backlog=%s | %s",
            ctx.tick, decision.cron_match, decision.idle_match,
            decision.backlog_match, decision.reason)

        try:
            cfg = RefineConfig(
                prune_threshold=self._config.get("prune_threshold", 0.005),
                prune_percentile=self._config.get("prune_percentile", 5.0),
                quant_bits=self._config.get("quant_bits", 16),
                source_dirs=list(self._config.get("source_dirs",
                                                   ["data/weights",
                                                    "data/weights/current"])),
                output_dir=self._config.get("output_dir",
                                              "data/weights/refined"),
            )

            if incremental_mode:
                report = incremental_refine(cfg, project_root)
            else:
                report = run_refinery(cfg, project_root)

            self._last_run = time.time()
            if report.get("status") == "ok":
                self._last_snapshot = current_snapshot or smart_snapshot_hash(
                    project_root)
                ver = report.get("version", {})
                logger.info(
                    "精炼完成: %.1f→%.1f MB (-%.1f%%)",
                    ver.get("source_size_mb",
                            report.get("scan", {}).get("total_mb", 0)),
                    ver.get("refined_size_mb",
                            report.get("phases", [{}])[-1].get(
                                "total_compressed_mb", 0)),
                    ver.get("reduction_total_pct", 0))
        except Exception as e:
            logger.warning("精炼失败: %s", str(e)[:200])

        return result

    def get_stats(self) -> dict:
        project_root = self._config.get("project_root") or str(PROJECT_ROOT)
        scanned = scan_raw_weights(
            self._config.get("source_dirs", ["data/weights"]),
            project_root)
        raw_size = sum(
            Path(project_root, r).stat().st_size
            for r in scanned.values()
            if Path(project_root, r).exists()) / 1e6
        refined_size = 0
        refined_dir = Path(project_root) / "data/weights/refined"
        if refined_dir.exists():
            refined_size = sum(
                f.stat().st_size for f in refined_dir.glob("*.wnpz")) / 1e6

        trigger_test = should_trigger_refine(self._config, project_root, 0)

        return {
            "has_refined": has_refined_version(project_root),
            "raw_files": len(scanned),
            "raw_size_mb": round(raw_size, 2),
            "refined_size_mb": round(refined_size, 2),
            "reduction_pct": round(
                (1 - refined_size / max(raw_size, 0.001)) * 100, 1)
                if raw_size > 0 else 0,
            "last_run": self._last_run,
            "trigger": {
                "should_run": trigger_test.should_run,
                "reason": trigger_test.reason,
                "cron": trigger_test.cron_match,
                "idle": trigger_test.idle_match,
                "backlog": trigger_test.backlog_match,
            },
            "incremental": {
                "enabled": self._config.get("incremental_refine", False),
                "last_snapshot": self._last_snapshot,
            },
        }


def distill_on_shutdown(config: dict = None):
    config = config or {}
    cfg = RefineConfig(
        prune_threshold=config.get("prune_threshold", 0.005),
        quant_bits=config.get("quant_bits", 16),
        source_dirs=list(config.get("source_dirs",
                                     ["data/weights", "data/weights/current"])),
    )
    report = run_refinery(cfg, config.get("project_root") or str(PROJECT_ROOT))
    return report


def load_refined_if_available(project_root: str = None,
                               names: List[str] = None) -> dict:
    project_root = project_root or str(PROJECT_ROOT)
    if not has_refined_version(project_root):
        return {}
    weights = load_refined_weights(project_root, names)
    if weights:
        ver = get_refined_version(project_root)
        logger.info("加载精炼权重: %d 张量, 版本=%s",
                      len(weights), ver.get("refined_at_iso", "?"))
    return weights

