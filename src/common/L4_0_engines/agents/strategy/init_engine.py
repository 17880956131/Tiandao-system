"""
InitStrategyEngine — 第3层初始化策略引擎
=========================================

从 configs/modules/_init_strategy.yaml 读取策略配置，
驱动并行/异步初始化，并将结果回流到 Layer 2 → Layer 1。

三层回流机制：
  Layer 3 (_init_strategy.yaml)   策略驱动
     ↓  执行结果
  Layer 2 (_system_mount.yaml 等)   子系统状态更新
     ↓  汇总
  Layer 1 (module_integration.yaml)  主系统状态呈现 → 前端

使用方式：
  engine = InitStrategyEngine()
  report = engine.execute(depth_groups, exec_step_fn, post_init_fn)
  # → 返回 InitReport，可供前端/API 读取渲染
"""


from __future__ import annotations

import concurrent.futures
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def _load_yaml(path: str) -> Dict[str, Any]:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# ═══════════════════════════════════════════════════════════
#  数据模型
# ═══════════════════════════════════════════════════════════

@dataclass
class GroupResult:
    """单个深度分组的执行结果"""
    depth: int
    label: str
    mode: str                          # serial | parallel
    ok: int = 0
    failed: int = 0
    skipped: int = 0
    elapsed_ms: float = 0.0
    step_names: List[str] = field(default_factory=list)
    errors: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "depth": self.depth, "label": self.label, "mode": self.mode,
            "ok": self.ok, "failed": self.failed, "skipped": self.skipped,
            "elapsed_ms": self.elapsed_ms, "step_names": self.step_names,
            "errors": self.errors,
        }


@dataclass
class PhaseReport:
    """单阶段报告"""
    phase: str                        # "init" | "model" | "post_init"
    label: str
    mode: str
    ok: int = 0
    failed: int = 0
    elapsed_ms: float = 0.0
    details: List[GroupResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "phase": self.phase, "label": self.label, "mode": self.mode,
            "ok": self.ok, "failed": self.failed, "elapsed_ms": self.elapsed_ms,
            "details": [d.to_dict() for d in self.details],
        }


@dataclass
class InitReportStrategy:
    """顶层报告：L3→L2→L1 回流"""
    version: str = "1.0"
    timestamp: str = ""
    total_ok: int = 0
    total_failed: int = 0
    total_elapsed_ms: float = 0.0
    phases: List[PhaseReport] = field(default_factory=list)

    @property
    def status(self) -> str:
        if self.total_failed == 0 and self.total_ok > 0:
            return "healthy"
        if self.total_failed <= 3:
            return "degraded"
        return "partial"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "timestamp": self.timestamp,
            "total_ok": self.total_ok,
            "total_failed": self.total_failed,
            "total_elapsed_ms": self.total_elapsed_ms,
            "status": self.status,
            "phases": [p.to_dict() for p in self.phases],
        }

    # ── L2→L1 汇总 ──
    def to_layer1(self) -> Dict[str, Any]:
        """生成 Layer 1 (module_integration.yaml) 可用的状态摘要"""
        subsystems = {}
        for phase in self.phases:
            for detail in phase.details:
                target = detail.label
                if target not in subsystems:
                    subsystems[target] = {"ok": 0, "failed": 0, "elapsed_ms": 0}
                subsystems[target]["ok"] += detail.ok
                subsystems[target]["failed"] += detail.failed
                subsystems[target]["elapsed_ms"] += detail.elapsed_ms
        return {
            "system_startup_report": {
                "version": self.version,
                "timestamp": self.timestamp,
                "subsystems": subsystems,
                "total_ok": self.total_ok,
                "total_failed": self.total_failed,
                "total_elapsed_ms": self.total_elapsed_ms,
                "status": self.status,
            }
        }


# ═══════════════════════════════════════════════════════════
#  策略引擎
# ═══════════════════════════════════════════════════════════

# [P-崩溃根治] 补回缺失的类声明：此前 `class InitStrategyEngine:` 声明行丢失，
# 导致 __init__(config_path) 等方法被错误挂到 InitReportStrategy(dataclass) 上，
# 覆盖其生成的 __init__ → InitReportStrategy(version=...) 报 unexpected keyword 'version'。
class InitStrategyEngine:
    """第3层初始化策略引擎

    职责：
    1. 读取 _init_strategy.yaml
    2. 按深度分组 + 并行策略执行
    3. 状态回流 L3→L2→L1
    4. 生成可供前端渲染的 InitReport
    """

    def __init__(self, config_path: str = None):
        if config_path is None:
            import os
            base = os.path.dirname(os.path.abspath(__file__))
            config_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(base))),
                "configs", "modules", "_init_strategy.yaml"
            )
        raw = _load_yaml(config_path)
        self._cfg = raw.get("init_strategy", raw)
        self._global = self._cfg.get("global", {})
        self._depth_cfg: Dict[int, Dict] = {}
        for g in self._cfg.get("depth_groups", []):
            self._depth_cfg[g["depth"]] = g
        self._model_cfg = self._cfg.get("model_architecture", {})
        self._post_init_cfg = self._cfg.get("post_init", {})
        self._schema = self._cfg.get("status_schema", {})

        # 运行时
        self._report_lock = threading.Lock()
        self._phase_reports: List[PhaseReport] = []
        # [P494 修复] 停止事件：主线程超时回退串行后，需通知后台 execute 线程尽快退出，
        # 否则并行初始化线程继续跑，与串行回退重复装配（实测导致胼胝体左右半球被反复覆盖）。
        self._stop_event = threading.Event()

    # ── 取消/停止 ──
    def stop(self) -> None:
        """请求后台 execute 线程尽快停止（Phase A 每深度组检查后提前返回，跳过 B/C）。"""
        self._stop_event.set()

    # ── 主执行入口 ──
    def execute(
        self,
        depth_groups: List[List[Dict[str, Any]]],
        exec_step_fn: Callable[[Dict[str, Any]], None],
        post_init_fn: Optional[Callable[[], None]] = None,
        model_build_fn: Optional[Callable[[], Any]] = None,
        start_time: Optional[float] = None,
        progress_cb: Optional[Callable[[str, int, int, str], None]] = None,
    ) -> InitReportStrategy:
        """执行完整初始化流程

        Args:
            depth_groups: 按依赖深度分组后的步骤列表
            exec_step_fn: 执行单个步骤的函数 fn(step_dict) -> None
            post_init_fn: 后处理钩子 fn() -> None
            model_build_fn: 模型构建 fn() -> Any
            start_time: 启动开始时间
            progress_cb: 进度回调 fn(group_key, done, total, label)

        Returns:
            InitReport — 可供 L1/L2 读取、前端渲染的完整报告
        """
        t_total = start_time or time.time()

        # ── Phase A: 系统模块初始化 ──
        phase_init = self._execute_depth_groups(depth_groups, exec_step_fn, progress_cb)
        self._phase_reports.append(phase_init)
        cancelled = self._stop_event.is_set()

        # ── Phase B: 模型架构装配 ──
        model_ok = 0
        if model_build_fn and not cancelled:
            bt0 = time.time()
            try:
                model_build_fn()
                model_ok = 1
            except Exception as e:
                logger.warning("[InitEngine] 模型装配失败: %s", e)
            model_elapsed = (time.time() - bt0) * 1000
            phase_model = PhaseReport(
                phase="model",
                label=self._model_cfg.get("label", "模型架构"),
                mode=self._model_cfg.get("mode", "serial"),
                ok=model_ok,
                elapsed_ms=model_elapsed,
            )
            self._phase_reports.append(phase_model)

        # ── Phase C: 后处理 ──
        post_ok = 0
        if post_init_fn and not cancelled:
            bt0 = time.time()
            try:
                post_init_fn()
                post_ok = 1
            except Exception as e:
                logger.warning("[InitEngine] 后处理失败: %s", e)
            post_elapsed = (time.time() - bt0) * 1000
            phase_post = PhaseReport(
                phase="post_init",
                label=self._post_init_cfg.get("label", "后处理"),
                mode=self._post_init_cfg.get("mode", "serial"),
                ok=post_ok,
                elapsed_ms=post_elapsed,
            )
            self._phase_reports.append(phase_post)

        # ── 汇总 L3→L2→L1 报告 ──
        total_ok = sum(p.ok for p in self._phase_reports)
        total_failed = sum(p.failed for p in self._phase_reports)
        total_elapsed = (time.time() - t_total) * 1000

        for phase in self._phase_reports:
            total_ok += sum(d.ok for d in phase.details)
            total_failed += sum(d.failed for d in phase.details)

        import datetime
        report = InitReportStrategy(
            version="1.0",
            timestamp=datetime.datetime.now().isoformat(),
            total_ok=total_ok,
            total_failed=total_failed,
            total_elapsed_ms=total_elapsed,
            phases=self._phase_reports,
        )

        # ── L2→L1 状态回流（可选持久化） ──
        self._publish_to_layer1(report)

        return report

    # ── 按深度分组并行执行 ──
    def _execute_depth_groups(
        self,
        depth_groups: List[List[Dict[str, Any]]],
        exec_step_fn: Callable[[Dict[str, Any]], None],
        progress_cb: Optional[Callable[[str, int, int, str], None]] = None,
    ) -> PhaseReport:
        """按深度分组执行所有初始化步骤"""
        phase = PhaseReport(phase="init", label="系统模块初始化", mode="mixed")
        total_ok = 0
        total_failed = 0

        for depth, group in enumerate(depth_groups):
            if not group:
                continue
            # [P494 修复] 已请求停止（主线程超时回退串行）则提前返回，避免并行线程继续装配
            if self._stop_event.is_set():
                phase.ok = total_ok
                phase.failed = total_failed
                return phase

            cfg = self._depth_cfg.get(depth, {})
            label = cfg.get("label", f"depth_{depth}")
            mode = cfg.get("mode", "parallel")
            max_workers = cfg.get("max_workers", 4)
            timeout = cfg.get("timeout_per_step_sec", 30)

            result = GroupResult(depth=depth, label=label, mode=mode)
            bt0 = time.time()

            if mode == "serial" or len(group) == 1:
                for step in group:
                    method = step.get("method", "?")
                    try:
                        exec_step_fn(step)
                        result.ok += 1
                        result.step_names.append(method)
                    except Exception as e:
                        result.failed += 1
                        result.errors.append({"step": method, "error": str(e)[:120]})
                        logger.warning("[InitEngine] %s 失败: %s", method, str(e)[:80])
            else:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=min(len(group), max_workers)
                ) as executor:
                    futures = {}
                    for step in group:
                        if not step.get("method"):
                            continue
                        future = executor.submit(exec_step_fn, step)
                        futures[future] = step.get("method", "?")

                    for future in concurrent.futures.as_completed(futures):
                        name = futures[future]
                        try:
                            future.result(timeout=timeout)
                            result.ok += 1
                            result.step_names.append(name)
                        except Exception as e:
                            result.failed += 1
                            result.errors.append(
                                {"step": name, "error": str(e)[:120]}
                            )
                            logger.warning("[InitEngine] %s 失败: %s", name, str(e)[:80])

            result.elapsed_ms = (time.time() - bt0) * 1000
            result.skipped = len(group) - result.ok - result.failed
            total_ok += result.ok
            total_failed += result.failed

            status_icon = _icon(result)
            logger.info(
                "[InitEngine] %s depth=%d %s: %d ok, %d failed, %.0fms",
                status_icon, depth, label, result.ok, result.failed, result.elapsed_ms,
            )

            if progress_cb:
                total_in_group = len(group)
                progress_cb(f"depth_{depth}", result.ok, total_in_group, label)

            phase.details.append(result)

        phase.ok = total_ok
        phase.failed = total_failed
        return phase

    # ── L2→L1 发布 ──
    def _publish_to_layer1(self, report: InitReportStrategy):
        """将初始化报告写为 JSON，供 Layer 1 和前端读取"""
        try:
            import json, os
            from pathlib import Path
            from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
            data_dir = Path(PROJECT_ROOT) / "data" / "init_reports"
        except Exception as e:
            logger.warning("_publish_to_layer1 执行失败: %s", e)
            from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT as _PR
            data_dir = Path(_PR) / "data" / "init_reports"
        data_dir.mkdir(parents=True, exist_ok=True)

        path = data_dir / "latest_startup_report.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report.to_layer1(), f, indent=2, ensure_ascii=False)
        logger.debug("[InitEngine] L2→L1 状态回流: %s", path)


def _icon(result: GroupResult) -> str:
    if result.failed == 0 and result.ok > 0:
        return "✅"
    if result.failed <= 2:
        return "⚠️"
    return "❌"
# 注：InitStrategyEngine 已是上方真实类，不再需要别名覆盖。
