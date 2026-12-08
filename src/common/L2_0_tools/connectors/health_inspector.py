# -*- coding: utf-8 -*-
"""健康巡检闭环 — 周期主动巡检器 + 版本化快照 + 结构化日志 + 统一上报。

四块接缝（全部同步、由主循环 tick 驱动；禁止线程，与 AuxReportSink 一致）：

1. **周期主动巡检器** :class:`HealthInspector`
   - 配置驱动开关 / 周期（``interval_steps``），``run_if_due(step)`` / ``tick(step)``；
   - 统一遍历 RuntimeCallOrchestrator 的 ``_module_health`` / ``_active_modules`` 与
     external_backend 注册表全部槽位的 ``is_available / degraded / degraded_reason``；
   - 纳入「不抛异常的静默失效」：可用性 False 但不报错、模块从活跃集合掉出；
   - 每个目标探测包 try/except，探测自身抛错记为该目标失败，绝不允许巡检炸主循环。

2. **版本化快照** :class:`HealthSnapshotStore`
   - 每次探测固化为单调递增 ``version`` + ``schema_version`` + 时间戳 + 配置指纹 +
     各目标值（可用性/能力/关键指标/降级原因）；append-only、不覆盖历史；
   - 路径配置化、懒 I/O；内存只留定长环形结构（``max_versions``），不常驻大对象；
   - 提供 ``read(version)`` 与 ``diff(v1, v2)``（新增 / 移除 / 状态变化目标）。

3. **结构化日志联动**：标准库 logging，统一字段
   ``event/target/severity/available/degraded_reason/repair_hint/version/ts``；
   ``repair_hint`` 给可执行修复指向，不堆自由文本；不引入新日志框架。

4. **主动上报**：经 :class:`AuxReportSink` 真实推送——降级/异常项即时 emit（urgent），
   正常项按周期汇总 emit（summary）；urgency 用 record payload 字段表达，不建平行通道。

复用既有接缝（不重造）：
  - AuxReportSink.emit(*, stage, module, method, step, value)；
  - RuntimeCallOrchestrator._module_health / _active_modules / get_report_sink()；
  - external_backend registered_kinds() / build_external_backend() / get_status()。
"""
from __future__ import annotations

import collections
import datetime as _dt
import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

_logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
DEFAULT_RING_VERSIONS = 64
DEFAULT_SNAPSHOT_RELATIVE_PATH = os.path.join("logs", "health", "inspector_snapshots.jsonl")

# 探测来源标记
_SRC_ORCHESTRATOR = "orchestrator"
_SRC_BACKEND = "external_backend"


def _project_root() -> Path:
    """推断项目根（与 AuxReportSink 同策略：环境变量 > CWD 含 configs > 向上找）。"""
    env_root = os.environ.get("TIANDAO_PROJECT_ROOT")
    if env_root and (Path(env_root) / "configs").is_dir():
        return Path(env_root)
    cwd = Path.cwd()
    if (cwd / "configs").is_dir():
        return cwd
    for parent in Path(__file__).resolve().parents:
        if (parent / "configs").is_dir():
            return parent
    return cwd


def stable_config_fingerprint(config: Dict[str, Any]) -> str:
    """配置指纹：排序键 + 标准库哈希，稳定可复现，不引第三方库。"""
    normalized = json.dumps(config, ensure_ascii=False, sort_keys=True,
                            default=str)
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:16]


def unwrap_inspector_config(raw: Any) -> Dict[str, Any]:
    """把路由加载的配置解包成构造器要的扁平 dict。

    兼容 ``inspector:`` 子键嵌套与扁平两种写法；非 dict / 无子键时按原样返回。
    """
    if not isinstance(raw, dict):
        return {}
    nested = raw.get("inspector")
    if isinstance(nested, dict):
        return dict(nested)
    return dict(raw)


def _now_iso() -> str:
    return _dt.datetime.now().isoformat(timespec="milliseconds")


class HealthSnapshotStore:
    """版本化快照存储：内存定长环形 + 懒加载 JSONL 追加镜像。

    内存只保留最近 ``max_versions`` 条完整记录；更早版本按 LRU 淘汰。JSONL 为
    append-only 持久化镜像（首次写入才开文件，落盘失败降级为仅内存/日志，不阻断）。
    """

    def __init__(self, path: Optional[os.PathLike] = None,
                 max_versions: int = DEFAULT_RING_VERSIONS):
        raw_path = Path(path) if path else Path(DEFAULT_SNAPSHOT_RELATIVE_PATH)
        if not raw_path.is_absolute():
            raw_path = _project_root() / raw_path
        self._output_path = raw_path
        self._max_versions = max(1, int(max_versions))
        self._ring: Deque[Dict[str, Any]] = collections.deque(maxlen=self._max_versions)
        self._index: Dict[int, Dict[str, Any]] = {}
        self._file: Any = None
        self._file_tried = False
        self._last_error: Optional[str] = None

    # ── 懒 I/O ────────────────────────────────────────────────────────

    def _ensure_file(self) -> bool:
        if self._file is not None:
            return True
        if self._file_tried:
            return False
        self._file_tried = True
        try:
            self._output_path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(self._output_path, "a", encoding="utf-8")
        except OSError as exc:
            self._last_error = str(exc)
            _logger.warning("[health_inspector] 快照 JSONL 不可用，降级为仅内存: %s (%s)",
                            self._output_path, exc)
            return False
        return True

    def _persist(self, record: Dict[str, Any]) -> None:
        if not self._ensure_file():
            return
        try:
            self._file.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._file.flush()
        except (OSError, TypeError, ValueError) as exc:
            self._last_error = str(exc)
            _logger.warning("[health_inspector] 快照写入失败，本条仅留内存: %s", exc)

    # ── 对外接口 ─────────────────────────────────────────────────────

    def append(self, record: Dict[str, Any]) -> int:
        """固化一条快照记录，返回其 version。"""
        version = int(record["version"])
        # 淘汰被环形挤出的旧版本索引
        if len(self._ring) == self._ring.maxlen:
            evicted = self._ring[0]
            self._index.pop(int(evicted["version"]), None)
        self._ring.append(record)
        self._index[version] = record
        self._persist(record)
        return version

    def read(self, version: int) -> Optional[Dict[str, Any]]:
        """按 version 读取快照。

        先查内存定长环形；未命中则按需流式扫描 JSONL 定位该行，只解析命中行
        返回，不全量载入、不把回读对象常驻进内存索引（规则W 有界）。
        """
        version = int(version)
        cached = self._index.get(version)
        if cached is not None:
            return cached
        return self._read_from_disk(version)

    def _read_from_disk(self, version: int) -> Optional[Dict[str, Any]]:
        """流式扫描持久化镜像定位指定 version；找不到/文件不可用返回 None。"""
        if not self._output_path.exists():
            return None
        try:
            with open(self._output_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except (TypeError, ValueError):
                        continue
                    if int(record.get("version", -1)) == version:
                        return record  # 读完即返，不回写内存索引
        except OSError as exc:
            self._last_error = str(exc)
            _logger.warning("[health_inspector] 快照磁盘回读失败 v%s: %s", version, exc)
        return None

    def versions(self) -> List[int]:
        """当前内存保留的版本号（升序）。"""
        return [int(r["version"]) for r in self._ring]

    def diff(self, v1: int, v2: int) -> Dict[str, List[Any]]:
        """对比两版快照，返回新增 / 移除 / 状态变化目标。

        状态变化判定：available / degraded / reason 任一不同即记为变化。
        """
        r1 = self.read(v1)
        r2 = self.read(v2)
        if r1 is None or r2 is None:
            raise KeyError(f"快照版本不可用: {v1} 或 {v2}")
        t1: Dict[str, Any] = r1["targets"]
        t2: Dict[str, Any] = r2["targets"]

        added = sorted(set(t2) - set(t1))
        removed = sorted(set(t1) - set(t2))
        changed: List[Dict[str, Any]] = []
        for target in sorted(set(t1) & set(t2)):
            before = t1[target]
            after = t2[target]
            if (before.get("available") != after.get("available")
                    or before.get("degraded") != after.get("degraded")
                    or before.get("reason") != after.get("reason")):
                changed.append({
                    "target": target,
                    "before": {
                        "available": before.get("available"),
                        "degraded": before.get("degraded"),
                        "reason": before.get("reason"),
                    },
                    "after": {
                        "available": after.get("available"),
                        "degraded": after.get("degraded"),
                        "reason": after.get("reason"),
                    },
                })
        return {"added": added, "removed": removed, "changed": changed}

    def stats(self) -> Dict[str, Any]:
        return {
            "retained_versions": len(self._ring),
            "max_versions": self._max_versions,
            "output_path": str(self._output_path),
            "last_error": self._last_error,
        }

    def close(self) -> None:
        if self._file is not None:
            try:
                self._file.close()
            except OSError as exc:
                _logger.debug("[health_inspector] 关闭快照文件失败: %s", exc)
            self._file = None


class HealthInspector:
    """周期主动巡检器：编排器模块 + 外部后端健康探测 → 快照 → 日志 → 上报。

    构造参数（全部配置驱动，禁止硬编码业务阈值）：
        config: 配置字典，支持字段
            enabled: 总开关（默认 True）
            interval_steps: 巡检周期（tick 步数，默认 1）
            max_versions: 内存快照环形上限（默认 64）
            snapshot_path: 快照 JSONL 路径（None 用默认）
            backend_kinds: 纳入巡检的后端 kind 白名单；None = 注册表全部
            emit_summary: 每轮是否汇总 emit（默认 True）
        orchestrator: RuntimeCallOrchestrator 实例（可选）
        sink: AuxReportSink 实例（可选；缺省取 orchestrator.get_report_sink()，
            再缺省按配置懒构造默认 sink）
        backends: 可选，{kind: 已实例化后端} 直连注入；缺省按注册表懒构造并缓存。
        backend_builder: 可选，注入构造函数 (kind) -> 后端实例，便于测试隔离。
    """

    def __init__(self,
                 config: Optional[Dict[str, Any]] = None,
                 orchestrator: Any = None,
                 sink: Any = None,
                 backends: Optional[Dict[str, Any]] = None,
                 backend_builder: Any = None):
        cfg = dict(config or {})
        self._enabled = bool(cfg.get("enabled", True))
        self._interval_steps = max(1, int(cfg.get("interval_steps", 1)))
        self._orchestrator = orchestrator
        self._explicit_backends = dict(backends or {})
        self._backend_builder = backend_builder
        self._backend_cache: Dict[str, Any] = {}
        self._backend_kinds: Optional[List[str]] = cfg.get("backend_kinds")
        self._summary_enabled = bool(cfg.get("emit_summary", True))
        self._probe_orch_enabled = bool(cfg.get("probe_orchestrator", True))
        self._probe_backends_enabled = bool(cfg.get("probe_backends", True))
        # 数值指标门控（默认关；按配置开启，不堆砌用不到的指标）
        self._track_latency = bool(cfg.get("track_probe_latency", False))
        self._track_streak = bool(cfg.get("track_failure_streak", False))
        # 跨探测连续失败计数：键为目标 id，值为连续失败次数；成功清零。
        # 目标集合 = 注册表/编排器有限槽位，结构按目标有界，不无限增长。
        self._failure_streak: Dict[str, int] = {}

        self._config_fingerprint = stable_config_fingerprint(cfg)
        self._store = HealthSnapshotStore(
            path=cfg.get("snapshot_path"),
            max_versions=int(cfg.get("max_versions", DEFAULT_RING_VERSIONS)),
        )
        self._sink = sink
        self._step: int = 0
        self._last_run_step: Optional[int] = None

    # ── 配置 / 周期判定 ───────────────────────────────────────────────

    def run_if_due(self, step: int) -> bool:
        """是否到巡检周期：开关开启 且 距上次巡检步数 >= interval_steps。"""
        if not self._enabled:
            return False
        if self._last_run_step is None:
            return True
        return int(step) - self._last_run_step >= self._interval_steps

    @staticmethod
    def _elapsed_ms(t0: float) -> float:
        return round((time.perf_counter() - t0) * 1000.0, 3)

    # ── 探测 ─────────────────────────────────────────────────────────

    def _repair_hint(self, source: str, target: str,
                     probe_error: bool, active: Optional[bool],
                     kind: Optional[str] = None) -> str:
        """可执行修复指向（确定性规则，不堆自由文本）。"""
        if probe_error:
            return (f"检查后端/模块 {target} 的可用性方法与构造参数；"
                    f"捕获异常见 reason，必要时查 external_backend 注册表装配")
        if source == _SRC_ORCHESTRATOR:
            if active is False:
                return (f"模块 {target} 运行期掉线/未装配：查看上一阶段调用异常栈，"
                        f"经注册表重新解析/重激活；确认 call_specs 状态 active")
            return f"检查模块 {target} 装配与注册表解析 registry.resolve({target})"
        label = kind or target
        return (f"检查后端 kind={label} 的第三方依赖/合规权重/配置；"
                f"参考 external_backend 注册表 build_external_backend")

    def _probe_orchestrator(self) -> Dict[str, Dict[str, Any]]:
        targets: Dict[str, Dict[str, Any]] = {}
        orch = self._orchestrator
        if orch is None:
            return targets
        health_view = getattr(orch, "get_module_health_view", None)
        active_check = getattr(orch, "is_module_active", None)
        if not callable(health_view):
            return targets
        health = dict(health_view() or {})
        for key, state in health.items():
            _t0 = time.perf_counter()
            try:
                available, reason = state
                available = bool(available)
                if callable(active_check):
                    is_active = bool(active_check(key))
                else:
                    is_active = True  # 无法判定活跃性时不误报静默掉线
                # 静默失效：健康登记为可用，但已从活跃集合掉出
                silent_drop = available and not is_active
                degraded = (not available) or silent_drop
                if silent_drop:
                    reason = "模块从活跃集合掉出（静默失效）"
                metrics: Dict[str, Any] = {"active": is_active}
                if self._track_latency:
                    metrics["probe_latency_ms"] = self._elapsed_ms(_t0)
                targets[key] = {
                    "source": _SRC_ORCHESTRATOR,
                    "available": available and not silent_drop,
                    "degraded": degraded,
                    "reason": str(reason or ""),
                    "degraded_reason": str(reason or ""),
                    "active": is_active,
                    "capabilities": {},
                    "probe_error": False,
                    "metrics": metrics,
                }
            except Exception as exc:  # noqa: BLE001 — 单目标异常不炸巡检
                targets[key] = self._failed_target(_SRC_ORCHESTRATOR, key, exc)
        return targets

    def _resolve_backend_instance(self, kind: str) -> Any:
        if kind in self._explicit_backends:
            return self._explicit_backends[kind]
        if kind in self._backend_cache:
            return self._backend_cache[kind]
        if self._backend_builder is not None:
            instance = self._backend_builder(kind)
        else:
            from common.L3_0_base.base.external_backend import build_external_backend
            instance = build_external_backend({"kind": kind, "enabled": True})
        self._backend_cache[kind] = instance
        return instance

    def _probe_backends(self) -> Dict[str, Dict[str, Any]]:
        targets: Dict[str, Dict[str, Any]] = {}
        try:
            from common.L3_0_base.base.external_backend import registered_kinds
            # 非空列表 = 白名单；None 或空列表 = 注册表全部槽位（与 yaml 注释一致）
            if self._backend_kinds:
                kinds = list(self._backend_kinds)
            else:
                kinds = registered_kinds()
        except Exception as exc:  # noqa: BLE001 — 注册表不可用不炸巡检
            _logger.warning("[health_inspector] 读取后端注册表失败: %s", exc)
            kinds = []
        # 直连注入的后端即使不在白名单/注册表也纳入探测
        for kind in self._explicit_backends:
            if kind not in kinds:
                kinds.append(kind)

        for kind in kinds:
            target_id = f"backend:{kind}"
            _t0 = time.perf_counter()
            try:
                instance = self._resolve_backend_instance(kind)
                if instance is None:
                    targets[target_id] = self._failed_target(
                        _SRC_BACKEND, target_id,
                        RuntimeError("后端实例未装配（build 返回 None）"))
                    continue
                status: Dict[str, Any] = {}
                if hasattr(instance, "get_status"):
                    status = dict(instance.get_status() or {})
                if status:
                    available = bool(status.get("available"))
                else:
                    available = bool(instance.is_available())
                degraded = bool(status.get("degraded", not available))
                degraded_reason = str(status.get("degraded_reason")
                                      or getattr(instance, "degraded_reason", lambda: "")() or "")
                caps = status.get("capabilities")
                if caps is None and hasattr(instance, "get_capabilities"):
                    caps = instance.get_capabilities()
                capabilities = dict(caps or {})
                metrics: Dict[str, Any] = {"backend_kind": kind}
                if self._track_latency:
                    metrics["probe_latency_ms"] = self._elapsed_ms(_t0)
                targets[target_id] = {
                    "source": _SRC_BACKEND,
                    "available": available,
                    "degraded": degraded,
                    "reason": degraded_reason,
                    "degraded_reason": degraded_reason,
                    "active": None,
                    "capabilities": capabilities,
                    "probe_error": False,
                    "metrics": metrics,
                }
            except Exception as exc:  # noqa: BLE001
                targets[target_id] = self._failed_target(_SRC_BACKEND, target_id, exc)
        return targets

    @staticmethod
    def _failed_target(source: str, target: str, exc: Exception) -> Dict[str, Any]:
        return {
            "source": source,
            "available": False,
            "degraded": True,
            "reason": f"探测异常: {type(exc).__name__}: {exc}",
            "degraded_reason": f"探测异常: {type(exc).__name__}: {exc}",
            "active": None,
            "capabilities": {},
            "probe_error": True,
            "metrics": {},
        }

    def _collect(self) -> Dict[str, Dict[str, Any]]:
        targets: Dict[str, Dict[str, Any]] = {}
        if self._probe_orch_enabled:
            targets.update(self._probe_orchestrator())
        if self._probe_backends_enabled:
            targets.update(self._probe_backends())
        return targets

    def _update_failure_streak(self, targets: Dict[str, Dict[str, Any]]) -> None:
        """维护跨探测连续失败计数；健康目标清零。仅在门控开启时写入 metrics。"""
        if not self._track_streak:
            return
        for target, rec in targets.items():
            failed = bool(rec["probe_error"] or rec["degraded"] or not rec["available"])
            streak = self._failure_streak.get(target, 0)
            streak = streak + 1 if failed else 0
            self._failure_streak[target] = streak
            rec["metrics"]["consecutive_failures"] = streak

    # ── 日志 / 上报 ────────────────────────────────────────────────────

    def _log_event(self, *, event: str, target: str, severity: str,
                   available: bool, degraded_reason: str, repair_hint: str,
                   version: int) -> None:
        fields = {
            "event": event,
            "target": target,
            "severity": severity,
            "available": available,
            "degraded_reason": degraded_reason,
            "repair_hint": repair_hint,
            "version": version,
            "ts": _now_iso(),
        }
        if severity in ("ERROR", "WARNING"):
            _logger.warning("[health_inspector] %s", fields)
        else:
            _logger.info("[health_inspector] %s", fields)

    def _resolve_sink(self) -> Any:
        if self._sink is not None:
            return self._sink
        if self._orchestrator is not None:
            self._sink = self._orchestrator.get_report_sink()
        if self._sink is None:
            try:
                from common.L2_0_tools.connectors.aux_report_sink import AuxReportSink
                self._sink = AuxReportSink()
            except Exception as exc:  # noqa: BLE001 — 无 sink 不阻断巡检
                _logger.warning("[health_inspector] 默认 sink 构造失败: %s", exc)
                self._sink = None
        return self._sink

    def _emit_target(self, target: str, record: Dict[str, Any],
                     step: int, version: int, urgency: str) -> None:
        sink = self._resolve_sink()
        if sink is None:
            return
        payload = {
            "urgency": urgency,
            "target": target,
            "available": record["available"],
            "degraded": record["degraded"],
            "degraded_reason": record["degraded_reason"],
            "repair_hint": self._repair_hint(
                record["source"], target, record["probe_error"], record["active"],
                kind=record["metrics"].get("backend_kind")),
            "version": version,
            "metrics": record["metrics"],
        }
        method = "failed" if record["probe_error"] else "degraded"
        try:
            sink.emit(stage="health", module=record["source"], method=method,
                      step=step, value=payload)
        except Exception as exc:  # noqa: BLE001 — sink 异常不炸主循环
            _logger.warning("[health_inspector] 上报目标 %s 失败: %s", target, exc)

    def _emit_summary(self, step: int, version: int,
                       targets: Dict[str, Dict[str, Any]],
                       summary: Dict[str, int]) -> None:
        if not self._summary_enabled:
            return
        sink = self._resolve_sink()
        if sink is None:
            return
        payload = {
            "urgency": "summary",
            "version": version,
            "summary": summary,
            "targets": {k: {"available": v["available"], "degraded": v["degraded"]}
                        for k, v in targets.items()},
        }
        try:
            sink.emit(stage="health", module="inspector", method="summary",
                      step=step, value=payload)
        except Exception as exc:  # noqa: BLE001
            _logger.warning("[health_inspector] 汇总上报失败: %s", exc)

    # ── 主入口 ───────────────────────────────────────────────────────

    def inspect(self, step: int) -> Dict[str, Any]:
        """立即执行一次巡检（忽略周期判定），固化快照并上报。"""
        targets = self._collect()
        self._update_failure_streak(targets)
        available_count = sum(1 for t in targets.values() if t["available"])
        degraded_count = sum(1 for t in targets.values() if t["degraded"])
        failed_count = sum(1 for t in targets.values() if t["probe_error"])
        summary = {
            "total": len(targets),
            "available": available_count,
            "degraded": degraded_count,
            "failed": failed_count,
        }
        version = self._next_version()
        record = {
            "version": version,
            "schema_version": SCHEMA_VERSION,
            "ts": _now_iso(),
            "config_fingerprint": self._config_fingerprint,
            "summary": summary,
            "targets": targets,
        }
        self._store.append(record)

        # 降级/异常项即时上报（urgent）；修复指向随记录附带
        for target, rec in targets.items():
            if rec["degraded"] or rec["probe_error"]:
                hint = self._repair_hint(
                    rec["source"], target, rec["probe_error"], rec["active"],
                    kind=rec["metrics"].get("backend_kind"))
                severity = "ERROR" if rec["probe_error"] else "WARNING"
                self._log_event(event="degraded" if not rec["probe_error"] else "probe_error",
                                target=target, severity=severity,
                                available=rec["available"],
                                degraded_reason=rec["degraded_reason"],
                                repair_hint=hint, version=version)
                self._emit_target(target, rec, step, version, "urgent")
            else:
                self._log_event(event="healthy", target=target, severity="INFO",
                                available=True, degraded_reason="",
                                repair_hint="", version=version)

        self._emit_summary(step, version, targets, summary)
        self._last_run_step = int(step)
        return record

    def _next_version(self) -> int:
        versions = self._store.versions()
        return (max(versions) + 1) if versions else 1

    def tick(self, step: int) -> Optional[Dict[str, Any]]:
        """主循环驱动入口：到点才巡检，未到点返回 None。"""
        self._step = int(step)
        if not self.run_if_due(step):
            return None
        return self.inspect(step)

    # ── 观测口 ────────────────────────────────────────────────────────

    def snapshot_store(self) -> HealthSnapshotStore:
        return self._store

    def config_fingerprint(self) -> str:
        return self._config_fingerprint

    def close(self) -> None:
        self._store.close()


__all__ = [
    "HealthInspector",
    "HealthSnapshotStore",
    "stable_config_fingerprint",
    "SCHEMA_VERSION",
]
