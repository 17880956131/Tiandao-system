# -*- coding: utf-8 -*-
"""辅助报告统一消费通道（AuxReportSink）— P573续 P2 活性修复。

背景：call_specs.yaml 中大量"报告/心跳型"接线（get_summary/get_statistics/
report/tick/check 等）的返回值被写入运行时 state 后无任何消费方（静态审计
verdict=L5断）。本模块为这类接线提供**统一的、配置驱动的**真实消费出口，
禁止为每条报告写单独消费代码（DRY / L0）。

机制（全部同步，由主训练循环驱动；禁止线程，规则 L2）：
  1. RuntimeCallOrchestrator 执行带 ``output_sink: monitor`` 的 spec 后，
     调用 ``AuxReportSink.emit()``；方法返 None（纯 tick/update 内部状态）时
     记为一次心跳事件（heartbeat=true, payload=null），调用本身即被观测。
  2. 非 None 返回值（dict/标量/tuple/tensor/ndarray）经安全序列化后：
     a. 注入的 monitor（鸭子类型 record_aux_report / log_metric）优先消费；
     b. 追加写入 JSONL 文件（懒加载守卫，路径配置化，默认
        logs/metrics/aux_reports.jsonl，落盘失败自动降级为仅日志，不阻断训练）；
     c. 标准库 logging 真实输出一条 INFO（最低优先级，兜底真实消费）；
     d. 内存计数 + 定长环形留痕，snapshot()/stats() 供运行时查询。

纪律：
  - 仅依赖标准库；import 与 __init__ 不做任何 I/O（首次 emit 才建目录/开文件）；
  - 路径全部来自配置（call_specs.yaml 顶级 ``_sink_config``），不硬编码业务路径；
  - 任何异常都被吞为告警，sink 永不影响主训练链路（L6：不伪装、不静默——
    落盘被禁用会显式 WARNING，logger 始终真实输出）。
"""
from __future__ import annotations

import collections
import datetime as _dt
import json
import logging
import os
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Tuple

_logger = logging.getLogger(__name__)

# 默认落盘相对路径（相对项目根）；可被 _sink_config.path 覆盖。
DEFAULT_RELATIVE_PATH = os.path.join("logs", "metrics", "aux_reports.jsonl")
# 内存环形留痕条数上限（防止超长训练无限占内存）。
DEFAULT_MEMORY_RING = 1000
# 安全序列化递归深度与容器宽度上限。
_MAX_DEPTH = 3
_MAX_ITEMS = 20


def _project_root() -> Path:
    """推断项目根：环境变量 > CWD 含 configs > 从本文件向上找。"""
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


def safe_serialize(value: Any, depth: int = 0) -> Any:
    """把任意返回值转成 JSON 可序列化的结构（不改变原值，不 import torch）。

    tensor/ndarray 走鸭子类型（shape/dtype/tolist），未知对象退化为类型名
    与 repr 摘要，保证序列化永不抛异常。
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if depth >= _MAX_DEPTH:
        return f"<{type(value).__name__}>"
    # numpy/torch tensor 鸭子类型（不直接 import，L0 依赖最小化）
    shape = getattr(value, "shape", None)
    if shape is not None and hasattr(value, "dtype"):
        return {
            "_type": type(value).__name__,
            "dtype": str(getattr(value, "dtype", "?")),
            "shape": list(shape) if isinstance(shape, (list, tuple)) else str(shape),
        }
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for i, (k, v) in enumerate(value.items()):
            if i >= _MAX_ITEMS:
                out["_truncated"] = len(value) - _MAX_ITEMS
                break
            out[str(k)] = safe_serialize(v, depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        items = [safe_serialize(v, depth + 1) for v in list(value)[:_MAX_ITEMS]]
        if len(value) > _MAX_ITEMS:
            items.append({"_truncated": len(value) - _MAX_ITEMS})
        return items
    # 普通业务对象（dataclass/命名元组等）：优先 __dict__
    attr_dict = getattr(value, "__dict__", None)
    if isinstance(attr_dict, dict) and attr_dict:
        return {"_type": type(value).__name__,
                "fields": safe_serialize(attr_dict, depth + 1)}
    text = repr(value)
    return text if len(text) <= 120 else text[:117] + "..."


class AuxReportSink:
    """报告/心跳型 call_spec 返回值的统一同步消费通道。

    构造参数（均可由 call_specs.yaml 顶级 ``_sink_config`` 覆盖）：
        output_path: JSONL 落盘路径；None 用默认 logs/metrics/aux_reports.jsonl
        enabled:     总开关（False=只留内存/可注入 monitor，不日志外写）
        jsonl:       是否落盘 JSONL
        monitor:     可选监控对象，鸭子类型 record_aux_report(record) 或
                     log_metric(name, value)，优先级高于文件
        memory_ring: 内存留痕条数
    """

    def __init__(self,
                 output_path: Optional[os.PathLike] = None,
                 enabled: bool = True,
                 jsonl: bool = True,
                 monitor: Any = None,
                 memory_ring: int = DEFAULT_MEMORY_RING):
        self._enabled = bool(enabled)
        self._jsonl_enabled = bool(jsonl)
        self._monitor = monitor
        raw_path = Path(output_path) if output_path else Path(DEFAULT_RELATIVE_PATH)
        if not raw_path.is_absolute():
            raw_path = _project_root() / raw_path
        self._output_path = raw_path
        self._file: Any = None
        self._file_tried = False
        self._counters: Dict[str, int] = collections.Counter()
        self._heartbeats: Dict[str, int] = collections.Counter()
        self._ring: Deque[Dict[str, Any]] = collections.deque(
            maxlen=int(memory_ring))
        self._last_error: Optional[str] = None

    # ── 内部工具 ─────────────────────────────────────────────────────

    def _ensure_file(self) -> bool:
        """懒加载守卫：首次写时才建目录/开文件；失败一次即永久降级。"""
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
            _logger.warning(
                "[aux_sink] JSONL 落盘不可用，降级为仅日志消费: %s (%s)",
                self._output_path, exc)
            return False
        _logger.info("[aux_sink] 辅助报告 JSONL 通道已开启: %s",
                     self._output_path)
        return True

    def _feed_monitor(self, record: Dict[str, Any],
                      payload: Any) -> None:
        if self._monitor is None:
            return
        try:
            if hasattr(self._monitor, "record_aux_report"):
                self._monitor.record_aux_report(record)
            elif hasattr(self._monitor, "log_metric"):
                name = "aux.%s.%s" % (record["module"], record["method"])
                self._monitor.log_metric(name, payload)
        except Exception as exc:  # noqa: BLE001 — 外部 monitor 不允许炸训练
            _logger.warning("[aux_sink] monitor 消费失败: %s", exc)

    def _write_jsonl(self, record: Dict[str, Any]) -> None:
        if not self._jsonl_enabled or not self._ensure_file():
            return
        try:
            self._file.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._file.flush()
        except (OSError, TypeError, ValueError) as exc:
            self._last_error = str(exc)
            _logger.warning("[aux_sink] JSONL 写入失败，本条仅日志消费: %s", exc)

    # ── 对外接口 ─────────────────────────────────────────────────────

    def emit(self, *, stage: str, module: str, method: str,
             step: int, value: Any) -> Dict[str, Any]:
        """消费一次报告/心跳。同步执行，永不抛出（吞异常为告警）。"""
        key = "%s.%s" % (module, method)
        heartbeat = value is None
        record = {
            "ts": _dt.datetime.now().isoformat(timespec="milliseconds"),
            "step": int(step),
            "stage": stage,
            "module": module,
            "method": method,
            "heartbeat": heartbeat,
            "payload": (None if heartbeat else safe_serialize(value)),
        }
        self._counters[key] += 1
        if heartbeat:
            self._heartbeats[key] += 1
        self._ring.append(record)
        if self._enabled:
            self._feed_monitor(record, value)
            self._write_jsonl(record)
            if heartbeat:
                _logger.info("[aux_report] %s tick 已观测 (stage=%s step=%s)",
                             key, stage, step)
            else:
                _logger.info("[aux_report] %s -> %s (stage=%s step=%s)",
                             key, record["payload"], stage, step)
        return record

    def stats(self) -> Dict[str, Any]:
        """累计计数快照（真实暴露口）。"""
        return {
            "enabled": self._enabled,
            "jsonl": self._jsonl_enabled,
            "output_path": str(self._output_path),
            "total": sum(self._counters.values()),
            "heartbeats": sum(self._heartbeats.values()),
            "by_call": dict(self._counters),
            "heartbeat_by_call": dict(self._heartbeats),
            "last_error": self._last_error,
        }

    def snapshot(self, limit: Optional[int] = None) -> list:
        """返回最近的报告记录（定长环形留痕）。"""
        if limit is None:
            return list(self._ring)
        return list(self._ring)[-int(limit):]

    def count_of(self, module: str, method: str) -> int:
        return self._counters.get("%s.%s" % (module, method), 0)

    def close(self) -> None:
        if self._file is not None:
            try:
                self._file.close()
            except OSError as e:
                _logger.debug("close 操作失败: %s", e)
            self._file = None


__all__ = ["AuxReportSink", "safe_serialize", "DEFAULT_RELATIVE_PATH"]
