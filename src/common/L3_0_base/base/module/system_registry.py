# -*- coding: utf-8 -*-
"""
系统单例注册表 — 打破循环依赖的共享底层模块

所有需要获取 TiandaoSystem / StreamServer 等单例的模块，
都从这里获取，而不是互相 import，从而消除循环依赖。

用法:
    from common.L3_0_base.base.module.system_registry import get_system, set_system
    system = get_system()
    set_system(system)
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Dict, Optional

_system_singleton: Optional[Any] = None
_stream_server_singleton: Optional[Any] = None
_orchestrator_singleton: Optional[Any] = None
_integration_orchestrator_singleton: Optional[Any] = None

# [P1037/P496§12.8] boot 装配相位信号槽：Flask 端点先于全脑装配 ~2-3 分钟可达，
# 健康探针在窗口期看到 system=None 会误判 whole_brain=unavailable。这里由
# scripts/start.py 真实启动路径打点（Flask 启动前 mark_boot_started，装配成功/失败
# 后 mark_boot_succeeded/failed），health_response 据此输出 ready/booting/unavailable
# 三态，区分"尚未装配"与"装配失败/未启动"。L8：任何打点/读取异常绝不抛出。
_boot_lock = threading.Lock()
_boot_state: Dict[str, Any] = {
    "state": "not_started",      # not_started | booting | succeeded | failed
    "phase": None,               # 当前/最后相位名（真实，非 mock）
    "started_at": None,           # boot 开始 epoch 秒
    "succeeded_at": None,
    "failed_at": None,
    "reason": None,              # failed 时的真实原因
}
# [P496§12.9] boot 完成通知：start 一次（clear），succeeded/failed 即 set。
# brain_serving 在 booting 窗口对 POST 用 evt.wait() 阻塞等待，多请求共享同一 Event、
# 不忙等不烧 CPU；装配完成即唤醒命中 whole_brain，避免窗口期立即降级 provider。
_boot_completion_event = threading.Event()


import logging
_logger = logging.getLogger(__name__)
def get_boot_completion_event():
    """返回 boot 完成通知 Event（L8 安全：取不到返回 None，调用方兜底）。"""
    try:
        return _boot_completion_event
    except Exception:  # noqa: BLE001
        return None


def mark_boot_started(phase: str = "start") -> None:
    """标记全脑装配已开始（须在 Flask 开始对外服务之前调用）。"""
    try:
        with _boot_lock:
            _boot_state.update({"state": "booting", "phase": str(phase)[:80],
                                "started_at": time.time(), "reason": None})
        _boot_completion_event.clear()
    except Exception as e:
        _logger.debug("mark_boot_started 操作失败: %s", e)


def mark_boot_succeeded(phase: str = "ready") -> None:
    """标记装配成功且 system 已注册（health 应判 ready）。"""
    try:
        with _boot_lock:
            _boot_state.update({"state": "succeeded", "phase": str(phase)[:80],
                                "succeeded_at": time.time(), "reason": None})
        _boot_completion_event.set()
    except Exception as e:
        _logger.debug("mark_boot_succeeded 操作失败: %s", e)


def mark_boot_failed(reason: str = "") -> None:
    """标记装配失败（写真实原因，供 health 区分 failed vs not_started）。"""
    try:
        with _boot_lock:
            _boot_state.update({"state": "failed", "failed_at": time.time(),
                                "reason": str(reason)[:300] or "unknown"})
        _boot_completion_event.set()
    except Exception as e:
        _logger.debug("mark_boot_failed 操作失败: %s", e)


def get_boot_state() -> Dict[str, Any]:
    """读取 boot 相位快照（只读，带 elapsed_s 实时耗时）。"""
    try:
        with _boot_lock:
            out = dict(_boot_state)
        if out.get("started_at"):
            out["elapsed_s"] = round(time.time() - float(out["started_at"]), 1)
        return out
    except Exception:  # noqa: BLE001 — L8：读取降级，不抛
        return {"state": "not_started", "error": "unavailable"}

# [P1023-P3] 统一调度器运行态证据源：SystemOrchestrator.run_forever 的时间驱动心跳
# （data/states/heartbeat.jsonl，每 interval_sec 一行 ts/pid/tick）——独立于 tiandao.log，
# 保证"注册了"与"在调度"可被同一进程/跨进程两种视角判定（见下方快照函数）。
_ORCH_HEARTBEAT_REL = "data/states/heartbeat.jsonl"
_ORCH_MAX_TICK_AGE_S = 180.0        # 循环体含 think 前向，实测 tick 间隔可达 10s+
_ORCH_MAX_HEARTBEAT_AGE_S = 120.0   # 心跳 interval_sec=10，留 12 倍余量防误判


def get_system() -> Optional[Any]:
    """获取 TiandaoSystem 单例"""
    return _system_singleton


def set_system(system: Any) -> None:
    """注册 TiandaoSystem 单例（启动时调用）"""
    global _system_singleton
    _system_singleton = system


def get_stream_server() -> Optional[Any]:
    """获取 StreamServer 单例"""
    return _stream_server_singleton


def set_stream_server(server: Any) -> None:
    """注册 StreamServer 单例（启动时调用）"""
    global _stream_server_singleton
    _stream_server_singleton = server


def get_orchestrator() -> Optional[Any]:
    """获取 SystemOrchestrator 单例"""
    return _orchestrator_singleton


def set_orchestrator(orch: Any) -> None:
    """注册 SystemOrchestrator 单例（启动时调用）"""
    global _orchestrator_singleton
    _orchestrator_singleton = orch


def get_integration_orchestrator() -> Optional[Any]:
    """获取 IntegrationOrchestrator 单例"""
    return _integration_orchestrator_singleton


def set_integration_orchestrator(orch: Any) -> None:
    """注册 IntegrationOrchestrator 单例（启动时调用）"""
    global _integration_orchestrator_singleton
    _integration_orchestrator_singleton = orch


# ─────────────────────────────────────────────────────────────────────────────
# [P1023-P3] 统一调度器运行态快照 —— "注册了" ≠ "在调度"
#
# 背景（P1023-P3 2026-11-10 运行进程实测）：`/api/brain/status` 的 `orchestrator_ready` 在 P1023 里由
# `get_whole_brain_trainer() is not None` 兜底，只证明"训练引擎可达"，不证明统一
# 调度器在跑。真正在调度的是 SystemOrchestrator.run_forever（scripts/start.py 装配后
# 进入的持续循环），其运行证据 = 循环标志 + _cognitive_tick 递增 + 心跳文件新鲜。
#
# 判定来源按可信度降级（L8：任何探测异常绝不抛出，只降级 running=False）：
#   1) 进程内单例：registry 里已有 SystemOrchestrator → 问它自己的 runtime_status()
#      （最权威：循环标志/tick 龄/心跳龄三证齐全）
#   2) 单例存在但对象无 runtime_status()（旧构建/被 mock）→ 读心跳文件做跨进程判定
#   3) 单例缺失（路由进程与调度器分离部署）→ 读共享心跳文件 + 校验 pid 存活
# ─────────────────────────────────────────────────────────────────────────────

def _orch_heartbeat_path(override: Optional[str] = None) -> str:
    if override:
        return override
    try:
        from common.L1_0_definitions.constants.path_constants import resolve
        return str(resolve(_ORCH_HEARTBEAT_REL))
    except Exception:  # noqa: BLE001 — 路径解析失败→按项目根兜底
        root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))
        return os.path.join(root, "data", "states", "heartbeat.jsonl")


def _read_last_heartbeat(path: str) -> Dict[str, Any]:
    """从文件尾反向读取心跳最后一条有效 JSON 行（避免整文件载入——文件按天增长）。"""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 8192))
            raw = f.read()
        for line in reversed(raw.splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line.decode("utf-8", errors="ignore"))
            except Exception:  # noqa: BLE001 — 尾部可能是半行
                continue
            if isinstance(rec, dict):
                return rec
    except Exception as e:
        _logger.debug("_read_last_heartbeat 操作失败: %s", e)
    return {}


def _pid_alive(pid: Any) -> bool:
    try:
        import psutil
        p = psutil.Process(int(pid))
        return bool(p.is_running()) and p.status() != psutil.STATUS_ZOMBIE
    except Exception:  # noqa: BLE001 — pid 不存在/无权限→判定非存活
        return False


def _probe_orchestrator_heartbeat(
    heartbeat_path: Optional[str] = None,
    max_heartbeat_age_s: float = _ORCH_MAX_HEARTBEAT_AGE_S,
) -> Dict[str, Any]:
    """跨进程运行态判定：心跳文件末条 ts/pid 新鲜且 pid 存活。

    时间口径取文件 mtime（写入方落盘即更新，不受读写进程时区/时钟格式影响），
    末条记录仅提供 pid/tick 证据。"""
    path = _orch_heartbeat_path(heartbeat_path)
    now = time.time()
    out: Dict[str, Any] = {
        "running": False, "source": "heartbeat_file", "pid": None, "tick": None,
        "heartbeat_age_s": None, "last_tick_age_s": None, "forever_active": None,
        "evidence": "heartbeat_file_missing", "error": None, "path": path,
    }
    try:
        if not os.path.exists(path):
            return out
        age = now - os.path.getmtime(path)
        rec = _read_last_heartbeat(path)
        pid = rec.get("pid")
        tick = rec.get("tick")
        alive = _pid_alive(pid) if pid is not None else False
        stale = age > float(max_heartbeat_age_s)
        out.update({
            "pid": int(pid) if pid is not None else None,
            "tick": int(tick) if tick is not None else None,
            "heartbeat_age_s": round(age, 3),
            "last_tick_age_s": round(age, 3),  # 心跳按 tick 节奏写，mtime≈最后 tick 龄
            "pid_alive": alive,
        })
        if alive and not stale:
            out["running"] = True
            out["evidence"] = (
                f"heartbeat_file fresh age={age:.1f}s pid={pid} tick={tick}")
        else:
            out["evidence"] = (
                f"heartbeat_file stale_or_dead age={age:.1f}s "
                f"pid={pid} alive={alive} tick={tick}")
    except Exception as e:  # noqa: BLE001 — L8
        out["error"] = str(e)[:200]
    return out


def get_orchestrator_runtime_status(
    max_tick_age_s: float = _ORCH_MAX_TICK_AGE_S,
    max_heartbeat_age_s: float = _ORCH_MAX_HEARTBEAT_AGE_S,
    heartbeat_path: Optional[str] = None,
) -> Dict[str, Any]:
    """[P1023-P3] 统一调度器真实运行态快照（供 `/api/brain/status` 等只读消费）。

    Returns（稳定 schema）::

        {"running": bool,            # 真在调度（tick/心跳证据成立）
         "source": str,              # in_process | in_process_heartbeat | heartbeat_file
         "type": str, "pid": int, "tick": int,
         "last_tick_age_s": float, "heartbeat_age_s": float,
         "forever_active": bool|None, "uptime_s": float|None,
         "evidence": str, "error": str|None}

    诚实边界：source=heartbeat_file 只证明"有一条新鲜心跳且写它的进程活着"，
    不证明该进程内调度的具体组件集；需要组件级证据时读 tick 计数与
    offload 调度器（/api/offload/status）交叉验证。
    """
    orch = _orchestrator_singleton
    if orch is not None:
        # 1) 进程内最权威：对象自己的运行态
        try:
            fn = getattr(orch, "runtime_status", None)
            if callable(fn):
                rt = fn()
                if isinstance(rt, dict):
                    rt.setdefault("source", "in_process")
                    rt.setdefault("type", type(orch).__name__)
                    rt.setdefault("error", None)
                    rt["running"] = bool(rt.get("running", False))
                    return rt
        except Exception as e:  # noqa: BLE001 — L8：探测失败降级
            probe_err = str(e)[:200]
        else:
            probe_err = None
        # 2) 旧构建/被 mock 的对象没有 runtime_status()：用共享心跳兜底，
        #    但带上单例类型证据，不把心跳冒充"对象内 tick"。
        hb = _probe_orchestrator_heartbeat(heartbeat_path, max_heartbeat_age_s)
        hb["source"] = "in_process_heartbeat"
        hb["type"] = type(orch).__name__
        hb["singleton_present"] = True
        if probe_err:
            hb["error"] = probe_err
        return hb
    # 3) 单例缺失（分离部署/未装配）：跨进程心跳兜底
    return _probe_orchestrator_heartbeat(heartbeat_path, max_heartbeat_age_s)

