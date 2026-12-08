# -*- coding: utf-8 -*-
"""
src/common/L2_0_tools/process/shutdown_coordinator.py — 层级化关闭协议（主进程侧）
================================================================================

[P993] 解决真实缺陷：``main.py stop`` 以进程终止为手段停机后，看门狗
（TiandaoWatchdog 计划任务）检测到主进程消失立即拉起新实例，使 stop 沦为
"杀掉→被拉起"循环，无法独立完成停机。

本模块不新建独立进程体系，而是用**文件协议**在主进程与既有看门狗
（scripts/tiandao_watchdog.ps1）之间建立可逐级下发、逐级反馈的关闭链路：

  1. 主进程写 request.json（下发关闭指令），并主动触发一次看门狗（不等计划任务）；
  2. 看门狗写 ack.json（接管），枚举并逐个优雅停止各子进程，
     每个子进程退出写 child_<pid>.json（子进程反馈）；
  3. 全部子进程关闭后看门狗写 complete.json（看门狗汇总反馈给主进程）；
  4. 主进程轮询到 complete.json，执行最终清理后写 done.json（反馈用户/智能助手），
     然后主进程自行退出。

协议目录（主进程与看门狗都能访问）：data/state/shutdown/
  - request.json   主进程 → 看门狗（关闭指令）
  - ack.json       看门狗 → 主进程（已接管）
  - child_<pid>.json  看门狗记录每个子进程关闭反馈
  - complete.json  看门狗 → 主进程（全部子进程已关闭）
  - done.json      主进程 → 用户/智能助手（最终反馈）

安全网：看门狗触发失败或 complete.json 超时未到，主进程走传统优雅停机兜底，
保证停机一定能完成，不产生无限等待。

配置：configs/common/registries/component_registry.yaml 的 layering.shutdown 段
（配置驱动，缺省值见 _DEFAULT_SHUTDOWN_CONFIG，不硬编码业务路径）。
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from common.L5_0_core.path_canon import path_canon

_logger = logging.getLogger("tiandao.shutdown_coord")

# 进程内"停机中"标志：worker client 据此跳过崩溃自动重启（防看门狗杀 worker 后
# 主进程又把它拉起）。模块级全局，进程内立即可见。
_SHUTDOWN_REQUESTED = False
_SEQ = 0

_DEFAULT_SHUTDOWN_CONFIG: Dict[str, Any] = {
    # 总开关：false 时回退到旧的纯进程内优雅停机（零回归闸门）
    "enabled": True,
    # 等待看门狗 complete.json 的总超时（秒）；超时走兜底停机
    "complete_timeout_s": 45.0,
    # 轮询协议文件的间隔（秒）
    "poll_interval_s": 0.5,
    # 看门狗对单个子进程优雅停止的有界等待（秒），超时强杀
    "child_grace_s": 8.0,
}


def is_shutdown_requested() -> bool:
    """供 worker client / 自愈逻辑调用：停机中返回 True，跳过自动重启。"""
    return _SHUTDOWN_REQUESTED


def _load_shutdown_config() -> Dict[str, Any]:
    """读 layering.shutdown 段（与 worker client 同源直接读 yaml，best-effort）。"""
    cfg = dict(_DEFAULT_SHUTDOWN_CONFIG)
    try:
        import yaml as _yaml
        p = os.path.join(path_canon.canonicalize("configs/common/registries"),
                         "component_registry.yaml")
        with open(p, "r", encoding="utf-8") as f:
            lay = (_yaml.safe_load(f) or {}).get("layering") or {}
        seg = lay.get("shutdown") or {}
        for k, v in seg.items():
            if v is not None:
                cfg[k] = v
    except Exception as e:  # noqa: BLE001 — 配置读失败保守用默认值
        _logger.warning("[P993] shutdown 配置读取失败，用默认值: %r", e)
    return cfg


class ShutdownCoordinator:
    """主进程侧层级化关闭协调器（文件协议 + 主动触发看门狗）。"""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self._cfg = config or _load_shutdown_config()
        self._protocol_dir = Path(
            path_canon.canonicalize("data/state/shutdown"))
        self._watchdog_script = Path(
            path_canon.canonicalize("scripts/tiandao_watchdog.ps1"))
        self._request_path = self._protocol_dir / "request.json"
        self._ack_path = self._protocol_dir / "ack.json"
        self._complete_path = self._protocol_dir / "complete.json"
        self._done_path = self._protocol_dir / "done.json"

    # ── 协议文件读写（原子写：先写临时文件再替换，防看门狗读到半截 JSON）──

    def _write_json(self, path: Path, payload: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(str(tmp), str(path))

    def _read_json(self, path: Path) -> Optional[Dict[str, Any]]:
        try:
            if not path.exists():
                return None
            return json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return None

    # ── 第 1 步：下发关闭指令 + 冻结自愈 + 主动触发看门狗 ──

    def begin_shutdown(self, reason: str = "stop") -> bool:
        """设置停机标志、写 request.json、主动触发看门狗。

        返回看门狗是否被成功触发（False 时调用方应直接走兜底停机）。
        """
        global _SHUTDOWN_REQUESTED, _SEQ
        _SHUTDOWN_REQUESTED = True
        _SEQ += 1
        try:
            # 清理上一轮可能残留的反馈文件，避免本轮误读旧 complete
            for p in (self._ack_path, self._complete_path):
                if p.exists():
                    p.unlink()
            self._write_json(self._request_path, {
                "seq": _SEQ,
                "ts": time.time(),
                "main_pid": os.getpid(),
                "reason": reason,
                "child_grace_s": float(self._cfg["child_grace_s"]),
                "project_root": path_canon.canonicalize("."),
            })
            _logger.info("[P993] 已下发关闭指令 request.json main_pid=%d reason=%s",
                         os.getpid(), reason)
        except Exception as e:  # noqa: BLE001
            _logger.warning("[P993] 写 request.json 失败: %r", e)
            return False
        return self._trigger_watchdog()

    def _trigger_watchdog(self) -> bool:
        """主动起一次看门狗脚本（独立隐藏进程，不阻塞主进程）。

        不依赖计划任务的下一次触发，保证停机即时；脚本路径不存在则失败。
        """
        try:
            if not self._watchdog_script.exists():
                _logger.warning("[P993] 看门狗脚本不存在: %s", self._watchdog_script)
                return False
            if sys.platform == "win32":
                subprocess.Popen(
                    ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
                     "-File", str(self._watchdog_script)],
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    close_fds=True,
                )
            else:  # 非 Windows 兜底（本机为 Windows，理论不走）
                subprocess.Popen(["pwsh", "-NoProfile", "-File",
                                  str(self._watchdog_script)], close_fds=True)
            _logger.info("[P993] 已主动触发看门狗: %s", self._watchdog_script)
            return True
        except Exception as e:  # noqa: BLE001
            _logger.warning("[P993] 触发看门狗失败: %r", e)
            return False

    # ── 第 2 步：等待看门狗汇总反馈（complete.json）──

    def wait_for_completion(self) -> Optional[Dict[str, Any]]:
        """轮询 complete.json，超时返回 None（调用方据此走兜底停机）。"""
        deadline = time.time() + float(self._cfg["complete_timeout_s"])
        interval = float(self._cfg["poll_interval_s"])
        ack_seen = False
        while time.time() < deadline:
            if not ack_seen and self._ack_path.exists():
                ack_seen = True
                _logger.info("[P993] 看门狗已接管（ack.json）")
            complete = self._read_json(self._complete_path)
            if complete is not None:
                _logger.info("[P993] 收到看门狗汇总反馈: 子进程关闭 %s/%s",
                             complete.get("children_closed"), complete.get("children_total"))
                return complete
            time.sleep(interval)
        _logger.warning("[P993] 等待 complete.json 超时（%.0fs），走兜底停机",
                        float(self._cfg["complete_timeout_s"]))
        return None

    # ── 第 3 步：主进程最终反馈（done.json）──

    def write_done(self, result: str, summary: Dict[str, Any]) -> None:
        """写 done.json，向用户/智能助手反馈最终停机结果。"""
        try:
            self._write_json(self._done_path, {
                "ts": time.time(),
                "main_pid": os.getpid(),
                "result": result,
                "summary": summary,
            })
            _logger.info("[P993] 已写最终反馈 done.json result=%s", result)
        except Exception as e:  # noqa: BLE001 — 反馈失败不阻断退出
            _logger.warning("[P993] 写 done.json 失败: %r", e)

    # ── 完整编排（高层入口）──

    def coordinate(self, reason: str,
                   finalize: Optional[Callable[[], None]] = None) -> str:
        """执行完整层级化关闭流程。

        Args:
            reason: 停机原因（stop / signal / console）。
            finalize: 收到子进程全关反馈后、主进程退出前的最终清理回调
                      （orch.shutdown、释放 torch、清 PID 锁等）。

        Returns:
            "coordinated" = 看门狗协调成功；"fallback" = 触发/等待失败走兜底。
        """
        if not bool(self._cfg.get("enabled", True)):
            self._safe_finalize(finalize)
            self.write_done("fallback", {"reason": "shutdown_protocol_disabled"})
            return "fallback"
        triggered = self.begin_shutdown(reason)
        complete = self.wait_for_completion() if triggered else None
        if complete is None:
            # 安全网：看门狗未成功编排，主进程自行执行传统优雅停机
            self._safe_finalize(finalize)
            self.write_done("fallback", {
                "reason": reason,
                "watchdog_triggered": triggered,
            })
            return "fallback"
        self._safe_finalize(finalize)
        self.write_done("coordinated", {
            "reason": reason,
            "children_total": complete.get("children_total"),
            "children_closed": complete.get("children_closed"),
            "children_forced": complete.get("children_forced"),
        })
        return "coordinated"

    @staticmethod
    def _safe_finalize(finalize: Optional[Callable[[], None]]) -> None:
        if finalize is None:
            return
        try:
            finalize()
        except Exception as e:  # noqa: BLE001 — 最终清理异常不阻断退出
            _logger.warning("[P993] 最终清理回调异常: %r", e)


def get_shutdown_coordinator() -> ShutdownCoordinator:
    """模块级工厂（每次新建，配置实时读取；不持有跨期状态）。"""
    return ShutdownCoordinator()


def reset_protocol_files() -> bool:
    """启动时清除上一轮停机协议文件（含 request/complete，否则看门狗会一直不拉起）。

    由 start.py 启动早期调用；返回是否清理成功。best-effort，异常不阻断启动。
    """
    try:
        d = Path(path_canon.canonicalize("data/state/shutdown"))
        if not d.exists():
            return True
        for f in d.iterdir():
            if f.is_file():
                f.unlink()
        _logger.info("[P993] 已清除上一轮停机协议文件")
        return True
    except Exception as e:  # noqa: BLE001
        _logger.warning("[P993] 清理停机协议文件失败: %r", e)
        return False
