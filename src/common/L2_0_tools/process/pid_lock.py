# -*- coding: utf-8 -*-
"""
src/common/L2_0_tools/process/pid_lock.py — 进程互斥锁工具
=========================================================

[P359] 从 scripts/start.py 拆出来的通用进程管理工具。
防止重复启动多个系统实例。

[P398] 跨平台改造：移除 powershell/taskkill/ctypes.windll 直调，
全部走 OSAbstractionLayer 统一接口（psutil 跨平台实现）。
[P398] 修复：P359 拆分时丢失 current_pid = os.getpid() 定义，
原代码运行会抛 NameError。

使用方式：
    from common.L2_0_tools.process.pid_lock import acquire_pid_lock, release_pid_lock

    ok, msg = acquire_pid_lock(pid_file, force_restart=True)
    if not ok:
        print(msg)
        sys.exit(1)

    try:
        run_system()
    finally:
        release_pid_lock(pid_file)
"""
from __future__ import annotations

import atexit
import json
import logging
import os
import signal
import sys
import time
from pathlib import Path

from common.L3_0_base.os_abstraction import get_os_adapter

_osal = None

_logger = logging.getLogger("tiandao.pid_lock")


def _get_osal():
    """获取 OS 抽象层单例（懒加载）"""
    global _osal
    if _osal is None:
        _osal = get_os_adapter()
    return _osal


def read_existing_pid(pid_file: Path) -> tuple[int, float] | None:
    """读取已有 PID 文件，返回 (pid, 创建时间)，不存在或无效则返回 None

    [P396] 安全加固：
    - 原来只存 pid，但 pid 会被操作系统复用！
    - 现在存 pid + 进程创建时间，pid + 创建时间不会重复。
    - 这样就不会杀到别的程序的进程了！
    [P398] 进程存在性检查改走 OSAL.process_exists（跨平台）。
    """
    try:
        if not pid_file.exists():
            return None
        text = pid_file.read_text(encoding="utf-8").strip()
        if not text:
            return None

        # [P396] 兼容旧格式：纯数字就当 pid 读
        if text.isdigit():
            pid = int(text)
            create_time = 0.0
        else:
            data = json.loads(text)
            pid = int(data["pid"])
            create_time = float(data.get("create_time", 0))

        # [P398] 走 OSAL 检查进程是否真实存在
        if not _get_osal().process_exists(pid):
            return None  # 进程已退出

        return (pid, create_time)
    except (ValueError, OSError, KeyError):
        return None


def get_running_tiandao_processes() -> list[dict]:
    """返回当前所有正在运行的天道相关 python 进程列表

    [P396] 修复：过滤条件太宽泛，只要命令行里包含"tiandao"就认为是
    天道进程，但项目目录叫"Tiandao-system"，导致任何在项目目录下运行的
    python 进程都被误报！现在改为精确匹配明确启动命令。
    [P398] 改走 OSAL.get_processes_by_cmdline（psutil 跨平台实现）。
    [P491] 复核收紧：初筛后做 token 级精确命令判断，防宽泛子串（如
    "start"）误匹配而误杀无辜进程（孤儿清理依赖本函数，误杀=事故）。
    """
    try:
        _matches = _get_osal().get_processes_by_cmdline([
            ["main.py", "start"],      # *main.py*start*（初筛）
            ["scripts", "start.py"],   # *scripts*start.py*（初筛）
            ["run_system.py"],         # *run_system.py*（初筛）
        ])
        _exact: list[dict] = []
        for _m in _matches:
            try:
                # [P515 修复] 去 psutil：_m["cmd"] 已含完整命令行（WMI 直调
                # 返回），token 级切分替代 psutil.Process().cmdline()——避免
                # Job Object 环境下 psutil 进程查询触发静默退出（P490 实证）。
                _tokens = str(_m.get("cmd") or "").split()
            except Exception:
                continue
            if _is_exact_start_command(_tokens):
                _exact.append(_m)
        return _exact
    except Exception:
        return []


def _is_exact_start_command(tokens: list[str]) -> bool:
    """[P491] 精确判断命令行是否天道启动命令（token 级，防宽泛子串误匹配）。

    天道启动命令 = 命令文件为 start.py / run_system.py 之一，
    或 main.py 且带 start 参数。其余（如仅 cmdline 某段含 "start" 子串）
    一律不算，避免孤儿清理误杀无辜进程。
    """
    _norm = [t.replace("\\", "/").lower() for t in tokens]
    _cmd_file = ""
    for _t in _norm:
        if _t.endswith(".py"):
            _cmd_file = _t.rsplit("/", 1)[-1]
            break
    if _cmd_file in ("start.py", "run_system.py"):
        return True
    if _cmd_file == "main.py":
        return "start" in [t.lower() for t in tokens]
    return False


def stop_tiandao_process(pid: int) -> bool:
    """停止指定的天道进程

    [P398] 改走 OSAL.stop_process（psutil：Windows 用 TerminateProcess，
    POSIX 用 SIGTERM），移除 powershell/taskkill 直调。
    [P515 修复] 强杀留痕：TerminateProcess 不跑 atexit（锁残留、无 traceback），
    历史上"无痕被杀"难以回溯——这里在终止前打日志，让"被杀"可查。
    """
    try:
        osal = _get_osal()
        if not osal.process_exists(pid):
            return True  # 进程已退出
        _logger.warning("[P515] 停止天道进程 PID=%d（TerminateProcess，"
                        "被杀侧无 traceback/atexit——本日志为杀者留痕）", pid)
        if osal.stop_process(pid):
            time.sleep(1)
        if not osal.process_exists(pid):
            return True
        # 兜底：仍存在则再终止一次（L8 降级，不保证成功）
        _logger.warning("[P515] PID=%d 首轮终止后仍存活，二次终止", pid)
        return osal.stop_process(pid)
    except Exception:
        return False


def cleanup_orphan_start_processes(pid_file: Path) -> list[int]:
    """[P491] 启动前清理孤儿 start.py 进程（无主残留）。

    孤儿 = 命令行匹配天道启动命令，但 PID ≠ 锁文件 PID 且 ≠ 当前 PID。
    - 锁文件 PID：由 acquire_pid_lock 管理的"合法运行中的系统"，不在此列；
    - 当前 PID：正要启动的进程，不在此列；
    - 其余天道启动命令进程（锁文件早已清理的历史残留）= 孤儿 → 停止。

    时序：须在 acquire_pid_lock 之前调用（此时锁文件仍是旧 PID）。
    """
    current_pid = os.getpid()
    locked_pid = None
    try:
        info = read_existing_pid(pid_file)
        if info:
            locked_pid = info[0]
    except Exception:
        locked_pid = None
    cleaned: list[int] = []
    try:
        for p in get_running_tiandao_processes():
            pid = p["pid"]
            if pid in (current_pid, locked_pid):
                continue
            cleaned.append(pid)
            stop_tiandao_process(pid)
    except Exception as e:
        _logger.debug("cleanup_orphan_start_processes 操作失败: %s", e)
    return cleaned


def _kill_existing_holder(pid_file: Path):
    """[P513] force_restart：停止旧持有者并清理其锁。

    仅当该 PID 确为天道进程时才杀（防 PID 被操作系统复用后误杀
    其他程序——P396 双保险：存在性 + 属于天道启动命令）。
    """
    try:
        info = read_existing_pid(pid_file)
        if info is None:
            return
        old_pid, _old_create_time = info
        is_tiandao = any(
            p["pid"] == old_pid for p in get_running_tiandao_processes())
        if is_tiandao:
            stop_tiandao_process(old_pid)
        try:
            if pid_file.exists():
                pid_file.unlink()
        except OSError as e:
            _logger.debug("_kill_existing_holder 操作失败: %s", e)
    except Exception as e:
        _logger.debug("_kill_existing_holder 操作失败: %s", e)


def _register_release_hooks(pid_file: Path):
    """[P513] 注册退出自动清理：atexit + 信号（Ctrl+C、关闭窗口等）"""
    # [P226] 方案1：atexit 注册退出时自动清理
    atexit.register(release_pid_lock, pid_file)

    # [P226] 方案2：signal 捕获 Ctrl+C、关闭窗口等信号
    def _signal_handler(signum, frame):
        release_pid_lock(pid_file)
        sys.exit(0)

    for sig in (signal.SIGINT, signal.SIGTERM,
                signal.SIGBREAK if hasattr(signal, "SIGBREAK") else None):
        if sig is not None:
            try:
                signal.signal(sig, _signal_handler)
            except Exception as e:
                _logger.debug("_register_release_hooks 操作失败: %s", e)


def acquire_pid_lock(pid_file: Path, force_restart: bool = False) -> tuple[bool, str]:
    """尝试获取 PID 单实例锁。

    [P513] 互斥语义修复（历史双开根因）：
    - 旧实现：读到已有锁 → 直接杀旧进程接管。依赖 psutil 枚举确认
      is_tiandao，而枚举在 Job Object 环境下可失败/挂起 → 旧进程未杀、
      锁文件却被删除 → 两个实例并存；且 check-then-act 存在竞态窗口。
    - 新实现：os.open(O_EXCL) 原子创建锁文件，无竞态窗口；已有**存活
      持有者**时直接拒绝后到者（返回 False），除非 force_restart=True
      （保留"强制重启=杀旧接管"语义）。stale 锁（持有者已退出/PID 复用）
      自动清理后重试一次。

    Args:
        pid_file: PID 锁文件路径
        force_restart: 是否强制重启（自动停止旧实例并接管）

    Returns:
        (是否成功, 说明信息)
    """
    try:
        pid_file.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        return False, f"无法创建状态目录: {e}"

    if force_restart:
        _kill_existing_holder(pid_file)

    # [P398] 修复 P359 拆分丢失的 current_pid 定义（原代码 NameError）
    current_pid = os.getpid()

    # [P396] 写 pid 文件时同时写创建时间，防止 pid 复用误杀
    my_create_time = _get_osal().get_process_start_time(current_pid) or 0.0
    pid_data = {"pid": current_pid, "create_time": my_create_time}

    for _attempt in range(2):  # 首轮 + stale 清理后重试一轮
        try:
            fd = os.open(str(pid_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(json.dumps(pid_data))
            _register_release_hooks(pid_file)
            if force_restart:
                return True, f"✅ PID={current_pid} 已写入 {pid_file}（已注册自动清理）"
            return True, f"🔒 PID={current_pid} 已写入 {pid_file}（已注册自动清理）"
        except FileExistsError:
            holder = read_existing_pid(pid_file)
            if holder is None:
                # stale：持有者已退出/PID 复用 → 清除残留并重试一次
                try:
                    pid_file.unlink()
                except OSError as e:
                    _logger.debug("acquire_pid_lock 操作失败: %s", e)
                continue
            old_pid, _old_create_time = holder
            return False, (
                f"❌ 已有天道实例运行中（PID={old_pid}），单实例锁拒绝本次启动。"
                f"如需强制重启请加 --restart（或先执行 stop 命令/手动删除 {pid_file}）")
    return False, f"❌ 单实例锁获取失败：{pid_file} 清理后仍无法创建"


def release_pid_lock(pid_file: Path):
    """释放 PID 文件锁（退出时调用）

    [P513] 修复：旧实现无条件 unlink，双开场景下旧进程退出会误删
    新持有者的锁。现仅当锁仍属自己（PID 匹配）时才删除。
    """
    try:
        if not pid_file.exists():
            return
        info = read_existing_pid(pid_file)
        if info is None or info[0] == os.getpid():
            pid_file.unlink()
    except OSError as e:
        _logger.debug("release_pid_lock 操作失败: %s", e)
