# -*- coding: utf-8 -*-
"""
GPU 依赖健康检查 — 驱动版本变化自动检测

背景：系统更新 Intel Arc 驱动是常有的事，但 torch xpu / oneAPI 依赖版本不常有。
驱动更新后若 torch xpu 未跟上，可能触发装配 hang / 训练崩溃（0xc06d007f）等不稳定。
本脚本在启动时检测"驱动版本是否变化"，变化则告警提示检查 torch xpu 匹配，
并记录快照供对比。

用法：
    .venv\\Scripts\\python.exe scripts/check_gpu_deps.py
    .venv\\Scripts\\python.exe scripts/check_gpu_deps.py --auto-update   # 驱动变化时自动 pip -U torch（高风险，显式启用）

快照：data/states/gpu_deps.json
"""
from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys

STATE = os.path.join("data", "states", "gpu_deps.json")
SYSTEM_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SYSTEM_ROOT, "src"))

_DEFAULTS = {
    "auto_update": False,
    "check_timeout_seconds": 30,
    "upgrade_timeout_seconds": 600,
}


import logging
_logger = logging.getLogger(__name__)
def _load_gpu_deps_cfg() -> dict:
    """读取 adaptive_device.gpu_deps 配置；不可用返回空 dict（代码缺省兜底）。"""
    try:
        from common.L2_0_tools.config.config_router import load_yaml_config
        cfg = load_yaml_config("adaptive_device", required=False) or {}
        return (cfg.get("adaptive_device") or {}).get("gpu_deps") or {}
    except Exception:
        return {}


_CFG = _load_gpu_deps_cfg()


def _terminate_tree(proc) -> None:
    """[P1038-D1] 终止子进程整棵进程树（含孙进程）；psutil 优先，proc.kill 兜底。

    超时后管道写端若被孙进程持有，父进程 communicate 会永远等不到 EOF；
    先整树 terminate/kill 再排空。失败自吞，不向上抛。
    """
    if proc is None:
        return
    try:
        if proc.poll() is not None:
            return
    except Exception:
        return
    try:
        import psutil
        parent = psutil.Process(proc.pid)
        children = parent.children(recursive=True)
        for _c in children:
            try:
                _c.terminate()
            except Exception as e:
                _logger.debug("_terminate_tree 操作失败: %s", e)
        try:
            parent.terminate()
        except Exception as e:
            _logger.debug("_terminate_tree 操作失败: %s", e)
        _, alive = psutil.wait_procs(children + [parent], timeout=3)
        for _c in alive:
            try:
                _c.kill()
            except Exception as e:
                _logger.debug("_terminate_tree 操作失败: %s", e)
    except Exception:
        try:
            proc.kill()
        except Exception as e:
            _logger.debug("_terminate_tree 操作失败: %s", e)


def _get_driver_version(timeout: float) -> str | None:
    """读取 Intel GPU 驱动版本（Win32_VideoController，优先 Arc/Intel）。"""
    try:
        r = subprocess.run(
            [
                "powershell", "-NoProfile", "-Command",
                "Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'Arc|Intel' } "
                "| Select-Object -First 1 | Select-Object -ExpandProperty DriverVersion",
            ],
            capture_output=True, text=True, timeout=timeout, close_fds=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            cwd=SYSTEM_ROOT,
        )
        v = (r.stdout or "").strip()
        return v or None
    except Exception:
        return None


def _get_torch_info() -> tuple[str | None, bool | None]:
    """返回 (torch 版本, torch.xpu 是否可用)。"""
    try:
        import torch
        ver = getattr(torch, "__version__", None)
        xpu = getattr(torch, "xpu", None)
        avail = bool(xpu and getattr(xpu, "is_available", lambda: False)())
        return ver, avail
    except Exception:
        return None, None


def _pip_upgrade_torch(timeout: float) -> bool:
    """自动升级 torch 到最新（高风险，仅 --auto-update 显式触发）。

    [P1038-D1] 标准句柄分别走 PIPE + close_fds=True，避免 pip 孙进程继承
    启动器管道导致父进程永远等不到 EOF；communicate 带 timeout，超时整树
    终止回收，返回 False 由调用方降级继续使用当前 torch。
    """
    pip_exe = os.path.join(SYSTEM_ROOT, ".venv", "Scripts", "pip.exe")
    if os.path.exists(pip_exe):
        cmd = [pip_exe, "install", "-U", "torch"]
    else:
        py = os.path.join(SYSTEM_ROOT, ".venv", "Scripts", "python.exe")
        cmd = [py, "-m", "pip", "install", "-U", "torch"]
    proc = None
    try:
        print("[GPU-DEPS] 自动升级 torch（pip install -U torch，超时 %.0fs）..." % timeout)
        proc = subprocess.Popen(
            cmd, cwd=SYSTEM_ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            close_fds=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            print("[GPU-DEPS] 升级超时，终止进程树（含孙进程）并回收...")
            _terminate_tree(proc)
            try:
                proc.communicate(timeout=5)
            except Exception as e:
                _logger.debug("_pip_upgrade_torch 操作失败: %s", e)
            return False
        tail = (out or "") + (err or "")
        for _line in tail.splitlines()[-20:]:
            print(_line)
        return proc.returncode == 0
    except Exception as e:
        print(f"[GPU-DEPS] 自动升级失败: {e}")
        if proc is not None:
            _terminate_tree(proc)
        return False


def main() -> None:
    auto_update = "--auto-update" in sys.argv
    check_timeout = float(_CFG.get("check_timeout_seconds",
                                   _DEFAULTS["check_timeout_seconds"]))
    upgrade_timeout = float(_CFG.get("upgrade_timeout_seconds",
                                     _DEFAULTS["upgrade_timeout_seconds"]))
    driver = _get_driver_version(check_timeout)
    torch_ver, xpu_avail = _get_torch_info()

    prev = {}
    if os.path.exists(STATE):
        try:
            with open(STATE, encoding="utf-8") as f:
                prev = json.load(f)
        except Exception:
            prev = {}

    prev_driver = prev.get("gpu_driver_version")
    changed = bool(driver and prev_driver and driver != prev_driver)

    snap = {
        "checked_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "gpu_driver_version": driver,
        "torch_version": torch_ver,
        "torch_xpu_available": xpu_avail,
        "previous_driver_version": prev_driver,
        "driver_changed": changed,
    }
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump(snap, f, ensure_ascii=False, indent=2)

    if changed:
        print(f"[GPU-DEPS] ⚠️ Intel 驱动已更新: {prev_driver} -> {driver}")
        print(f"[GPU-DEPS]   当前 torch xpu={torch_ver} avail={xpu_avail}，"
              f"建议检查 oneAPI/驱动兼容（驱动更新后 xpu 可能不稳定）。")
        print(f"[GPU-DEPS]   更新命令: .venv\\Scripts\\pip.exe install -U torch")
        if auto_update:
            if _pip_upgrade_torch(upgrade_timeout):
                # start.py 据此判定需重启进程使新 torch DLL 生效（等效热重载）
                print("[GPU-DEPS] UPDATED_TORCH")
            else:
                print("[GPU-DEPS] 自动更新失败，继续使用当前 torch")
        else:
            print("[GPU-DEPS]   检测到驱动变化、已跳过自动升级（auto_update=false）")
    else:
        # [GPU-DEPS-subprocess] 子进程独立 import torch 查询的真实硬件结果，
        # 不经过主进程 P610 monkeypatch——avail=True 不代表主进程可用。
        print(f"[GPU-DEPS-subprocess] 驱动未变化({driver}) | torch xpu={torch_ver} avail={xpu_avail} (子进程硬件查询，非主进程状态)")


if __name__ == "__main__":
    main()
