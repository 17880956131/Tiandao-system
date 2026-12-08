# -*- coding: utf-8 -*-
"""
src/common/L5_2_services/orchestrators/start/core.py — 核心启动模块
===================================================================

[P359] 从 scripts/start.py 拆分出来的核心启动流程：
  - cmd_start: 全链启动（OSAL→硬件扫描→Flask→全脑装配→运行循环）
  - _cmd_start_inner: 启动内部逻辑

每个函数都接受 argparse.Namespace，返回 exit code。
"""
from __future__ import annotations

import os
import time
import logging
import argparse
from pathlib import Path
from common.L1_0_definitions.strict_init import handle_init_error

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[5]


def cmd_start(args: argparse.Namespace) -> int:
    """全链启动（唯一标准入口）"""
    _log = logging.getLogger("tiandao.start")

    # ── 步骤 0: 获取 PID 互斥锁 ──
    from common.L2_0_tools.process.pid_lock import acquire_pid_lock, release_pid_lock
    pid_file = PROJECT_ROOT / "data" / "states" / "tiandao_system.pid"

    force_restart = getattr(args, 'restart', False)
    ok, info = acquire_pid_lock(pid_file, force_restart=force_restart)
    if not ok:
        _log.error("❌ %s", info)
        _log.error("   如确认系统已崩溃，可手动删除：%s", pid_file)
        return 2
    _log.info(info)

    try:
        return _cmd_start_inner(args, _log)
    finally:
        release_pid_lock(pid_file)
        _log.info("🔓 PID 锁已释放")


def _cmd_start_inner(args: argparse.Namespace, _log: logging.Logger) -> int:
    """启动内部逻辑"""
    # ── HUD 模式 ──
    if getattr(args, 'hud', False):
        os.environ["TIANDAO_HUD"] = "1"

    _log.info("=" * 60)
    from common.L1_0_definitions.brand import BRAND
    _log.info(f"  {BRAND.display_name} — 全链启动")
    _log.info("=" * 60)

    # ── 环境诊断 ──
    try:
        from common.L4_0_engines.world.environment.self.healer import EnvironmentSelfHealer
        healer = EnvironmentSelfHealer(auto_save_fingerprint=False)
        env = healer.diagnose(verbose=False)
        critical = env["by_severity"].get("critical", [])
        if critical:
            _log.critical("❌ 关键依赖缺失: %s", ", ".join(critical))
            return 1
        _log.info("✅ 环境: %s", env["summary"])
    except Exception as e:  # noqa: BLE001
        handle_init_error("start_core", e, logger=_log)
        _log.warning("⚠️ 跳过环境诊断(%s)", str(e)[:80])

    # ── 移动端服务模式 ──
    if getattr(args, 'mobile', False):
        _log.info("=" * 60)
        _log.info("  天道移动端服务模式 — 轻量启动")
        _log.info("=" * 60)
        # 只起 Flask，不装配全脑
        _start_flask(_log, None, port=args.port or 7860)
        _log.info("✅ 移动端服务已就绪: http://0.0.0.0:%d", args.port or 7860)
        while True:
            time.sleep(10)

    # ── Flask Web API 提前启动 ──
    _log.info("⏳ 启动 Flask Web API...")
    _start_flask(_log, None, port=args.port or 7860)

    # ── 启动 SystemOrchestrator ──
    _log.info("⏳ 启动 SystemOrchestrator...")
    try:
        from common.L5_1_system.whole_brain_system import WholeBrainSystem
        system = WholeBrainSystem.get_instance()
        from common.L5_1_system.registry import set_system
        set_system(system)
        # [P477] 双 registry 统一：感知循环(audio.py)读 L3_0_base.system_registry.get_system()，
        # 若不注册则感知数据永远拿不到系统→注入认知断开。同时注册到两个 registry。
        try:
            from common.L3_0_base.base.module.system_registry import set_system as _set_system_base
            _set_system_base(system)
        except Exception as e:  # noqa: BLE001
            handle_init_error("start_core", e, logger=_log)
            _log.debug("_cmd_start_inner 操作失败: %s", e)
        _log.info("✅ 全脑系统已启动")
    except Exception as e:  # noqa: BLE001
        handle_init_error("start_core", e, logger=_log)
        _log.error("❌ 全脑系统启动失败: %s", e)
        return 1

    # ── 硬件池启动 ──
    if not os.environ.get("TIANDAO_SKIP_HW_POOL"):
        try:
            from common.L4_0_engines.hardware.pool import get_unified_hardware_pool
            hw_pool = get_unified_hardware_pool()
            _log.info("📷 UnifiedHardwarePool 已启动")
        except Exception as e:  # noqa: BLE001
            handle_init_error("start_core", e, logger=_log)
            _log.warning("📷 UnifiedHardwarePool 启动失败（L8 降级）: %s", e)

    # ── 持续运行循环 ──
    if not getattr(args, 'no_forever', False):
        _log.info("🚀 系统运行中 — Ctrl+C 退出")
        try:
            while True:
                time.sleep(10)
        except KeyboardInterrupt:
            _log.info("⏹️ 收到退出信号")

    return 0


def _start_flask(_log: logging.Logger, system, port: int = 7860):
    """启动 Flask Web API（简化版）"""
    try:
        from common.L5_2_services.web.flask_server import start_flask_server
        start_flask_server(port=port, system=system)
        _log.info("✅ Flask Web API 已启动: http://0.0.0.0:%d", port)
    except Exception as e:  # noqa: BLE001
        handle_init_error("start_core", e, logger=_log)
        _log.warning("⚠️ Flask 启动失败（L8 降级）: %s", e)
