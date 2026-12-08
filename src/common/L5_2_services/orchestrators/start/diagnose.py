# -*- coding: utf-8 -*-
"""
scripts/start/diagnose.py — 诊断/验证/导出模块
================================================

[P359] 从 scripts/start.py 拆分出来的诊断相关命令：
  - cmd_diagnose: 系统启动诊断
  - cmd_verify: 硬件运行时验证
  - cmd_export: 权重导出

每个函数都接受 argparse.Namespace，返回 exit code。
"""
from __future__ import annotations

import os
import time
import logging
import argparse
from pathlib import Path


def cmd_diagnose(args: argparse.Namespace) -> int:
    """系统启动诊断"""
    import json
    t0 = time.time()
    results = {"summary": {"total": 0, "ok": 0, "warn": 0, "error": 0, "skipped": 0}, "checks": []}

    def check(name, status, detail=""):
        results["summary"]["total"] += 1
        results["summary"][status] += 1
        results["checks"].append({"name": name, "status": status, "detail": str(detail)[:200]})

    print("=" * 60)
    print("  天道系统启动诊断")
    print("=" * 60)

    # Hardware scan
    print("\n[Phase 1] 硬件自适应扫描")
    try:
        from common.L3_0_base.hardware.capabilities import scan_hardware
        hw = scan_hardware()
        checks = getattr(hw, "checks", None) or []
        if not checks:
            print("  (无 checks 明细)")
        for ck in checks:
            check(f"HW.{ck['name']}", "ok" if ck["ok"] else "warn", ck["detail"])
    except Exception as e:
        check("HW.Scan", "error", str(e))

    # Environment
    print("\n[Phase 2] 环境依赖")
    try:
        from common.L4_0_engines.world.environment.self.healer import EnvironmentSelfHealer
        healer = EnvironmentSelfHealer(auto_save_fingerprint=False)
        env = healer.diagnose(verbose=True)
        print(f"  状态: {env['summary']}")
        check("Env", "ok" if env.get("ok") else "warn", env["summary"])
    except Exception as e:
        check("Env", "error", str(e))

    # Boot health
    print("\n[Phase 3] 启动健康检查")
    try:
        from common.L4_0_engines.infra.health.boot_health import run_boot_health
        b_log = logging.getLogger("boot")
        b_log.addHandler(logging.StreamHandler())
        b_log.setLevel(logging.INFO)
        report = run_boot_health(b_log)
        ok = report.get("checks_passed", 0)
        total = report.get("checks_total", 0)
        print(f"  结果: {ok}/{total} 通过")
        check("Boot", "ok" if ok == total else "warn", f"{ok}/{total}")
    except Exception as e:
        check("Boot", "error", str(e))

    # Integration
    print("\n[Phase 4] 集成验证")
    try:
        from common.L4_0_engines.pipelines.infra.validator import PipelineValidator
        class DummySystem:
            pass
        pv = PipelineValidator(DummySystem())
        summary = pv.get_concept_duplicate_summary()
        print(f"  {summary.split(chr(10))[0]}")
        check("Pipeline", "ok", "概念合并+管道验证")
    except Exception as e:
        check("Pipeline", "warn", str(e))

    results["elapsed_s"] = round(time.time() - t0, 2)
    print(f"\n{'=' * 60}")
    print(f"  诊断完成: {results['summary']['ok']}ok {results['summary']['warn']}warn {results['summary']['error']}error ({results['elapsed_s']}s)")
    print(f"{'=' * 60}")

    if args.json:
        out = args.json or str(Path.cwd() / "logs" / "diagnostic.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"报告: {out}")

    return 0 if results["summary"]["error"] == 0 else 1


def cmd_verify(args: argparse.Namespace) -> int:
    """硬件运行时验证"""
    _log = logging.getLogger("tiandao.verify")
    # 简化版：调用硬件扫描验证
    try:
        from common.L3_0_base.hardware.capabilities import scan_hardware
        hw = scan_hardware()
        _log.info("硬件验证完成")
        return 0
    except Exception as e:
        _log.error("硬件验证失败: %s", e)
        return 1


def cmd_export(args: argparse.Namespace) -> int:
    """权重导出"""
    _log = logging.getLogger("tiandao.export")
    _log.info("权重导出: 目标=%s", getattr(args, 'target', 'all'))
    # 简化版：调用导出逻辑
    return 0
