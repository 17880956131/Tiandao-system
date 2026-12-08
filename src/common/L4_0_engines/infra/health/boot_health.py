"""启动健康检查 — 系统启动时自动运行, 产生结构化健康报告

集成到 tiandao_system.py 的 _initialize_system() 末尾:
  from common.L4_0_engines.infra.health.boot_health import run_boot_health
  run_boot_health(self._logger, system=self)
"""
import logging, time, sys, traceback
from typing import Dict, Any, List, Optional
from collections import Counter
from common.L1_0_definitions.strict_init import handle_init_error


def run_boot_health(logger: logging.Logger, system: Any = None) -> Dict[str, Any]:
    """系统启动时执行全量健康检查"""
    t0 = time.time()
    checks: List[Dict] = []
    issues: List[str] = []

    def add_check(name: str, passed: bool, detail: str = "", level: str = "INFO"):
        checks.append({"name": name, "passed": passed, "detail": detail, "level": level})
        if not passed and level in ("CRITICAL", "ERROR"):
            issues.append(f"[{level}] {name}: {detail}")

    # 1. 配置完整性
    try:
        from common.L1_0_definitions.config.module_registry.config_loader import (
            load_config,
            get_loaded_files
        )
        config = load_config(force_reload=False)
        mods = config.get("modules", {})
        enabled = sum(1 for v in mods.values() if isinstance(v, dict) and v.get("enabled", True))
        add_check("ConfigLoader", True, f"{len(mods)} 模块注册, {enabled} 启用, {get_loaded_files()} 文件")
    except Exception as e:  # noqa: BLE001
        handle_init_error("boot_health", e, logger=logger)
        add_check("ConfigLoader", False, str(e)[:100], "CRITICAL")

    # 2. HealthReporter 状态
    try:
        from common.L4_0_engines.infra.module_collection.module_registry.health.reporter import get_health_reporter
        hr = get_health_reporter()
        report = hr.get_health_report()
        silent_count = report.get("total_silent", 0)
        over_threshold = report.get("modules_over_threshold", [])
        status = "OK" if silent_count == 0 else f"WARN: {silent_count} 静默错误, {len(over_threshold)} 模块超阈值"
        add_check("HealthReporter", silent_count == 0, status)
    except Exception as e:  # noqa: BLE001
        handle_init_error("boot_health", e, logger=logger)
        add_check("HealthReporter", False, str(e)[:100], "WARNING")

    # 3. SelfHealingEngine 状态
    try:
        from common.L4_0_engines.cognitive.healing.self.healing.engine import get_self_healing
        healer = get_self_healing()
        stats = healer.get_heal_stats().get("stats", {})
        missing = healer.get_missing_dependencies()
        detail = f"启用: {stats.get('attempts',0)}修复, {stats.get('successes',0)}成功"
        if missing:
            detail += f", {len(missing)} 缺失依赖"
        add_check("SelfHealing", True, detail)
    except Exception as e:  # noqa: BLE001
        handle_init_error("boot_health", e, logger=logger)
        add_check("SelfHealing", False, str(e)[:100], "WARNING")

    # 4. 关键模块导入
    critical_modules = [
        ("VisionEncoder", "common.L4_1_models.sensory.vision_encoder", "VisionEncoder"),
        ("NeuroVAE", "common.L4_1_models.neuro", "NeuroVAE"),
        ("SpatialCognitiveMap", "common.L4_0_engines.pipelines.spatial.cognitive_map", "SpatialCognitiveMap"),
        ("KnowledgeGraph", "common.L3_0_base.models_cognitive.kg.graph", "KnowledgeGraph"),
        ("RecursiveSafetyGuard", "common.L4_0_engines.safety.recursive.safety.guard", "RecursiveSafetyGuard"),
        ("HilbertBridge", "common.L4_1_models.hilbert.consciousness_space", "CognitiveHilbertBridge"),
        ("CausalInference", "common.L4_1_models.reasoning.causal_inference", "CausalInference"),
    ]
    for name, mod_path, cls_name in critical_modules:
        try:
            mod = __import__(mod_path, fromlist=[cls_name])
            getattr(mod, cls_name)
            add_check(f"Import.{name}", True, f"{mod_path}.{cls_name}")
        except Exception as e:  # noqa: BLE001
            handle_init_error("boot_health", e, logger=logger)
            add_check(f"Import.{name}", False, str(e)[:80], "ERROR")

    # 5. 统一硬件自适应扫描
    try:
        from common.L4_0_engines.hardware.capabilities import scan_hardware
        hw = scan_hardware()
        for ck in hw.checks:
            add_check(f"HW.{ck['name']}", ck["ok"], ck["detail"])
        if hw.issues:
            for iss in hw.issues:
                add_check(f"HW.Issue", False, iss["message"], iss["level"])
    except Exception as e:  # noqa: BLE001
        handle_init_error("boot_health", e, logger=logger)
        add_check("HW.Scan", False, str(e)[:80], "WARNING")

    # Summary
    passed = sum(1 for c in checks if c["passed"])
    total = len(checks)
    elapsed = (time.time() - t0) * 1000

    report = {
        "boot_time_ms": round(elapsed, 1),
        "checks_total": total,
        "checks_passed": passed,
        "checks_failed": total - passed,
        "issues": issues,
        "checks": checks,
    }

    # Print summary
    status_icon = "OK" if not issues else "WARN"
    logger.info("")
    logger.info("   [健康检查] %d/%d 通过 | %d 问题 | %.0fms",
                passed, total, len(issues), elapsed)
    for c in checks:
        if not c["passed"]:
            icon = "❌" if c.get("level") in ("CRITICAL", "ERROR") else "⚠️"
            logger.warning("   %s %s: %s", icon, c["name"], c["detail"][:100])

    return report
