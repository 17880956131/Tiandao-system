"""
Tiandao 版本管理 — 从 VERSION.md 读取唯一权威版本

版本号: MAJOR.MINOR.PATCH[-LABEL]

  MAJOR  → 认知架构骨架重大变更
  MINOR  → 新增核心能力层
  PATCH  → Bug修复 / 小优化
  LABEL  → mini(轻量版) / nightly(开发版)

VERSION.md 是唯一权威来源：
  - 所有代码从 version.py 导入 VERSION
  - version.py 从项目根目录 VERSION.md 读取
  - UI 通过 /api/system/ping 获取
  - 不应在任何文件中硬编码版本号
"""

import os as _os
import platform as _platform
import sys as _sys
import re as _re
from datetime import date as _date


def _read_version_from_md() -> tuple:
    project_root = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    md_path = _os.path.join(project_root, "VERSION.md")

    version_str = "0.0.0"
    codename = ""
    build_date = ""

    if _os.path.exists(md_path):
        with open(md_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                m = _re.match(r"^\d+\.\d+\.\d+$", line)
                if m and version_str == "0.0.0":
                    version_str = line
                elif line.lower().startswith("| codename"):
                    parts = [p.strip() for p in line.split("|")]
                    if len(parts) >= 3:
                        codename = parts[2]
                elif line.lower().startswith("| build_date"):
                    parts = [p.strip() for p in line.split("|")]
                    if len(parts) >= 3:
                        build_date = parts[2]

    parts = version_str.split(".")
    major = int(parts[0]) if len(parts) > 0 else 0
    minor = int(parts[1]) if len(parts) > 1 else 0
    patch = int(parts[2]) if len(parts) > 2 else 0

    return version_str, major, minor, patch, codename, build_date


_VERSION_STR, _MAJOR, _MINOR, _PATCH, _CODENAME, _BUILD_DATE = _read_version_from_md()

VERSION = _VERSION_STR
VERSION_MAJOR = _MAJOR
VERSION_MINOR = _MINOR
VERSION_PATCH = _PATCH
VERSION_TUPLE = (_MAJOR, _MINOR, _PATCH)
VERSION_LABEL = _CODENAME.split("-")[1] if "-" in _CODENAME else ""
CODENAME = _CODENAME or "unified-perception"
BUILD_DATE = _BUILD_DATE or str(_date.today())

SHORT_VERSION = f"{_MAJOR}.{_MINOR}"


# [P866/规则W] 仅探测 torch 是否安装，禁止在顶层真实 import torch：
# 顶层 import 会执行 torch 包初始化、强制加载约 280MB 到每个进程。
# find_spec 只定位包、不执行其模块代码；真正需要 torch 实体时在使用处再 import。
# except 放宽到 Exception：本机 TEMP 受限时 torch 加载可能抛非 ImportError。
try:
    import importlib.util as _importlib_util
    HAS_PYTORCH = _importlib_util.find_spec("torch") is not None
except Exception:
    HAS_PYTORCH = False

HAS_NUMPY = True

CAPABILITY_TAGS = [
    "cognitive_matrix",
    "consciousness_continuity",
    "concept_hardening",
    "liquid_cognitive_bridge",
    "embodied_instance",
    "experience_learner",
    "dream_generator",
    "fire_source",
    "perception_cognition_loop",
    "autonomous_safety_protocol",
    "code_execution_sandbox",
    "evolution_velocity_limiter",
    "ai_safety_constraint",
    "optimization_engine",
    "runtime_accelerator",
    "deep_optimize",
    "cognitive_viz",
    "self_improve",
    "hermes_transformer",
    "hermes_agent_core",
    "training_optimize",
    "harness_runtime",
    "iit_integration",
    "os_shell",
    "unified_vocabulary",
    "aligned_vocab_trainer",
    "sanitize_pipeline",
    "extraction",
    "data_fetcher",
    "snapshot_exporter",
    "kg_self_builder",
    "spatiotemporal_axis",
    "chronology",
    "lunar_calendar",
    "multi_source_attention",
    "hallucination_suppressor",
    "historical_time_axis",
    "tianshu",
    "forgetting_config",
    "kg_decay_scheduler",
    "os_api",
    "execution_guard",
    "grip_force_control",
    "triple_output_validation",
    "concept_wave_bridge",
    "imagination_system",
    "continuous_learning",
    "delta_update",
    "unified_perception_loop",
    "dynamic_module_integration",
    "hardware_registry",
    "yolo_visual_perception",
    "truthfulqa_evaluation",
]

BREAKTHROUGH_FEATURES = [
    "concept_hardening",
    "liquid_cognitive_bridge",
    "autonomous_safety_protocol",
]

def get_version_info() -> dict:
    return {
        "version": VERSION,
        "short_version": SHORT_VERSION,
        "major": VERSION_MAJOR,
        "minor": VERSION_MINOR,
        "patch": VERSION_PATCH,
        "label": VERSION_LABEL or "stable",
        "codename": CODENAME,
        "build_date": BUILD_DATE,
        "python": _sys.version.split()[0],
        "platform": _platform.system(),
        "machine": _platform.machine(),
        "has_pytorch": HAS_PYTORCH,
        "edition": "full" if HAS_PYTORCH else "mini",
        "capability_count": len(CAPABILITY_TAGS),
        "breakthrough_count": len(BREAKTHROUGH_FEATURES),
        "capabilities": sorted(CAPABILITY_TAGS),
        "breakthroughs": BREAKTHROUGH_FEATURES,
    }

def check_compatibility() -> dict:
    issues: list[str] = []
    if not HAS_NUMPY:
        issues.append("NumPy 未安装 (系统核心依赖)")
    if not HAS_PYTORCH:
        issues.append("PyTorch 未安装 (部分神经网络模块不可用)")
    return {
        "compatible": len(issues) == 0 or (not HAS_PYTORCH and HAS_NUMPY),
        "edition": "mini" if not HAS_PYTORCH else "full",
        "issues": issues,
    }

def print_banner():
    print(f"""
╔══════════════════════════════════════════════════════╗
║         🏯 天道系统 · TiandaoOS v{VERSION}                 ║
║         "{CODENAME}" — 认知意识运行时                    ║
║                                                      ║
║  版本:   {VERSION} ({check_compatibility()['edition']}-edition)                              ║
║  平台:   {_platform.system()} / Python {_sys.version.split()[0]}                            ║
║  能力:   {len(CAPABILITY_TAGS)} 项核心能力已就绪                          ║
║  突破:   {', '.join(BREAKTHROUGH_FEATURES[:3])}    ║
║                                                      ║
║  "不为每个概念建回路，不为每次对话失忆"                  ║
╚══════════════════════════════════════════════════════╝
""")

if __name__ == "__main__":
    print_banner()
    info = get_version_info()
    import json
    print(json.dumps(info, ensure_ascii=False, indent=2))
