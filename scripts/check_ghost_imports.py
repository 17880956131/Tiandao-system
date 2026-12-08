# -*- coding: utf-8 -*-
r"""天道系统 · 模块引用完整性自检（Ghost Import Checker）

用途：扫描 src 下所有 `from common.X import / import common.X`，
      找出「引用了不存在模块」的幽灵引用，防止『启动不报错、一调用就炸』。

用法：
    python scripts/check_ghost_imports.py            # 完整报告（exit 1 = 有需修复项）
    python scripts/check_ghost_imports.py --json     # 输出 JSON 报告到 data/states/ghost_imports.json

分类：
    A 类 疑似路径错误  — 全库存在同 basename 文件（候选位置已列出），应改 import
    B 类 疑似未落地    — 全库无同 basename 文件，属于规划未落地 / 历史遗留，
                         已在下方 WHITELIST 显式标记的将不报错
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import defaultdict

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(PROJECT_ROOT, "src")
REPORT_PATH = os.path.join(PROJECT_ROOT, "data", "states", "ghost_imports.json")

# ══════════════════════════════════════════════════════════════════
# 显式白名单：已确认「规划未落地 / 历史遗留」，允许存在（勿删标记）
# 新增未落地模块请在此登记并写明原因
# ══════════════════════════════════════════════════════════════════
WHITELIST = {
    "common.L4_0_engines.vision.core_modules.chinese_multimodal_encoder": "规划未落地: 中文多模态编码器尚未实现",
    "common.L4_0_engines.vision.core_modules.continuous_video_understanding": "规划未落地: 连续视频理解尚未实现",
    "common.L4_0_engines.vision.core_modules.strip_rcnn_detector_adapter": "规划未落地: STRIP-RCNN 检测器适配尚未实现",
    "common.L4_0_engines.vision.core_modules.block_guided_optical_flow": "自引用: 实际文件 vision/core/block/guided/optical/flow.py，待迁移清理",
    "common.L4_0_engines.toolkit.thin_modules.diffusion.local_diffusion_engine": "规划未落地: 薄壳扩散引擎尚未实现",
    "common.L4_0_engines.safety.protocol": "规划未落地: 安全协议模块尚未实现",
    "common.L4_0_engines.hardware.compute.compute_backend": "迁移遗留: 候选 hardware/compute/backend.py，需人工确认符号",
    "common.L4_0_engines.hardware.performance_constrained_decoder": "规划未落地: 性能约束解码器尚未实现",
    "common.L4_0_engines.infra.integration.integration_manager": "迁移遗留: 候选 L2_0_tools/engines_toolkit/integration.py",
    "common.L4_0_engines.infra.architecture.core_weight_store": "规划未落地: 核心权重仓库尚未实现",
    "common.L4_0_engines.cognitive.memory.memory.memory_distiller": "规划未落地: 记忆蒸馏模块(get_memory_distiller/MemoryDistiller)全库未实现",
    "common.L5_0_core.kg_on_demand": "迁移遗留: 候选 L5_0_core/kg/ops/on_demand.py，待迁移清理",
    "common.L5_0_core.stream_server": "迁移遗留: 候选 L4_0_engines/api/core_modules/stream_server_core.py",
    "common.L5_0_core.opencli_runtime_types": "迁移遗留: 候选 L1_0_definitions/types/agent/runtime/types.py",
    "common.L5_0_core.module_integration": "迁移遗留: 候选 L2_0_tools/engines_toolkit/integration.py",
    "common.L5_0_core.path_canon": "自引用: 实际文件 L2_0_tools/path/canon.py，待迁移清理",
    "common.L5_0_core.backup.adaptive_frequency_attention": "迁移遗留: 候选 cognitive/attention/adaptive/frequency/attention.py",
    "common.L5_0_core.consciousness_emergence_middleware": "自引用: 实际文件 cognitive/consciousness/integrations/emergence_middleware.py",
    "common.L2_0_tools.training.teaching.ollama_teacher_adapter": "迁移遗留: 候选 L2_0_tools/training/teaching/ollama/teacher/adapter.py",
    "common.L5_0_core.visual_cognitive_bridge": "规划未落地: 视觉认知桥接尚未实现",
    "common.L5_0_core.backup.metrics_exporter": "自引用: 实际文件 cognitive/metrics/exporter.py，待迁移清理",
    "common.L5_0_core.perception_subscription_manager": "规划未落地: 感知订阅管理器尚未实现",
    "common.L5_0_core.visual_perception_adapter": "规划未落地: 视觉感知适配器尚未实现",
    "common.L5_0_core.self_optimizing_hal": "自引用: 实际文件 evolution/self_improve/self/optimizing/hal.py",
    "common.L5_0_core.sensor_pool_orchestrator": "规划未落地: 传感器池编排器尚未实现",
    "common.L5_0_core.architecture_grafts": "自引用: 实际文件 infra/architecture/grafts.py，待迁移清理",
    "common.L5_0_core.backup.code_verifier": "自引用: 实际文件 infra/code/verifier.py，待迁移清理",
    "common.L5_0_core.deployment_tier": "自引用: 实际文件 infra/deployment/tier.py，待迁移清理",
    "common.L5_0_core.global_compute_network": "自引用: 实际文件 infra/distributed/global_compute.py，待迁移清理",
    "common.L5_0_core.module_health_reporter": "规划未落地: 模块健康上报尚未实现",
    "common.L5_0_core.backup.action_recorder": "规划未落地: 行为记录器尚未实现",
    "common.L5_0_core.schema_versioned_serializer": "迁移遗留: 候选 L5_2_services/schema/versioned/serializer",
    "common.L5_0_core.parameter_pass_manager": "规划未落地: 参数传递管理器尚未实现",
    "common.L5_0_core.perception_system_adapter": "规划未落地: 感知系统适配器尚未实现",
    "common.L5_0_core.sana_world_opt": "迁移遗留: 候选 research/sana/world/opt/world.py",
    "common.L5_0_core.trellis2_engine": "规划未落地: Trellis2 引擎尚未实现",
    "common.L5_0_core.attack_surface_defense": "自引用: 实际文件 safety/security/attack/surface/defense.py",
    "common.L5_0_core.flow_cognitive_bridge": "规划未落地: 光流认知桥接尚未实现",
    "common.L5_0_core.yolo_vision_chain": "规划未落地: YOLO 视觉链尚未实现",
    "common.L5_0_core.yolo_weight_manager": "规划未落地: YOLO 权重管理尚未实现",
    "common.L5_0_core.environment_self_healer": "自引用: 实际文件 world/environment/self/healer.py，待迁移清理",
    "common.L5_0_core.hilbert_consciousness_space": "规划未落地: Hilbert 意识空间尚未实现",
    "common.L4_1_models.cognitive.kg_slice_manager": "迁移遗留: 候选 L3_0_base/models_cognitive/kg/slice_manager.py",
    "common.L4_1_models.cognitive.intent.parser_fuzzy": "迁移遗留: 候选 L4_1_models/cognitive/intent/parser.py",
    "common.L4_1_models.cognitive.unified_world_model": "规划未落地: 统一世界模型尚未实现",
    "common.L4_1_models.cognitive.cognitive_matrix": "规划未落地: 认知矩阵模型尚未实现",
    "common.L4_1_models.neural.symbolic_neural_network": "规划未落地: 符号神经网络尚未实现",
    "common.L4_1_models.neural.hieroglyphic_neural_network": "规划未落地: 象形神经网络尚未实现",
    "common.L4_1_models.snn.brain_fluid_orchestrator": "规划未落地: 脑液编排器尚未实现",
    "common.L2_0_tools.dependency.compatibility": "迁移遗留: 候选 L2_0_tools/compat.py",
    "common.L4_0_engines.api.core_modules.stream_server_routes": "迁移遗留: 候选 L5_2_services/api/servers/stream.py",
    "common.L4_0_engines.api.core_modules.stream_server_routes_api": "迁移遗留: 候选 L5_2_services/api/servers/stream.py",
    # ── 2026-09-15 幽灵引用清理登记（跨模态对齐 / 蓝牙：规划未落地） ──
    "common.L4_0_engines.cognitive.modality_align_trainer": "规划未落地: 跨模态对齐训练器(ModalityAlignTrainer)全库未实现，调用点已 try/except L8 降级",
    "common.L4_0_engines.cognitive.unified_cross_modal_align": "规划未落地: 统一跨模态对齐(UnifiedCrossModalLatentAligner)全库未实现，调用点已 try/except L8 降级",
    "common.L4_0_engines.cognitive.bluetooth": "规划未落地: 蓝牙核心(BluetoothCore)全库未实现，调用点已降级返回 unavailable",
}

PAT = re.compile(
    r'^\s*(?:from\s+(common(?:\.[A-Za-z0-9_]+)+)\s+import|import\s+(common(?:\.[A-Za-z0-9_]+)+))',
    re.M,
)


def module_to_path(mod: str):
    rel = mod.replace(".", os.sep)
    return os.path.join(SRC, rel + ".py"), os.path.join(SRC, rel, "__init__.py")


def collect_basenames() -> dict:
    idx = {}
    for root, dirs, files in os.walk(SRC):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", ".git")]
        for fn in files:
            if fn.endswith(".py"):
                idx.setdefault(fn[:-3], []).append(os.path.join(root, fn))
    return idx


def main() -> int:
    idx = collect_basenames()
    ghosts = []  # (rel_file, line, mod, base, has_same_base)
    total = 0
    for root, dirs, files in os.walk(SRC):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", ".git")]
        for fn in files:
            if not fn.endswith(".py"):
                continue
            fp = os.path.join(root, fn)
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except Exception:
                continue
            for m in PAT.finditer(content):
                mod = m.group(1) or m.group(2)
                total += 1
                py, pkg = module_to_path(mod)
                if os.path.exists(py) or os.path.exists(pkg):
                    continue
                line_no = content[:m.start()].count("\n") + 1
                base = mod.rsplit(".", 1)[-1]
                ghosts.append({
                    "file": os.path.relpath(fp, PROJECT_ROOT),
                    "line": line_no,
                    "module": mod,
                    "base": base,
                    "has_same_base": base in idx,
                })

    by_mod = defaultdict(list)
    for g in ghosts:
        by_mod[g["module"]].append(g)

    unwhitelisted = [g for g in ghosts if g["module"] not in WHITELIST]
    whitelisted = [g for g in ghosts if g["module"] in WHITELIST]

    print("=" * 72)
    print(f"模块引用完整性自检  |  total={total}  幽灵引用={len(ghosts)}  "
          f"(白名单={len(whitelisted)} / 待修复={len(unwhitelisted)})")
    print("=" * 72)

    if unwhitelisted:
        print("\n【待修复】不在白名单的幽灵引用：")
        for mod in sorted({g["module"] for g in unwhitelisted}):
            same = "✓同basename文件存在" if any(g["has_same_base"] for g in by_mod[mod]) else "✗无同basename文件"
            print(f"\n  [{mod}]  {same}")
            for g in by_mod[mod][:6]:
                print(f"      {g['file']}:{g['line']}")

    if whitelisted:
        print("\n【白名单】已显式标记的引用（规划未落地/历史遗留，不报错）：")
        for mod in sorted({g["module"] for g in whitelisted}):
            print(f"  [{mod}]  ({len(by_mod[mod])}处)  {WHITELIST[mod][:50]}")

    # JSON 报告
    report = {
        "total_refs": total,
        "ghost_count": len(ghosts),
        "unwhitelisted_count": len(unwhitelisted),
        "whitelisted_count": len(whitelisted),
        "unwhitelisted": unwhitelisted,
        "whitelist": {k: v for k, v in WHITELIST.items()
                      if any(g["module"] == k for g in ghosts)},
    }
    try:
        os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\nJSON 报告已写入: {REPORT_PATH}")
    except Exception as e:
        print(f"报告写入失败: {e}")

    return 1 if unwhitelisted else 0


if __name__ == "__main__":
    sys.exit(main())
