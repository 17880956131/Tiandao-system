#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
真实硬件pipeline验证 — 不传模拟数据，让系统自动从摄像头/麦克风采集
"""
import sys
import time
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import logging
logging.basicConfig(level=logging.WARNING)


_logger = logging.getLogger(__name__)
def main():
    print("=" * 70)
    print("  真实硬件pipeline验证 — 摄像头+麦克风自动采集")
    print("  （不传任何模拟数据，只传文本\"你好\"，看系统能否自动采集真实音视频）")
    print("=" * 70)

    # 导入全脑组装器（与diagnose_three_layers.py一致）
    from whole_brain.assembler.registry import get_component_registry
    from whole_brain.assembler.dynamic import DynamicBrainAssembler

    print("\n  初始化全脑模型...")
    reg = get_component_registry()
    assembler = DynamicBrainAssembler(reg)
    assembler.initialize(mode="rest_default")
    print(f"  ✅ 全脑组装完成，活跃脑区: {len(assembler._regions)}")

    # ⚠️ 关键：只传text，不传vision/audio！
    # 让sensory_input阶段自动从真实摄像头/麦克风采集
    input_data = {
        "text": "你好，现在你看到了什么？听到了什么？",
    }

    print("\n  输入数据keys:", list(input_data.keys()))
    print("  ⚠️ 没有传入vision/audio，期待sensory_input阶段自动采集真实硬件数据...")
    print("\n  运行pipeline...")

    start = time.time()
    output = assembler.run_information_flow(input_data)
    elapsed = time.time() - start

    state = output.get("state", {})
    stage_results = output.get("stage_results", [])

    print(f"\n  Pipeline运行完成，耗时 {elapsed:.2f}s")

    # ── 检查sensory_input阶段结果 ──
    si_result = None
    for sr in stage_results:
        if sr.get("stage") == "sensory_input":
            si_result = sr.get("result", {})
            break

    print(f"\n  ─── sensory_input阶段 ───")
    if si_result:
        sources = si_result.get("sensory_sources", {})
        for mod, src in sources.items():
            icon = {"real": "✅", "provided": "📥", "unavailable": "❌", "missing": "❓"}.get(src, "❓")
            print(f"    {icon} {mod}: {src}")
    else:
        print("    ⚠️ 未找到sensory_input阶段结果")

    # ── 检查state中是否有真实vision数据 ──
    print(f"\n  ─── state中原始感官数据 ───")
    for key in ("vision", "audio", "text"):
        val = state.get(key)
        if val is None:
            print(f"    ❌ {key}: None")
        elif isinstance(val, np.ndarray):
            print(f"    ✅ {key}: ndarray shape={val.shape}, dtype={val.dtype}, "
                  f"mean={val.mean():.2f}, std={val.std():.2f}")
            if key == "vision" and val.size > 0:
                # 验证是真实图像（非随机噪声）
                is_real = val.std() > 10
                print(f"       {'真实图像' if is_real else '⚠️ 可能非真实图像（std<10）'}")
        elif isinstance(val, str):
            print(f"    ✅ {key}: \"{val[:60]}{'...' if len(val) > 60 else ''}\"")
        else:
            print(f"    ✅ {key}: {type(val).__name__}")

    # ── 检查编码后数据 ──
    print(f"\n  ─── 编码后感官数据 ───")
    for key in ("visual_encoded", "audio_encoded"):
        val = state.get(key)
        if val is None:
            print(f"    ❌ {key}: None")
        elif isinstance(val, np.ndarray):
            print(f"    ✅ {key}: ndarray shape={val.shape}, mean={val.mean():.4f}, std={val.std():.4f}")
        elif hasattr(val, 'shape'):
            print(f"    ✅ {key}: tensor shape={tuple(val.shape)}, mean={val.mean().item():.4f}")
        else:
            print(f"    ⚠️ {key}: {type(val).__name__}")

    # ── 检查有效输出 ──
    print(f"\n  ─── 认知输出 ───")
    lo = state.get("language_output")
    co = state.get("conditioned_output")
    if lo is not None:
        text = getattr(lo, 'main_text', str(lo)[:100])
        print(f"    language_output: \"{text}\"")
    if co is not None:
        text = getattr(co, 'text', str(co)[:100])
        print(f"    conditioned_output: \"{text}\"")

    emotion = state.get("emotion")
    if emotion:
        print(f"    emotion: {emotion}")

    # ── 保存真实摄像头帧用于验证 ──
    vision = state.get("vision")
    if vision is not None and isinstance(vision, np.ndarray) and vision.ndim == 3:
        try:
            import cv2
            out_path = PROJECT_ROOT / "data" / "real_camera_frame.jpg"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), vision)
            print(f"\n  📸 真实摄像头帧已保存: {out_path}")
        except Exception as e:
            print(f"\n  保存帧失败: {e}")

    # ── 总结 ──
    print("\n" + "=" * 70)
    real_vision = state.get("vision") is not None
    real_audio = state.get("audio") is not None
    has_output = lo is not None or co is not None
    if real_vision and has_output:
        print("  ✅ 真实硬件接入成功！系统从摄像头采集到了真实图像")
        print(f"     并通过pipeline产生了语言输出。")
    elif real_vision:
        print("  ⚠️ 摄像头数据已采集，但语言输出可能未使用视觉信息")
    else:
        print("  ❌ 硬件采集未生效，需要进一步排查")
    print("=" * 70)

    # 释放传感器资源
    try:
        from whole_brain.sensory_bridge import shutdown_sensors
        shutdown_sensors()
    except Exception as e:
        _logger.debug("main 操作失败: %s", e)

    return 0 if real_vision else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        traceback.print_exc()
        # 确保释放摄像头
        try:
            from whole_brain.sensory_bridge import shutdown_sensors
            shutdown_sensors()
        except Exception as e:
            _logger.debug("模块操作失败: %s", e)
        sys.exit(1)
