# -*- coding: utf-8 -*-
"""
src/common/L5_2_services/orchestrators/start/training.py — 训练启动模块
======================================================================

[P359] 从 scripts/start.py 拆分出来的训练相关命令：
  - cmd_train: 统一训练模式（WholeBrainSystem.unified_train_step）
  - cmd_pretrain: 预训练模式
  - cmd_adaptive: 自适应训练模式

每个函数都接受 argparse.Namespace，返回 exit code。
"""
from __future__ import annotations

import os
import time
import logging
import argparse
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[5]


def cmd_train(args: argparse.Namespace) -> int:
    """统一训练模式（WholeBrainSystem.unified_train_step）"""
    import json
    _log = logging.getLogger("whole_brain.model")

    steps = args.steps or 30
    interval = args.interval or 5.0
    report = args.report or str(PROJECT_ROOT / "logs" / "output" / "training_report.json")
    os.makedirs(os.path.dirname(report), exist_ok=True)

    mode = getattr(args, 'mode', 'unified')
    
    # [P299] unified 模式：使用 WholeBrainSystem.unified_train_step
    if mode == 'unified':
        _log.info("=" * 60)
        _log.info("[P299] 统一训练模式 (WholeBrainSystem.unified_train_step)")
        _log.info("=" * 60)
        try:
            from common.L5_1_system.whole_brain_system import WholeBrainSystem
            system = WholeBrainSystem.get_instance()
            _log.info("WholeBrainSystem 实例已获取")
        except Exception as e:
            _log.warning("WholeBrainSystem.get_instance() 失败 (%s), 尝试直接创建", str(e)[:80])
            try:
                from common.L5_1_system.whole_brain_system import WholeBrainSystem
                system = WholeBrainSystem()
            except Exception as e2:
                _log.error("WholeBrainSystem 创建失败: %s", str(e2)[:200])
                return 1

        last_metrics = {}
        for step in range(steps):
            try:
                metrics = system.unified_train_step(
                    no_camera=getattr(args, 'no_camera', True),
                    no_mic=getattr(args, 'no_mic', True),
                    device=getattr(args, 'device', 'cpu'),
                )
                last_metrics = metrics
                if (step + 1) % 5 == 0 or step == 0:
                    tc = metrics.get("trained_components", "?")
                    tl = metrics.get("total_loss", "?")
                    _log.info("[Step %d/%d] unified_train_step | components=%s loss=%s",
                              step + 1, steps, tc, tl)
            except Exception as e:
                _log.error("[Step %d] 训练失败: %s", step + 1, str(e)[:150])
                break

        _log.info("=" * 60)
        _log.info("[P299] 统一训练完成: %d/%d 步成功", step + 1, steps)
        _log.info("最后一步指标: %s", str(last_metrics)[:200])
        _log.info("=" * 60)

        # 写报告
        with open(report, "w", encoding="utf-8") as f:
            json.dump({"steps": steps, "final_metrics": last_metrics}, f, ensure_ascii=False, indent=2)
        _log.info("训练报告已写入: %s", report)
        return 0

    # 其他模式（legacy）
    _log.warning("未实现的训练模式: %s，回退到 unified", mode)
    return cmd_train_unified(args, steps)


def cmd_train_unified(args, steps):
    """统一训练模式（简化版）"""
    _log = logging.getLogger("whole_brain.model")
    try:
        from common.L5_1_system.whole_brain_system import WholeBrainSystem
        system = WholeBrainSystem.get_instance()
    except Exception:
        from common.L5_1_system.whole_brain_system import WholeBrainSystem
        system = WholeBrainSystem()

    for step in range(steps):
        metrics = system.unified_train_step(
            no_camera=False,  # [P363] 开启摄像头，采集真实数据
            no_mic=False,     # [P363] 开启麦克风
            device="auto",
        )
        if (step + 1) % 5 == 0:
            _log.info("[Step %d/%d] loss=%s", step + 1, steps, metrics.get("total_loss", "?"))
    return 0


def cmd_pretrain(args: argparse.Namespace) -> int:
    """预训练模式"""
    _log = logging.getLogger("tiandao.pretrain")
    _log.info("[P299] pretrain 已统一到 train --mode unified")
    # 调用统一训练
    args.mode = 'unified'
    args.no_camera = True
    args.no_mic = True
    return cmd_train(args)


def cmd_adaptive(args: argparse.Namespace) -> int:
    """自适应训练模式"""
    _log = logging.getLogger("tiandao.adaptive")
    _log.info("[P299] adaptive 已统一到 train --mode unified")
    args.mode = 'unified'
    args.no_camera = True
    args.no_mic = True
    return cmd_train(args)
