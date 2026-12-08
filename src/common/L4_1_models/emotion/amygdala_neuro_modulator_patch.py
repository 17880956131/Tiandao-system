# -*- coding: utf-8 -*-
"""
杏仁核神经调制接入补丁（P569）
====================================================

把 AmygdalaEmotionModule._slow_path 第一层
Linear(emotion_dim → 64) 替换为 BaseNeuroModulator（BioLinear
三重调制），落地情绪调制门控。

接入后 _slow_path 结构：
  BaseNeuroModulator(64→64, identity)  ← 情绪调制（替换原 Linear）
  → GELU                               ← 原激活保留
  → Linear(64→32) → GELU → Linear(32→3) ← 原后续层保留

基类: AmygdalaEmotionModule
  （src/common/L4_1_models/emotion/amygdala.py）
基类源: BaseNeuroModulator
  （src/common/L3_0_base/models_neural/base_neuro_modulator.py，P567）
扩展方式: 函数式扩展（主文件 __init__ 末尾调用
  extend_amygdala_with_neuro_modulator）
不动 forward 主逻辑，只替换 _slow_path[0] 子层

设计依据：docs/validation/P569_杏仁核神经调制接入专项.md
背景链：P567（神经调制基类） → P568（基底核接入） → P569（杏仁核接入）

零回归兜底：
  - amygdala_system.yaml → neuro_modulator.enabled=false 时不接入
  - 配置缺失或加载失败时退回原结构 + 日志警告（不崩溃）
  - BaseNeuroModulator 自身 enabled=false 退回普通 Linear 前向（P567）

消费方（L5 声明）：
  - 直接：AmygdalaEmotionModule.forward → _slow_path →
    BaseNeuroModulator.forward
  - 间接：WholeBrainTrainingEngine（参数收集）
  - 监控：训练监控钩子（get_amygdala_neuro_modulation_stats）

概念分级：C1 基类（BaseNeuroModulator） ← C3 模块（Amygdala）接入
依赖方向：L4 → L3（向下依赖，合规）

创建时间：2026-10-09（P569）
"""
from __future__ import annotations

import logging
from typing import Any, Dict

import torch.nn as nn

logger = logging.getLogger(__name__)


def extend_amygdala_with_neuro_modulator(
    amygdala_instance: Any,
) -> None:
    """给 AmygdalaEmotionModule 实例的 _slow_path[0] 替换为
    BaseNeuroModulator。

    读取 amygdala_system.yaml → neuro_modulator 段；enabled=false
    或配置缺失时直接返回（零回归）。
    """
    # --- 1. 读配置（load_yaml_config 是 L2 真实接口） ---
    try:
        from common.L2_0_tools.config.config_router import (
            load_yaml_config,
        )
        cfg = load_yaml_config(
            "amygdala_system", required=False
        ) or {}
        nm_cfg = cfg.get("neuro_modulator", {}) or {}
    except Exception as e:
        logger.warning(
            f"[P569] amygdala neuro_modulator 配置加载失败，"
            f"跳过接入: {e}"
        )
        return

    if not nm_cfg.get("enabled", False):
        logger.debug(
            "[P569] neuro_modulator.enabled=false，跳过接入"
        )
        return

    # --- 2. 解析超参数（从 yaml 读，禁硬编码） ---
    try:
        enzyme_dim = int(nm_cfg.get("enzyme_dim", 5))
        activation = str(
            nm_cfg.get("activation", "identity")
        )
        bias_enabled = bool(
            nm_cfg.get("bias_enabled", True)
        )
    except (TypeError, ValueError) as e:
        logger.warning(
            f"[P569] 参数解析失败，回退默认值: {e}"
        )
        enzyme_dim, activation, bias_enabled = (
            5, "identity", True,
        )

    # --- 3. 定位接入点并校验维度 ---
    slow_path = getattr(
        amygdala_instance, "_slow_path", None
    )
    if slow_path is None or not isinstance(
        slow_path, nn.Sequential
    ):
        logger.warning(
            "[P569] _slow_path 不存在或非 Sequential，跳过"
        )
        return

    if len(slow_path) == 0:
        logger.warning("[P569] _slow_path 为空，跳过")
        return

    first_layer = slow_path[0]
    if not isinstance(first_layer, nn.Linear):
        logger.warning(
            "[P569] _slow_path[0] 非 nn.Linear "
            f"(实际 {type(first_layer).__name__})，跳过"
        )
        return

    in_dim = first_layer.in_features
    out_dim = first_layer.out_features

    # --- 4. 构造 BaseNeuroModulator 实例 ---
    try:
        from common.L3_0_base.models_neural.\
            base_neuro_modulator import BaseNeuroModulator
        neuro_modulator = BaseNeuroModulator(
            in_dim=in_dim,
            out_dim=out_dim,
            enzyme_dim=enzyme_dim,
            activation=activation,
            bias_enabled=bias_enabled,
            enabled=True,
        )
    except Exception as e:
        logger.warning(
            f"[P569] BaseNeuroModulator 实例化失败，"
            f"跳过接入: {e}"
        )
        return

    # --- 5. 替换 _slow_path[0]（保留后续 GELU/Linear） ---
    slow_path[0] = neuro_modulator

    # 暴露引用供外部监控消费（L5）
    amygdala_instance.neuro_modulator = neuro_modulator

    logger.info(
        "[P569] amygdala _slow_path[0] 接入 "
        f"BaseNeuroModulator: in={in_dim} out={out_dim} "
        f"enzyme={enzyme_dim} activation={activation}"
    )


def get_amygdala_neuro_modulation_stats(
    amygdala_instance: Any,
) -> Dict[str, Any]:
    """供训练监控消费：返回杏仁核神经调制统计。

    若未接入 neuro_modulator，返回空 dict（零回归）。
    """
    nm = getattr(amygdala_instance, "neuro_modulator", None)
    if nm is None:
        return {}
    try:
        return nm.get_modulation_stats()
    except Exception as e:
        logger.debug(
            f"[P569] get_modulation_stats 失败: {e}"
        )
        return {}
