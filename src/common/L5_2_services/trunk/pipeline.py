"""
TiandaoTrunkPipeline — 单主干训练管道 薄壳

正本: common/L2_0_tools/training/trunk_pipeline.py
L5 扩展: 添加 BaseModule 生命周期

整改记录:
  - 2026-07-09: 96.7% 重复 L2 版本，改为薄壳继承
"""
from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
import os
from common.L1_0_definitions.brand import get_env_var
from common.L1_0_definitions.strict_init import handle_init_error

_log = get_logger("trunk")
_VERBOSE = int(get_env_var("VERBOSE", "0"))

from common.L3_0_base import BaseModule
from common.L2_0_tools.training.trunk_pipeline import (
    TiandaoTrunkPipeline as _TiandaoTrunkPipeline,
    BranchRole, BranchModule, TrunkStepResult, TrunkEpochResult, ROLE_MAP,
    TrunkDataLoader,
    resolve_device, dynamic_import, FALLBACK_CLASSES,
    SimpleTrunk_Internal, TextBranch_Internal,
)


from common.L2_0_tools.training.trunk_pipeline import TiandaoTrunkPipeline


def create_trunk_pipeline(device: str = None) -> TiandaoTrunkPipeline:
    # [DeviceRole-B3] 存量硬编码收口：缺省设备按角色注册表解析（system.orchestrator→cpu）
    from common.L2_0_tools.hardware.device_role import resolve_device_default
    return TiandaoTrunkPipeline(device=resolve_device_default(device, "system.orchestrator"))


def load_trunk_from_config(config_path=None, device=None) -> TiandaoTrunkPipeline:
    # [DeviceRole-B3] 存量硬编码收口：缺省设备按角色注册表解析（system.orchestrator→cpu）
    from common.L2_0_tools.hardware.device_role import resolve_device_default
    import yaml

    if config_path is None:
        config_path = os.path.join(os.path.dirname(__file__), "..", "..",
                                   "..", "configs", "trunk_pipeline.yaml")
        # P327: 优先走配置路由（配置文件已迁移到 training/ 子目录）；
        # 路由不可用 / 未注册 → 降级为上面的旧路径（L8 自护，不崩）
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            _routed = _get_cfg("trunk_pipeline", required=False)
            if _routed:
                config_path = _routed
        except Exception as e:  # noqa: BLE001
            handle_init_error("trunk_pipeline_l5", e, logger=_log)
            _log.warning("load_trunk_from_config 操作失败: %s", e)

    config_path = os.path.abspath(config_path)
    if not os.path.exists(config_path):
        _log.warning("配置文件不存在: %s, 返回空管道", config_path)
        return TiandaoTrunkPipeline(device=resolve_device_default(device, "system.orchestrator"))

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    training_cfg = cfg.get("training", {})
    device = resolve_device(training_cfg.get("device", resolve_device_default(device, "system.orchestrator")))
    pipe = TiandaoTrunkPipeline(device=device)

    pipe.configure(
        lr=training_cfg.get("lr", 0.001),
        weight_decay=training_cfg.get("weight_decay", 1e-5),
        grad_clip=training_cfg.get("grad_clip", 1.0),
        merge_dim=training_cfg.get("merge_dim", 256),
    )

    branches_cfg = cfg.get("branches", {})
    for bname, bcfg in branches_cfg.items():
        if not bcfg.get("enabled", True):
            _log.info("跳过禁用分支: %s", bname)
            continue

        cls = dynamic_import(bcfg.get("python_path", ""), bcfg.get("class_name", ""))
        if cls is None:
            _log.warning("无法导入分支 %s (class=%s.%s), 跳过",
                         bname, bcfg.get("python_path"), bcfg.get("class_name"))
            continue

        args = bcfg.get("args", {}) or {}
        if isinstance(args, list):
            try:
                instance = cls(*args)
            except Exception as e:  # noqa: BLE001
                handle_init_error("trunk_pipeline_l5", e, logger=_log)
                try:
                    instance = cls()
                except Exception as e2:  # noqa: BLE001
                    handle_init_error("trunk_pipeline_l5", e2, logger=_log)
                    _log.warning("实例化分支失败: %s", bname)
                    continue
        elif isinstance(args, dict):
            try:
                instance = cls(**args)
            except Exception as e:  # noqa: BLE001
                handle_init_error("trunk_pipeline_l5", e, logger=_log)
                try:
                    instance = cls()
                except Exception as e2:  # noqa: BLE001
                    handle_init_error("trunk_pipeline_l5", e2, logger=_log)
                    _log.warning("实例化分支失败: %s", bname)
                    continue
        else:
            instance = cls()

        role = ROLE_MAP.get(bcfg.get("role", ""), BranchRole.TEXT)
        pipe.attach_branch(
            bcfg.get("module_id", bname), instance, role,
            trainable=bcfg.get("trainable", True),
            lr_scale=bcfg.get("lr_scale", 1.0),
            loss_weight=bcfg.get("loss_weight", 1.0),
        )

    trunk_cfg = cfg.get("trunk", {})
    trunk_cls = dynamic_import(trunk_cfg.get("python_path", ""), trunk_cfg.get("class_name", ""))
    if trunk_cls is None:
        fallback_name = trunk_cfg.get("fallback", "SimpleTrunk_Internal")
        trunk_cls = FALLBACK_CLASSES.get(fallback_name)
    if trunk_cls is not None:
        args = trunk_cfg.get("args", {}) or {}
        try:
            trunk_instance = trunk_cls(**args) if isinstance(args, dict) else trunk_cls()
        except Exception as e:  # noqa: BLE001
            handle_init_error("trunk_pipeline_l5", e, logger=_log)
            trunk_instance = trunk_cls()
        pipe.set_trunk(trunk_instance)

    cognition_cfg = cfg.get("cognition", {})
    pipe._cognition_modules = {}
    for cname, ccfg in cognition_cfg.items():
        if not ccfg.get("enabled", True):
            continue
        cls = dynamic_import(ccfg.get("python_path", ""), ccfg.get("class_name", ""))
        if cls is None:
            continue
        args = ccfg.get("args", {}) or {}
        if isinstance(args, dict):
            try:
                instance = cls(**args)
            except Exception as e:  # noqa: BLE001
                handle_init_error("trunk_pipeline_l5", e, logger=_log)
                try:
                    instance = cls()
                except Exception as e2:  # noqa: BLE001
                    handle_init_error("trunk_pipeline_l5", e2, logger=_log)
                    continue
        else:
            instance = cls()
        pipe._cognition_modules[cname] = {
            "instance": instance,
            "trainable": ccfg.get("trainable", False),
            "lr_scale": ccfg.get("lr_scale", 0.0),
        }

    pipe.build_optimizer()
    _log.info("配置加载完成: %d 分支, 主干=%s, 认知=%d, 设备=%s",
              len(pipe._branches),
              trunk_cfg.get("class_name", "SimpleTrunk"),
              len(pipe._cognition_modules), device)

    return pipe


__all__ = [
    "TiandaoTrunkPipeline",
    "BranchRole",
    "BranchModule",
    "TrunkStepResult",
    "TrunkEpochResult",
    "TrunkDataLoader",
    "TextBranch_Internal",
    "SimpleTrunk_Internal",
    "create_trunk_pipeline",
    "load_trunk_from_config",
    "resolve_device",
    "dynamic_import",
    "FALLBACK_CLASSES",
]
