"""热加载工厂函数"""
from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L5_2_services.path.constants import CONFIG_ROOT, DATA_ROOT

from common.L1_0_definitions.types.hot_reload.migration_types import (
    StateMigrationRule,
    MigrationPlan
)
from .hot_reload_core import HotReloadBridge, LoadableModule


import logging
_logger = logging.getLogger(__name__)
def create_dim_expansion_plan(
    old_dim_map: Dict[str, Tuple[int, ...]],
    new_dim_map: Dict[str, Tuple[int, ...]],
    version_from: str = "v1",
    version_to: str = "v2",
) -> MigrationPlan:
    """快速创建维度扩展迁移计划——新算法增加了神经元

    例如: 感知层 5→10, 隐藏层 256→512
        plan = create_dim_expansion_plan(
            {"stdp_weights": (5, 256), "association": (500, 500)},
            {"stdp_weights": (10, 256), "association": (500, 500)},
        )
    """
    rules: List[StateMigrationRule] = []
    for key, old_shape in old_dim_map.items():
        new_shape = new_dim_map.get(key, old_shape)
        if new_shape == old_shape:
            rules.append(StateMigrationRule(
                old_key=key, new_key=key, action="keep",
                description=f"{key}: 维度不变"
            ))
        elif all(n >= o for n, o in zip(new_shape, old_shape)):
            rules.append(StateMigrationRule(
                old_key=key, new_key=key, action="pad",
                target_shape=new_shape, pad_value=0.0,
                description=f"{key}: 扩展 {old_shape} → {new_shape}"
            ))
        else:
            rules.append(StateMigrationRule(
                old_key=key, new_key=key, action="shrink",
                target_shape=new_shape,
                description=f"{key}: 缩减 {old_shape} → {new_shape}"
            ))
    return MigrationPlan(
        version_from=version_from, version_to=version_to,
        rules=rules,
        description=f"维度迁移: {len(rules)} 条规则",
    )


def create_hot_reload_system(
    weights_dir: str = None,
    configs_dir: str = None,
    data_dir: str = None,
) -> Dict[str, Any]:
    """工厂函数 - 一键创建完整的热加载系统

    Returns:
        dict with keys: bridge, module, status_callback
    """
    if configs_dir is None:
        configs_dir = str(CONFIG_ROOT)
    if data_dir is None:
        data_dir = str(DATA_ROOT)

    bridge = HotReloadBridge()
    module = LoadableModule("cognitive_system")
    module.attach_bridge(bridge)

    integration_path = str(Path(configs_dir) / "module_integration.yaml")
    # P327: 路由优先，路由不可用则保留原路径（降级）
    try:
        from common.L3_0_base.config.config_router import get_config_path
        _routed = get_config_path("module_integration", required=False)
        if _routed:
            integration_path = str(_routed)
    except Exception as e:
        _logger.debug("create_hot_reload_system 操作失败: %s", e)
    if Path(integration_path).exists():
        def _reload_integration():
            import yaml
            with open(integration_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            module.params["integration"] = data

        bridge.connect_module_integration(integration_path, _reload_integration)

    concepts_path = str(Path(data_dir) / "concepts.json")
    if Path(concepts_path).exists():
        bridge.connect_concept_knowledge(concepts_path, module.data)

    if weights_dir:
        cognitive_weight_path = str(Path(weights_dir) / "cognitive_matrix.npy")
        default_matrix = np.zeros((64, 128, 64, 240), dtype=np.float32)
        module.register_weight("cognitive_matrix", cognitive_weight_path, default_matrix)

        stdp_weight_path = str(Path(weights_dir) / "stdp_weights.npy")
        default_stdp = np.random.randn(5, 256).astype(np.float32) * 0.01
        module.register_weight("stdp_weights", stdp_weight_path, default_stdp)

        association_weight_path = str(Path(weights_dir) / "association_network.npy")
        default_association = np.zeros((500, 500), dtype=np.float32)
        module.register_weight("association_network", association_weight_path, default_association)

    bridge.start(interval=3.0)

    return {
        "bridge": bridge,
        "module": module,
        "hot_reload_status": bridge.get_status,
    }


__all__ = [
    "create_dim_expansion_plan",
    "create_hot_reload_system",
]

HotReloadBridge = type("HotReloadBridge", (), {})
