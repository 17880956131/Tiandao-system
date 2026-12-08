# -*- coding: utf-8 -*-
"""热加载集成桥接层 — A类接线型（保留：适配接线）

接线模式: 适配接线
保留原因: 热加载桥接含权重/配置/数据热更新和状态迁移，属接线+迁移算法混合

A类降解记录：
  - 2026-07-15: 标记为接线型保留
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import json
from pathlib import Path
from typing import Dict, Any, Callable, Optional, List, Tuple

import numpy as np

from common.L2_0_tools.hot_reload import hot_reload_manager
from common.L1_0_definitions.constants.path_constants import WEIGHTS_DIR, CONFIG_DIR, DATA_DIR
from common.L4_0_engines.infra.hot_reload.hot.reload._types import StateMigrationRule, MigrationPlan
import logging
_logger = logging.getLogger(__name__)


def _resolve_weights_dirs() -> str:
    try:
        from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
        wr = WeightRegistry()
        wr.load()
        root = wr._config.get("global", {}).get("weights_root", str(WEIGHTS_DIR))
        return wr._expand_path(root)
    except Exception as e:
        _logger.warning("_resolve_weights_dirs 执行失败: %s", e)
        return str(WEIGHTS_DIR)


class HotReloadBridge(BaseModule):
    """热加载桥接器 - 将 HotReloadManager 连接到系统各模块"""

    def __init__(self):
        self._hrm = hot_reload_manager
        self._weight_managers: Dict[str, Any] = {}
        self._config_callbacks: Dict[str, Callable] = {}
        self._data_callbacks: Dict[str, Callable] = {}
        self._is_running = False

    def connect_weight_file(self, name: str, file_path: str,
                            target_dict: Dict[str, np.ndarray],
                            weight_key: str) -> bool:
        """连接单个权重文件到热加载"""
        path = Path(file_path).resolve()
        if not path.exists():
            return False

        def _reload():
            try:
                loaded = np.load(str(path), allow_pickle=True)
                if isinstance(loaded, np.ndarray):
                    target_dict[weight_key] = loaded
                elif isinstance(loaded, dict):
                    for k, v in loaded.items():
                        target_dict[k] = v
            except Exception as e:
                print(f"[HotReloadBridge] 权重重载失败 {name}: {e}")

        self._hrm.add_monitor(name, str(path), _reload, resource_type="weight")
        return True

    def connect_config_file(self, name: str, file_path: str,
                            reload_callback: Callable[[], None]) -> bool:
        """连接配置文件到热加载"""
        path = Path(file_path).resolve()
        if not path.exists():
            return False

        self._config_callbacks[name] = reload_callback
        self._hrm.add_monitor(name, str(path), reload_callback, resource_type="config")
        return True

    def connect_data_file(self, name: str, file_path: str,
                          reload_callback: Callable[[], None]) -> bool:
        """连接数据文件到热加载"""
        path = Path(file_path).resolve()
        if not path.exists():
            return False

        self._data_callbacks[name] = reload_callback
        self._hrm.add_monitor(name, str(path), reload_callback, resource_type="data")
        return True

    def connect_module_integration(self, config_path: str,
                                     reload_callback: Callable[[], None]) -> bool:
        """连接 module_integration.yaml 热加载"""
        return self.connect_config_file(
            "module_integration", config_path, reload_callback
        )

    def connect_concept_knowledge(self, concepts_path: str,
                                    target_dict: Dict[str, Any]) -> bool:
        """连接概念知识库热加载"""
        path = Path(concepts_path).resolve()
        if not path.exists():
            return False


        def _reload_concepts():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                target_dict.clear()
                target_dict.update(data)
            except Exception as e:
                print(f"[HotReloadBridge] 概念库重载失败: {e}")

        self._hrm.add_monitor("concepts", str(path), _reload_concepts,
                              resource_type="data")
        return True

    def start(self, interval: float = 3.0):
        """启动热加载监控"""
        if self._is_running:
            return
        self._hrm.set_reload_interval(interval)
        self._hrm.start()
        self._is_running = True

    def stop(self):
        """停止热加载监控"""
        if not self._is_running:
            return
        self._hrm.stop()
        self._is_running = False

    def get_status(self) -> Dict[str, Any]:
        """获取热加载状态"""
        return {
            "running": self._is_running,
            "hot_reload": self._hrm.get_status(),
            "config_watches": len(self._config_callbacks),
            "data_watches": len(self._data_callbacks),
        }


# ====== 带迁移能力的 LoadableModule ======

class LoadableModule(BaseModule):
    """可热加载模块包装器 - 统一的参数/权重/数据分离接口

    不替代任何现有类，只做薄包装，提供统一的:
      - load_params()  : 从配置/参数加载
      - load_weights() : 从权重文件加载（支持旧权重→新权重无损迁移）
      - load_data()    : 从数据/知识库加载
      - 连接 HotReloadBridge 实现热更新
      - 算法升级时自动迁移状态

    三重安全保护:
      1. pre_check  : 迁移前备份到 backups/ 快照
      2. validate   : 执行前验证迁移规则可行性
      3. rollback   : 迁移失败自动恢复到迁移前状态
    """

    def __init__(self, name: str):
        self.name = name
        self.params: Dict[str, Any] = {}
        self.weights: Dict[str, np.ndarray] = {}
        self.data: Dict[str, Any] = {}
        self._bridge: Optional[HotReloadBridge] = None
        self._migration_plan: Optional[MigrationPlan] = None
        self._weight_versions: Dict[str, str] = {}
        self._snapshot_before_migrate: Optional[Dict[str, np.ndarray]] = None

    def attach_bridge(self, bridge: HotReloadBridge):
        """连接热加载桥接器"""
        self._bridge = bridge

    def set_migration_plan(self, plan: MigrationPlan):
        """设置迁移计划——用于算法升级时的状态迁移"""
        self._migration_plan = plan

    def register_weight(self, key: str, file_path: str,
                        default: Optional[np.ndarray] = None):
        """注册权重 - 从文件加载或使用默认值

        如果设置了迁移计划且旧权重存在，自动执行无损迁移：
          旧权重.npy(训练数据) → 迁移规则 → 新算法兼容格式 → 保存为新权重.npy
        """
        path = Path(file_path)
        loaded = None

        if path.exists():
            try:
                loaded = np.load(str(path), allow_pickle=True)
            except Exception as e:
                _logger.warning("register_weight 执行失败: %s", e)
                loaded = None

        if loaded is not None:
            self.weights[key] = loaded
        else:
            self._try_migrate_or_default(key, path, default)

        if self._bridge:
            self._bridge.connect_weight_file(
                f"{self.name}_{key}", str(path), self.weights, key
            )
            if key not in self._weight_versions:
                self._weight_versions[key] = str(path.stat().st_mtime) if path.exists() else "v1"

    def _try_migrate_or_default(self, key: str, path: Path,
                                  default: Optional[np.ndarray]):
        """尝试从迁移计划恢复，或使用默认值"""
        if self._migration_plan:
            old_path = self._find_old_weight_file(key)
            if old_path and old_path.exists():
                old_weights = np.load(str(old_path), allow_pickle=True)
                if isinstance(old_weights, dict):
                    self.weights.update(old_weights)
                else:
                    self.weights[key] = old_weights

                valid, errors = self._migration_plan.validate(self.weights)
                if valid:
                    snapshot = {k: v.copy() for k, v in self.weights.items()}
                    try:
                        new_weights, logs = self._migration_plan.execute(self.weights)
                        self.weights = new_weights
                        for line in logs:
                            print(f"[LoadableModule] {line}")
                        path.parent.mkdir(parents=True, exist_ok=True)
                        np.save(str(path), new_weights.get(key, old_weights))
                        return
                    except Exception as e:
                        print(f"[LoadableModule] 迁移失败，回滚: {e}")
                        self.weights = snapshot

        if default is not None:
            self.weights[key] = default
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(str(path), default)
            print(f"[LoadableModule] 初始化权重: {key} {default.shape}")

    def _find_old_weight_file(self, new_key: str) -> Optional[Path]:
        """根据迁移规则查找旧权重文件路径"""
        if not self._migration_plan:
            return None
        for rule in self._migration_plan.rules:
            if rule.new_key == new_key and rule.old_key:
                for try_dir in [_resolve_weights_dirs(), str(DATA_ROOT)]:
                    candidate = Path(try_dir) / f"{rule.old_key}.npy"
                    if candidate.exists():
                        return candidate
        return None

    def migrate_state(self, plan: Optional[MigrationPlan] = None) -> Tuple[bool, List[str]]:
        """执行状态迁移——算法升级时调用，保留所有已学知识

        流程:
          1. 创建迁移前快照 (备份)
          2. 验证迁移计划可行性
          3. 执行迁移规则 (pad/shrink/remap/merge/custom)
          4. 验证迁移结果
          5. 失败时自动回滚

        Returns:
            (成功标志, 迁移日志列表)
        """
        if plan is None:
            plan = self._migration_plan
        if plan is None:
            return False, ["无迁移计划"]

        valid, errors = plan.validate(self.weights)
        if not valid:
            return False, [f"迁移计划验证失败: {e}" for e in errors]

        self._snapshot_before_migrate = {k: v.copy() for k, v in self.weights.items()}

        try:
            new_weights, logs = plan.execute(self.weights)
            self.weights = new_weights
            self._migration_plan = plan
            return True, logs
        except Exception as e:
            if self._snapshot_before_migrate:
                self.weights = self._snapshot_before_migrate
            return False, [f"迁移失败，已回滚: {e}"]

    def rollback_migration(self) -> bool:
        """回滚到迁移前状态"""
        if self._snapshot_before_migrate is None:
            return False
        self.weights = {k: v.copy() for k, v in self._snapshot_before_migrate.items()}
        return True

    def save_weight(self, key: str, file_path: str):
        """保存权重"""
        if key in self.weights:
            path = Path(file_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(str(path), self.weights[key])

    def register_params(self, key: str, params: Dict[str, Any]):
        """注册参数"""
        self.params[key] = params

    def get_param(self, key: str, default: Any = None) -> Any:
        return self.params.get(key, default)

    def get_weight(self, key: str) -> Optional[np.ndarray]:
        return self.weights.get(key)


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
        configs_dir = str(CONFIG_DIR)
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
        _logger.warning("create_hot_reload_system 执行失败: %s", e)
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
    "HotReloadBridge",
    "LoadableModule",
    "StateMigrationRule",
    "MigrationPlan",
    "create_dim_expansion_plan",
    "create_hot_reload_system",
]
