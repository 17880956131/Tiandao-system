# -*- coding: utf-8 -*-
"""集成编排器 — A类接线型（保留：编排器）

接线模式: 集成编排
保留原因: 从YAML动态构建整个系统，含拓扑排序/动态导入/子拓扑构建/数据管道，核心编排器不可降解

A类降解记录：
  - 2026-07-15: 标记为接线型保留
"""

from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L5_2_services.orchestrators.inter_system_mixin import InterSystemCommunicationMixin

import importlib
import logging
import os
from collections import deque
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

from common.L1_0_definitions.strict_init import handle_init_error
from common.L5_1_system.registry import set_integration_orchestrator, set_system
from common.L3_0_base.base.model.interface import (
    ISpikingNeuralNetwork,
    ICognitiveModel,
    INeuralModel,
    IWorldModel,
    IMemoryModel,
)

logger = logging.getLogger(__name__)


class IntegrationOrchestrator(BaseModule, InterSystemCommunicationMixin):
    """
    (P37 审计：项目共61个Orchestrator类。IntegrationOrchestrator是统一集成编排器(L5)，系统的系统，负责加载yaml+验证配置+拓扑排序+硬件自适应+构建TiandaoSystem单例。)
    统一集成编排器 - 系统的系统
    
    职责（配置驱动架构 - 唯一权威）：
    1. 加载 module_integration.yaml 及子配置
    2. 验证配置完整性（模块注册、依赖、拓扑、管道）
    3. 拓扑排序计算初始化顺序
    4. 硬件自适应配置
    5. 构建并管理 WholeBrainSystem 单例
    6. 提供 get_system() 统一入口
    
    配置结构（module_integration.yaml）：
    - modules: 32个模块注册（路径/依赖/导出/层级）
    - topologies: 2个子拓扑（SNN内部拓扑 + 认知循环拓扑）
    - pipelines: 5条全局管道（端到端数据流）
    - init_order: 拓扑排序启动顺序
    - hardware_profiles: 3档硬件自适应
    - alias_map: 25个短别名
    - schedule: 管道频率 + 并发策略
    """
    
    _instance = None  # 编排器单例
    _system_singleton = None  # WholeBrainSystem 单例
    
    def __new__(cls, config_path: Optional[str] = None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, config_path: Optional[str] = None):
        if self._initialized:
            return
        self._initialized = True
        set_integration_orchestrator(self)
        
        if config_path is None:
            try:
                from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
                config_root = PROJECT_ROOT / "configs"
            except Exception as e:  # noqa: BLE001
                handle_init_error("integration_orchestrator", e, logger=logger)
                config_root = Path(__file__).parent.parent.parent.parent / "configs"
            config_path = str(config_root / "module_integration.yaml")
            # P327: 路由优先，路由不可用则保留原路径（降级）
            try:
                from common.L3_0_base.config.config_router import get_config_path
                _routed = get_config_path("module_integration", required=False)
                if _routed:
                    config_path = str(_routed)
            except Exception as e:  # noqa: BLE001
                handle_init_error("integration_orchestrator", e, logger=logger)
                logger.debug("__init__ 操作失败: %s", e)
        self.config_path = config_path
        self.config: Dict[str, Any] = {}
        self.modules: Dict[str, Any] = {}
        self.topologies: Dict[str, Any] = {}
        self.pipelines: Dict[str, Any] = {}
        self._loaded_instances: Dict[str, Any] = {}
        self._init_order: List[str] = []
        self._hardware_profile: Optional[Dict[str, Any]] = None
        
        # 加载配置并计算初始化顺序
        self.load_config()
        if self.config:
            # 使用配置中的 init_order 或计算拓扑排序
            self._init_order = self.config.get("init_order", self.compute_init_order())
            # 自动检测硬件配置
            self._hardware_profile = self.detect_hardware_profile()

        # [P144] 系统间通讯初始化 — 能力声明 + 服务发现 + 任务协商
        self._init_inter_system_communication()

    @classmethod
    def get_instance(cls) -> "IntegrationOrchestrator":
        """获取编排器单例"""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    @classmethod
    def get_system(cls) -> "WholeBrainSystem":
        """
        获取 WholeBrainSystem 单例 - 统一入口
        
        这是获取系统实例的唯一正确方式，避免多处独立创建导致的状态不一致。
        使用延迟初始化：首次调用时构建系统，之后返回同一个实例。
        
        构建流程：
        1. 加载 module_integration.yaml 配置
        2. 【新增】自动扫描并注册未注册的模块
        3. 验证配置完整性
        4. 创建 WholeBrainSystem 单例（会自动执行初始化）
        5. 将配置数据注入系统
        
        Returns:
            WholeBrainSystem: 系统单例实例
            
        Raises:
            RuntimeError: 如果构建失败
        """
        if cls._system_singleton is not None:
            return cls._system_singleton
        
        logger.info("=" * 60)
        logger.info("  IntegrationOrchestrator.get_system() - 系统构建")
        logger.info("=" * 60)
        
        # 获取编排器实例（加载配置）
        orchestrator = cls.get_instance()
        
        # ── 自动模块注册（新增） ──
        orchestrator._run_auto_module_registration()
        
        # 验证配置（自动注册后重新验证）
        valid, errors = orchestrator.validate_config()
        if not valid:
            logger.warning(f"配置验证问题: {errors[:3]}")
        
        # 延迟导入避免循环依赖
        try:
            from common.L5_1_system.whole_brain_system import WholeBrainSystem

            # 创建系统实例（使用单例模式，会自动执行初始化）
            cls._system_singleton = WholeBrainSystem.get_instance()
            set_system(cls._system_singleton)

            # 注入编排器配置到系统
            cls._system_singleton._orchestrator_config = orchestrator.config
            cls._system_singleton._init_order = orchestrator._init_order
            cls._system_singleton._hardware_profile = orchestrator._hardware_profile

            # ── 动态属性注入
            injection_result = orchestrator.inject_dynamic_attrs(cls._system_singleton)
            logger.info(
                "[动态属性] 注入 %d 模块, 跳过 %d, 错误 %d",
                len(injection_result.get("injected", [])),
                len(injection_result.get("skipped", [])),
                len(injection_result.get("errors", [])),
            )

            # 向后兼容：保留旧的 _loaded_instances 合并逻辑
            for module_key, module_info in orchestrator._loaded_instances.items():
                if module_info.get("status") == "ok":
                    module = module_info.get("module")
                    if module and hasattr(cls._system_singleton, module_key):
                        if getattr(cls._system_singleton, module_key, None) is None:
                            setattr(cls._system_singleton, module_key, module)

            logger.info(
                "系统构建完成: %d 模块配置, %d 已加载",
                len(orchestrator._init_order),
                len(orchestrator._loaded_instances),
            )

            # 注册所有服务到 common.L3_0_base.service_locator（engines 层通过它访问 runtime 服务）
            try:
                from common.L5_2_services.registry.service_registry import register_all_services
                register_all_services()
                logger.info("服务定位器: 所有服务已注册")
            except Exception as e:  # noqa: BLE001
                handle_init_error("integration_orchestrator", e, logger=logger)
                logger.warning(f"服务注册失败（非致命）: {e}")

            return cls._system_singleton

        except Exception as e:
            logger.error(f"构建 WholeBrainSystem 失败: {e}")
            raise RuntimeError(f"系统构建失败: {e}") from e
    
    @classmethod
    def reset_system(cls):
        """重置系统单例（用于测试或重载）"""
        if cls._system_singleton is not None:
            logger.info("重置 WholeBrainSystem 单例")
            cls._system_singleton = None

    def load_config(self) -> Dict[str, Any]:
        """加载统一集成配置（含 _import_dir 子文件目录）"""
        try:
            import yaml
        except ImportError:
            logger.error("PyYAML不可用，无法加载集成配置")
            return {}

        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                self.config = yaml.safe_load(f) or {}
            logger.info(f"加载集成配置: {self.config.get('description', 'unknown')}")

            # ── 子文件目录加载（_import_dir） ──
            config_dir = Path(self.config_path).parent
            import_dir = self.config.get("_import_dir")
            if import_dir:
                sub_dir = config_dir / import_dir
                if sub_dir.is_dir():
                    sub_files = sorted(sub_dir.glob("*.yaml"))
                    for sub_file in sub_files:
                        try:
                            with open(sub_file, "r", encoding="utf-8") as f:
                                sub_cfg = yaml.safe_load(f) or {}
                            self._merge_sub_config(sub_cfg)
                        except Exception as e:  # noqa: BLE001
                            handle_init_error("integration_orchestrator", e, logger=logger)
                            logger.warning(f"子配置 {sub_file.name} 加载失败: {e}")
                    logger.info(f"合并 {len(sub_files)} 个子配置文件")

            # ── 显式 _import 列表 ──
            for import_path in self.config.get("_import", []) or []:
                try:
                    target = config_dir / import_path
                    with open(target, "r", encoding="utf-8") as f:
                        sub_cfg = yaml.safe_load(f) or {}
                    self._merge_sub_config(sub_cfg)
                except Exception as e:  # noqa: BLE001
                    handle_init_error("integration_orchestrator", e, logger=logger)
                    logger.warning(f"显式导入 {import_path} 失败: {e}")

            return self.config
        except FileNotFoundError:
            logger.warning(f"配置文件不存在: {self.config_path}")
            return {}
        except Exception as e:  # noqa: BLE001
            handle_init_error("integration_orchestrator", e, logger=logger)
            logger.error(f"加载配置失败: {e}")
            return {}

    def _merge_sub_config(self, sub_cfg: Dict[str, Any]) -> None:
        """合并子配置到 self.config（顶层 dict 合并嵌套，列表追加）"""
        for key, value in sub_cfg.items():
            if key.startswith("_"):
                continue
            if isinstance(value, dict) and isinstance(self.config.get(key), dict):
                self.config[key].update(value)
            elif isinstance(value, list) and isinstance(self.config.get(key), list):
                self.config[key].extend(value)
            else:
                self.config[key] = value

    def validate_config(self) -> Tuple[bool, List[str]]:
        """验证配置完整性"""
        errors: List[str] = []

        if not self.config:
            errors.append("配置为空")
            return False, errors

        modules = self.config.get("modules", {})
        if not modules:
            errors.append("没有定义任何模块")

        for module_key, module_info in modules.items():
            if not (module_info.get("module_id") or module_key):
                errors.append(f"模块 {module_key} 缺少 module_id")
            if not module_info.get("python_path"):
                errors.append(f"模块 {module_key} 缺少 python_path")

        pipelines = self.config.get("pipelines", {})
        for pipe_name, pipe_config in pipelines.items():
            # 跳过引用声明型配置（值为 list）和元数据键
            if not isinstance(pipe_config, dict) or pipe_name.startswith("_"):
                continue
            # 声明型管道配置（无 steps/stages，仅有 description/input_from 等声明）
            # 与步骤型管道配置（有 steps 列表）都是合法的
            if not pipe_config.get("steps") and not pipe_config.get("stages"):
                continue
            for step in pipe_config.get("steps", []):
                module_ref = step.get("module")
                if module_ref and module_ref not in modules:
                    errors.append(f"管道 {pipe_name} 引用了未注册的模块: {module_ref}")

        init_order = self.config.get("init_order", [])
        for module_key in init_order:
            if module_key not in modules:
                errors.append(f"init_order 引用了未注册的模块: {module_key}")

        return len(errors) == 0, errors

    def compute_init_order(self) -> List[str]:
        """拓扑排序计算初始化顺序"""
        modules = self.config.get("modules", {})

        in_degree: Dict[str, int] = {k: 0 for k in modules}
        graph: Dict[str, List[str]] = {k: [] for k in modules}

        for module_key, module_info in modules.items():
            deps = module_info.get("dependencies", [])
            for dep in deps:
                if dep in modules:
                    graph[dep].append(module_key)
                    in_degree[module_key] += 1

        queue = deque([k for k, v in in_degree.items() if v == 0])
        order: List[str] = []

        while queue:
            node = queue.popleft()
            order.append(node)
            for neighbor in graph[node]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if len(order) != len(modules):
            remaining = set(modules.keys()) - set(order)
            logger.warning(f"检测到循环依赖，剩余模块: {remaining}")
            order.extend(remaining)

        return order

    def detect_hardware_profile(self) -> Dict[str, Any]:
        """自动检测硬件配置并匹配最优profile"""
        profiles = self.config.get("hardware_profiles", {})

        try:
            if os.name == "nt":
                # [P515 修复] Windows ctypes 直读（去 psutil）
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                _st = _w32.mem_status()
                ram_gb = int(_st[0] / (1024 ** 3)) if _st else 16
                cpu_count = os.cpu_count() or 8
            else:
                import psutil
                ram_gb = int(psutil.virtual_memory().total / (1024**3))
                cpu_count = psutil.cpu_count(logical=True) or 8
        except ImportError:
            ram_gb = 16
            cpu_count = 8

        has_npu = False
        try:
            import openvino as ov
            core = ov.Core()
            has_npu = "NPU" in core.available_devices
        except ImportError as e:
            logger.debug("detect_hardware_profile 操作失败: %s", e)

        scores: Dict[str, float] = {}
        for name, profile in profiles.items():
            score = 0.0
            cpu_diff = abs(profile.get("cpu_cores", 8) - cpu_count)
            ram_diff = abs(profile.get("ram_gb", 16) - ram_gb)
            score -= cpu_diff * 0.1 + ram_diff * 0.05
            if profile.get("has_npu") == has_npu:
                score += 2.0
            if profile.get("has_discrete_gpu", False):
                try:
                    import torch
                    if torch.cuda.is_available():
                        score += 3.0
                except ImportError as e:
                    logger.debug("detect_hardware_profile 操作失败: %s", e)
            scores[name] = score

        if scores:
            best = max(scores, key=scores.get)
            self._hardware_profile = profiles[best]
            logger.info(f"硬件配置匹配: {best}")
            return profiles[best]

        return profiles.get("low_end_laptop", {})

    def build_system(self) -> Dict[str, Any]:
        """构建整个系统"""
        self.load_config()
        valid, errors = self.validate_config()
        if not valid:
            logger.error(f"配置验证失败: {errors}")
            return {"status": "error", "errors": errors}

        self._init_order = self.config.get("init_order", self.compute_init_order())
        logger.info(f"初始化顺序: {self._init_order}")

        profile = self.detect_hardware_profile()

        system = {"modules": {}, "topologies": {}, "pipelines": {}, "status": "building"}

        for module_key in self._init_order:
            result = self._init_module(module_key)
            if result:
                system["modules"][module_key] = result

        for topo_name, topo_config in self.config.get("topologies", {}).items():
            system["topologies"][topo_name] = topo_config

        system["pipelines"] = self.config.get("pipelines", {})
        system["hardware_profile"] = profile
        system["status"] = "ready"
        system["module_count"] = len(system["modules"])
        system["pipeline_count"] = len(system["pipelines"])

        logger.info(f"系统构建完成: {system['module_count']} 模块, {system['pipeline_count']} 管道")
        return system

    def _init_module(self, module_key: str) -> Optional[Dict[str, Any]]:
        """初始化单个模块"""
        modules = self.config.get("modules", {})
        info = modules.get(module_key)

        if not info:
            logger.warning(f"模块未注册: {module_key}")
            return None

        if not info.get("enabled", True):
            logger.info(f"模块已禁用: {module_key}")
            return None

        result: Dict[str, Any] = {
            "key": module_key,
            "id": info["module_id"],
            "path": info["python_path"],
            "status": "pending",
            "exports": info.get("exports", []),
            "layer": info.get("layer", "unknown"),
        }

        try:
            module = importlib.import_module(info["python_path"])
            result["imported"] = True
            result["module"] = module

            available_exports = []
            for export_name in info.get("exports", []):
                if hasattr(module, export_name):
                    available_exports.append(export_name)

            result["available_exports"] = available_exports
            result["status"] = "ok"
            logger.debug(f"模块初始化成功: {module_key} ({len(available_exports)} 导出)")

        except ImportError as e:
            result["imported"] = False
            result["status"] = "import_error"
            result["error"] = str(e)
            logger.warning(f"模块导入失败 {module_key}: {e}")

        except Exception as e:  # noqa: BLE001
            handle_init_error("integration_orchestrator", e, logger=logger)
            result["imported"] = False
            result["status"] = "error"
            result["error"] = str(e)
            logger.error(f"模块初始化失败 {module_key}: {e}")

        self._loaded_instances[module_key] = result
        return result

    def get_module(self, module_key: str) -> Optional[Any]:
        """获取已加载的模块实例"""
        instance = self._loaded_instances.get(module_key, {})
        return instance.get("module")

    def get_available_modules(self) -> List[str]:
        """获取所有成功加载的模块列表"""
        return [
            k for k, v in self._loaded_instances.items()
            if v.get("status") == "ok"
        ]

    def get_pipeline(self, pipeline_name: str) -> Optional[Dict[str, Any]]:
        """获取指定管道定义"""
        pipelines = self.config.get("pipelines", {})
        return pipelines.get(pipeline_name)

    def get_topology(self, topology_name: str) -> Optional[Dict[str, Any]]:
        """获取指定子拓扑定义"""
        topologies = self.config.get("topologies", {})
        return topologies.get(topology_name)

    def get_module_graph(self) -> Dict[str, Any]:
        """生成模块依赖关系图（供可视化用）"""
        modules = self.config.get("modules", {})
        nodes = []
        edges = []

        for key, info in modules.items():
            nodes.append({
                "id": key,
                "label": info.get("description", key),
                "layer": info.get("layer", "unknown"),
                "enabled": info.get("enabled", True),
                "exports": len(info.get("exports", [])),
            })

        for key, info in modules.items():
            for dep in info.get("dependencies", []):
                if dep in modules:
                    edges.append({"from": dep, "to": key, "type": "dependency"})

        return {"nodes": nodes, "edges": edges}

    def get_status(self) -> Dict[str, Any]:
        """获取编排器状态"""
        total = len(self._loaded_instances)
        ok = sum(1 for v in self._loaded_instances.values() if v.get("status") == "ok")
        failed = sum(1 for v in self._loaded_instances.values() if v.get("status") != "ok")

        return {
            "total_modules": total,
            "loaded": ok,
            "failed": failed,
            "pipelines_defined": len(self.config.get("pipelines", {})),
            "topologies_defined": len(self.config.get("topologies", {})),
            "hardware_profile": (
                self._hardware_profile.get("description", "unknown")
                if self._hardware_profile else "not detected"
            ),
            "init_order": self._init_order[:5] + ["..."] if len(self._init_order) > 5 else self._init_order,
        }

    def resolve_alias(self, alias: str) -> Optional[str]:
        """将短别名解析为完整的模块key"""
        alias_map = self.config.get("alias_map", {})
        return alias_map.get(alias.lower())

    def get_region_map(self) -> Dict[str, Dict[str, Any]]:
        """获取神经元分区映射 — 每个模块layer → 区域(皮层)

        将模块的 layer 字段映射为生物学类比:
          core       → 脑干 (基础系统)
          models     → 皮层 (认知中枢)
          execution  → 运动皮层 (动作输出)
          visual     → 视觉皮层 (感知输入)

        Returns:
            {layer_name: {modules: [...], count: N, backends: [...]}}
        """
        modules = self.config.get("modules", {})
        region_map: Dict[str, Dict[str, Any]] = {}
        for key, info in modules.items():
            layer = info.get("layer", "unknown")
            if layer not in region_map:
                region_map[layer] = {"modules": [], "count": 0, "backends": []}
            region_map[layer]["modules"].append(key)
            region_map[layer]["count"] += 1
            region_map[layer]["backends"].append(info.get("python_path", ""))
        return region_map

    def get_connection_map(self) -> List[Dict[str, Any]]:
        """获取区域连接图 — 从 pipelines 提取所有跨模块连接

        Returns:
            [{from_region: layer, to_region: layer, via_pipeline: name, frequency: Hz}]
        """
        modules = self.config.get("modules", {})
        pipelines = self.config.get("pipelines", {})
        schedule = self.config.get("schedule", {})
        freqs = schedule.get("pipeline_frequencies", {})

        connections: List[Dict[str, Any]] = []
        for pipe_name, pipe_config in pipelines.items():
            steps = pipe_config.get("steps", [])
            for i in range(len(steps) - 1):
                from_mod = steps[i].get("module", "")
                to_mod = steps[i + 1].get("module", "")
                from_layer = modules.get(from_mod, {}).get("layer", "?")
                to_layer = modules.get(to_mod, {}).get("layer", "?")
                connections.append({
                    "from_region": from_mod,
                    "from_layer": from_layer,
                    "to_region": to_mod,
                    "to_layer": to_layer,
                    "via_pipeline": pipe_name,
                    "frequency_hz": freqs.get(pipe_name, schedule.get("default_frequency", 30)),
                    "loop_back": steps[i + 1].get("loop_back", False),
                })
        return connections

    def get_performance_report(self) -> Dict[str, Any]:
        """获取各模块/管道的性能报告"""
        loaded = self.get_available_modules()
        region_map = self.get_region_map()
        pipelines = self.config.get("pipelines", {})

        return {
            "regions": {k: {"modules": v["count"]} for k, v in region_map.items()},
            "modules_loaded": len(loaded),
            "modules_total": len(self._loaded_instances),
            "pipelines_active": len(pipelines),
            "connections": len(self.get_connection_map()),
            "hardware": (
                self._hardware_profile.get("description", "unknown")
                if self._hardware_profile else "not detected"
            ),
        }

    # ═══════════════════════════════════════════════════════
    #  统一接口协调 (IModel 体系)
    # ═══════════════════════════════════════════════════════

    def classify_by_interface(self) -> Dict[str, List[str]]:
        """
        按 IModel 接口对已加载模块进行分类

        Returns:
            {
                "ISpikingNeuralNetwork": ["snn_processor", ...],
                "ICognitiveModel": ["cognitive_core", ...],
                "INeuralModel": ["cnn", "mlp", ...],
                "IWorldModel": ["base_world_model", ...],
                "IMemoryModel": ["memory_system", ...],
                "unclassified": ["tool_registry", ...],
            }
        """
        interface_checks = {
            "ISpikingNeuralNetwork": lambda m: isinstance(m, ISpikingNeuralNetwork),
            "ICognitiveModel": lambda m: isinstance(m, ICognitiveModel),
            "INeuralModel": lambda m: isinstance(m, INeuralModel),
            "IWorldModel": lambda m: isinstance(m, IWorldModel),
            "IMemoryModel": lambda m: isinstance(m, IMemoryModel),
        }

        classified: Dict[str, List[str]] = {k: [] for k in interface_checks}
        classified["unclassified"] = []

        for module_key, instance_info in self._loaded_instances.items():
            if instance_info.get("status") != "ok":
                continue
            instance = instance_info.get("module")
            if instance is None:
                continue

            assigned = False
            for iface_name, check_fn in interface_checks.items():
                try:
                    exports = instance_info.get("exports", [])
                    for exp in exports:
                        if hasattr(instance, exp):
                            obj = getattr(instance, exp)
                            if isinstance(obj, type):
                                try:
                                    obj = obj()
                                except Exception:
                                    continue
                            if check_fn(obj):
                                classified[iface_name].append(module_key)
                                assigned = True
                                break
                    if assigned:
                        break
                except Exception as e:
                    logger.debug("classify_by_interface 操作失败: %s", e)

            if not assigned:
                classified["unclassified"].append(module_key)

        return classified

    def get_interface_status(self) -> Dict[str, Any]:
        """
        获取接口覆盖状态报告

        Returns:
            {
                "interfaces": { "ISpikingNeuralNetwork": {"count": 1, "modules": [...]}, ... },
                "total_classified": N,
                "coverage_rate": 0.X,
            }
        """
        classified = self.classify_by_interface()
        total_ok = sum(
            1 for v in self._loaded_instances.values()
            if v.get("status") == "ok"
        )
        total_classified = sum(
            len(v) for k, v in classified.items() if k != "unclassified"
        )

        interface_report = {}
        for iface_name, modules in classified.items():
            if iface_name == "unclassified":
                continue
            interface_report[iface_name] = {
                "count": len(modules),
                "modules": modules,
            }

        return {
            "interfaces": interface_report,
            "unclassified": classified.get("unclassified", []),
            "total_loaded": total_ok,
            "total_classified": total_classified,
            "coverage_rate": (
                total_classified / max(1, total_ok)
            ),
        }

    # ═══════════════════════════════════════════════════════
    #  动态属性注入 / 动态模型构建 / 统一训练入口
    #  (新增功能 - 解决硬编码问题)
    # ═══════════════════════════════════════════════════════

    def discover_unregistered_modules(self, src_root: Optional[str] = None
                                       ) -> List[Dict[str, Any]]:
        """
        扫描 src/ 源码树下的 Python 文件，找出 module_integration.yaml
        中尚未注册的模块。

        返回: [{"name": "...", "python_path": "...", "file": "..."}, ...]
        """
        from pathlib import Path
        import os
        import re

        if src_root is None:
            # 尝试通过当前文件路径推导
            here = Path(__file__).resolve().parent  # tiandao/core
            tiandao_root = here.parent
            src_root = str(tiandao_root)

        registered_paths = set()
        modules_cfg = self.config.get("modules", {}) or {}
        for _k, info in modules_cfg.items():
            p = info.get("python_path", "")
            if p:
                registered_paths.add(p)

        # 扫描所有 .py 文件（忽略 __init__）
        found: List[Dict[str, Any]] = []
        src_path = Path(src_root)
        for py_file in sorted(src_path.rglob("*.py")):
            if py_file.stem.startswith("__"):
                continue
            # 计算 python 点路径
            try:
                rel = py_file.relative_to(src_path.parent)  # tiandao/xxx/yyy.py
            except Exception:
                continue
            parts = list(rel.parts)
            parts[-1] = parts[-1].replace(".py", "")  # 去掉 .py
            python_path = ".".join(parts)

            if python_path in registered_paths:
                continue
            # 同目录已被其他形式注册也跳过（如整个包被注册）
            if any(p.startswith(python_path) for p in registered_paths):
                continue

            found.append({
                "name": py_file.stem,
                "python_path": python_path,
                "file": str(py_file),
            })

        return found

    def inject_dynamic_attrs(self, system: Any) -> Dict[str, Any]:
        result = {"injected": [], "skipped": [], "errors": []}

        modules_cfg = self.config.get("modules", {}) or {}
        order = self._init_order or list(modules_cfg.keys())

        for module_key in order:
            info = modules_cfg.get(module_key)
            if not info:
                continue
            if not info.get("enabled", True):
                result["skipped"].append(module_key)
                continue

            python_path = info.get("python_path", "")
            if not python_path:
                result["errors"].append(f"{module_key}: 无 python_path")
                continue

            try:
                module = importlib.import_module(python_path)
                exports = info.get("exports", []) or []
                instance = None
                for exp in exports:
                    if hasattr(module, exp):
                        obj = getattr(module, exp)
                        if isinstance(obj, type):
                            try:
                                instance = obj()
                            except Exception as e:  # noqa: BLE001
                                handle_init_error("integration_orchestrator", e, logger=logger)
                                instance = obj
                        else:
                            instance = obj
                        break
                if instance is None:
                    instance = module

                setattr(system, module_key, instance)
                result["injected"].append(module_key)
            except Exception as exc:  # noqa: BLE001
                handle_init_error("integration_orchestrator", exc, logger=logger)
                result["errors"].append(f"{module_key}: {exc}")

        logger.info("[动态属性] 注入 %d 模块, 跳过 %d, 错误 %d",
                    len(result["injected"]),
                    len(result["skipped"]), len(result["errors"]))
        return result

    def build_model_architecture(self, system: Any) -> Any:
        """从 configs/services/resources/model_architecture.yaml 构建主模型架构并注入到 system。"""
        try:
            from common.L4_0_engines.modeling.model.architecture_builder import (
                ModelArchitectureBuilder,
            )
            base = os.path.dirname(os.path.abspath(__file__))
            config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(base))),
                                      "configs", "modules", "_model_architecture.yaml")
            builder = ModelArchitectureBuilder(config_path)
            model = builder.build()
            setattr(system, "model_architecture", model)
            logger.info("[模型架构] 已构建: %d 层, 主模型=%s",
                       len(model.layers),
                       type(model.main_module).__name__ if model.main_module else "None")
            return model
        except Exception as exc:  # noqa: BLE001
            handle_init_error("integration_orchestrator", exc, logger=logger)
            logger.warning("[模型架构] 构建跳过: %s", exc)
            return None

    def _run_auto_module_registration(self):
        """
        自动扫描并注册未注册的模块

        在系统启动时自动执行，扫描所有Python文件，检测未注册的模块，
        并将其自动注入到 module_integration.yaml 配置文件中。
        
        工作流程：
        1. 初始化自动注册服务
        2. 执行扫描注册
        3. 如果有新模块注册，重新加载配置并重新计算初始化顺序
        """
        try:
            from common.L4_0_engines.infra.registry.auto.register.service import (
                get_auto_register_service,
                initialize_auto_register_service,
                run_auto_register_on_startup,
            )
            
            # 初始化自动注册服务
            service = get_auto_register_service()
            initialize_auto_register_service({
                "enabled": True,
                "scan_on_startup": True,
                "auto_reload_after_register": True,
            })
            
            # 执行自动注册
            result = run_auto_register_on_startup()
            
            if result.get("success"):
                newly_registered = result.get("newly_registered", 0)
                if newly_registered > 0:
                    logger.info(f"[自动注册] 成功注册 {newly_registered} 个新模块")
                    
                    # 重新加载配置（包含新注册的模块）
                    self.load_config()
                    
                    # 重新计算初始化顺序
                    self._init_order = self.config.get("init_order", self.compute_init_order())
                    logger.info(f"[自动注册] 重新加载配置完成，新初始化顺序共 {len(self._init_order)} 个模块")
                else:
                    logger.info(f"[自动注册] 扫描完成，无新模块")
            else:
                logger.warning(f"[自动注册] 执行失败: {result.get('error')}")
                
        except Exception as e:  # noqa: BLE001
            handle_init_error("integration_orchestrator", e, logger=logger)
            # 自动注册失败不应阻止系统启动
            logger.warning(f"[自动注册] 服务初始化失败: {e}")


def create_orchestrator(config_path: Optional[str] = None) -> IntegrationOrchestrator:
    """工厂函数 - 创建集成编排器"""
    return IntegrationOrchestrator(config_path)


__all__ = [
    "IntegrationOrchestrator",
    "create_orchestrator",
]

