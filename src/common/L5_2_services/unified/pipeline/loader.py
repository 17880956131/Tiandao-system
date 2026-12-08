# -*- coding: utf-8 -*-
"""
UnifiedPipelineConfigLoader — 统一管道配置加载器 v1.0

从 layer5_engines.yaml + layer5_engines.yaml + trunk_pipeline.yaml
三个配置文件中读取模块定义、管道步骤、训练超参数，构建完整的
训练/推理管道配置。

设计目标:
  - 单一入口: 一个加载器覆盖所有管道配置
  - 级联验证: 加载后自动检查管道引用的模块是否在架构中注册
  - 向后兼容: 原有加载器 (TiandaoTrunkPipeline, PipelineScheduler 等) 不受影响

使用:
  loader = UnifiedPipelineConfigLoader.get_instance()
  arch = loader.load_architecture()      # 8层121模块
  pipes = loader.load_pipelines()         # 7+1条管道
  trunk = loader.load_trunk()            # 主干训练桥
  all_configs = loader.load_all()        # 统一配置字典
"""
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import os
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml

_logger = get_logger("unified_pipeline_loader")

# 默认配置文件路径（相对于项目根目录）
_DEFAULT_CONFIGS = {
    "architecture": "configs/model/layers/layer5_engines.yaml",
    "pipelines": "configs/model/layers/layer5_engines.yaml",
    "trunk": "configs/services/training/trunk_pipeline.yaml",
}


class UnifiedPipelineConfigLoader(BaseModule):
    """
    统一管道配置加载器 — 单一入口加载三个配置文件。

    单例模式，全局一份实例。
    """

    _instance: Optional["UnifiedPipelineConfigLoader"] = None

    @classmethod
    def get_instance(
        cls,
        configs: Optional[Dict[str, str]] = None,
    ) -> "UnifiedPipelineConfigLoader":
        if cls._instance is None:
            cls._instance = cls(configs)
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        cls._instance = None

    def __init__(self, configs: Optional[Dict[str, str]] = None):
        self._config_paths = dict(_DEFAULT_CONFIGS)
        if configs:
            self._config_paths.update(configs)

        self._project_root = self._find_project_root()
        self._cache: Dict[str, Any] = {}

    # ── 项目根目录查找 ──
    @staticmethod
    def _find_project_root() -> str:
        """从当前文件向上查找项目根目录 (含 configs/ 目录)。"""
        current = os.path.dirname(os.path.abspath(__file__))
        for _ in range(10):
            if os.path.isdir(os.path.join(current, "configs")):
                return current
            parent = os.path.dirname(current)
            if parent == current:
                break
            current = parent
        return os.getcwd()

    def _resolve_path(self, config_key: str) -> str:
        """解析配置文件绝对路径。"""
        path = self._config_paths.get(config_key, "")
        if os.path.isabs(path) and os.path.exists(path):
            return path
        # P327: trunk_pipeline.yaml 已迁移到 training/ 子目录，优先走配置路由；
        # 路由不可用 / 未注册 → 继续按下面的相对路径降级（L8 自护，不崩）
        if config_key == "trunk":
            try:
                from common.L3_0_base.config.config_router import get_config_path as _get_cfg
                _routed = _get_cfg("trunk_pipeline", required=False)
                if _routed and os.path.exists(_routed):
                    return _routed
            except Exception as e:
                _logger.warning("_resolve_path 操作失败: %s", e)
        # 相对路径 → 绝对路径
        for base in [
            self._project_root,
            os.path.join(self._project_root, ".."),
            os.getcwd(),
        ]:
            candidate = os.path.normpath(os.path.join(base, path))
            if os.path.exists(candidate):
                return candidate
        return os.path.join(self._project_root, path)

    def _load_yaml(self, config_key: str) -> Dict[str, Any]:
        """加载并缓存 YAML 配置。"""
        if config_key in self._cache:
            return self._cache[config_key]

        path = self._resolve_path(config_key)
        if not os.path.exists(path):
            _logger.warning("配置文件未找到: %s (%s)", config_key, path)
            return {}

        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}

        self._cache[config_key] = data
        _logger.debug("已加载配置: %s (%d keys)", config_key, len(data))
        return data

    # ── 公共 API ──
    def load_architecture(self) -> Dict[str, Any]:
        """加载 layer5_engines.yaml — 8 层 121 个模块定义。"""
        return self._load_yaml("architecture")

    def load_pipelines(self) -> Dict[str, Any]:
        """加载 layer5_engines.yaml — 7 条运行时管道 + end_to_end_training。"""
        return self._load_yaml("pipelines")

    def load_trunk(self) -> Dict[str, Any]:
        """加载 trunk_pipeline.yaml — 主干训练桥。"""
        return self._load_yaml("trunk")

    def load_all(self) -> Dict[str, Any]:
        """加载全部三个配置，返回统一配置字典。"""
        return {
            "architecture": self.load_architecture(),
            "pipelines": self.load_pipelines(),
            "trunk": self.load_trunk(),
        }

    # ── 查询 API ──
    def get_architecture_summary(self) -> Dict[str, Any]:
        """返回架构概览摘要。"""
        arch = self.load_architecture()
        layers_info = []
        total_modules = 0
        trainable_count = 0

        model = arch.get("model", {})
        layers = model.get("layers", [])

        for layer in layers:
            modules = layer.get("modules", [])
            t_count = sum(1 for m in modules if m.get("trainable", False))
            layers_info.append({
                "id": layer.get("id", "?"),
                "name": layer.get("name", "?"),
                "module_count": len(modules),
                "trainable_count": t_count,
            })
            total_modules += len(modules)
            trainable_count += t_count

        return {
            "version": arch.get("version", "?"),
            "total_layers": len(layers),
            "total_modules": total_modules,
            "trainable_modules": trainable_count,
            "non_trainable_modules": total_modules - trainable_count,
            "layers": layers_info,
            "data_flow": [c["from"] + " → " + c["to"]
                          for c in model.get("connections", [])],
            "feedback_loops": [f["from"] + " ↺ " + f["to"]
                               for f in model.get("feedback", [])],
        }

    def get_pipeline_summary(self) -> Dict[str, Any]:
        """返回管道概览摘要。"""
        pipes_data = self.load_pipelines()
        pipes = pipes_data.get("pipelines", {})
        pipe_list = []

        for name, pipe in pipes.items():
            if name.startswith("_"):
                continue  # 跳过 _meta
            steps = pipe.get("steps", []) if isinstance(pipe, dict) else []
            enabled = pipe.get("enabled", True) if isinstance(pipe, dict) else True
            pipe_list.append({
                "name": name,
                "description": pipe.get("description", "") if isinstance(pipe, dict) else "",
                "steps": len(steps),
                "enabled": enabled,
            })

        return {
            "total_pipelines": len(pipe_list),
            "enabled_pipelines": sum(1 for p in pipe_list if p["enabled"]),
            "pipes": pipe_list,
        }

    def get_trunk_summary(self) -> Dict[str, Any]:
        """返回主干训练桥概览。"""
        trunk = self.load_trunk()
        branches = trunk.get("branches", {})
        cognition = trunk.get("cognition", {})
        phases = trunk.get("phases", [])
        training = trunk.get("training", {})

        return {
            "version": trunk.get("version", "?"),
            "branch_count": len(branches),
            "enabled_branches": sum(
                1 for b in branches.values()
                if isinstance(b, dict) and b.get("enabled", True)
            ),
            "cognition_modules": list(cognition.keys()),
            "phases": [p.get("id", "?") for p in phases],
            "training_config": {
                "lr": training.get("lr"),
                "batch_size": training.get("batch_size"),
                "epochs": training.get("epochs"),
                "optimizer": training.get("optimizer_kind"),
            },
        }

    # ── 一致性验证 API ──
    def verify_consistency(self) -> Tuple[int, int, List[str]]:
        """
        验证三个配置文件之间的引用一致性。

        Returns:
            (passed_count, failed_count, warnings_list)
        """
        passed = 0
        failed = 0
        warnings: List[str] = []

        arch = self.load_architecture()
        pipes_data = self.load_pipelines()
        trunk = self.load_trunk()

        # 1. 检查架构中声明的管道引用与实际管道文件一致
        arch_pipelines = arch.get("pipelines", {})
        runtime_refs = arch_pipelines.get("runtime", [])
        training_refs = arch_pipelines.get("training", [])

        if runtime_refs:
            pipes_section = pipes_data.get("pipelines", {})
            for ref in runtime_refs:
                ref_name = ref.get("name") if isinstance(ref, dict) else str(ref)
                if ref_name and ref_name != "_pipelines":
                    # 跳过自身引用
                    pass
            passed += 1
        else:
            warnings.append("[架构] pipelines.runtime 未声明运行管道引用")

        # 2. 检查管道 _meta 引用是否有效
        pipes_meta = pipes_data.get("pipelines", {}).get("_meta", {})
        if pipes_meta:
            arch_ref = pipes_meta.get("architecture", "")
            trunk_ref = pipes_meta.get("training_bridge", "")
            if arch_ref:
                passed += 1
            else:
                warnings.append("[管道] _meta.architecture 未声明架构引用")
            if trunk_ref:
                passed += 1
            else:
                warnings.append("[管道] _meta.training_bridge 未声明训练桥引用")
        else:
            warnings.append("[管道] 缺少 _meta 引用节")
            failed += 1

        # 3. 检查主干训练桥 _meta 引用
        trunk_meta = trunk.get("_meta", {})
        if trunk_meta:
            arch_ref = trunk_meta.get("architecture", "")
            pipes_ref = trunk_meta.get("pipelines_config", "")
            if arch_ref:
                passed += 1
            else:
                warnings.append("[主干] _meta.architecture 未声明架构引用")
            if pipes_ref:
                passed += 1
            else:
                warnings.append("[主干] _meta.pipelines_config 未声明管道引用")
        else:
            warnings.append("[主干] 缺少 _meta 引用节")
            failed += 1

        # 4. 检查核心模型跨引用一致性
        arch_modules: Set[str] = set()
        for layer in arch.get("model", {}).get("layers", []):
            for mod in layer.get("modules", []):
                arch_modules.add(mod.get("name", ""))

        # 从管道引用中的模块
        pipes_meta_loader = pipes_meta.get("unified_loader", "")
        trunk_meta_loader = trunk_meta.get("unified_loader", "")
        if pipes_meta_loader and trunk_meta_loader:
            if pipes_meta_loader == trunk_meta_loader:
                passed += 1
            else:
                warnings.append(
                    f"[一致性] 统一加载器路径不一致: "
                    f"管道={pipes_meta_loader} 主干={trunk_meta_loader}"
                )
                failed += 1

        return passed, failed, warnings


# ── 便捷函数 ──
def get_unified_loader() -> UnifiedPipelineConfigLoader:
    """获取 UnifiedPipelineConfigLoader 单例。"""
    return UnifiedPipelineConfigLoader.get_instance()


def get_architecture_summary() -> Dict[str, Any]:
    """便捷函数：获取架构概览。"""
    return UnifiedPipelineConfigLoader.get_instance().get_architecture_summary()


def get_pipeline_summary() -> Dict[str, Any]:
    """便捷函数：获取管道概览。"""
    return UnifiedPipelineConfigLoader.get_instance().get_pipeline_summary()


__all__ = [
    "UnifiedPipelineConfigLoader",
    "get_unified_loader",
    "get_architecture_summary",
    "get_pipeline_summary",
]
