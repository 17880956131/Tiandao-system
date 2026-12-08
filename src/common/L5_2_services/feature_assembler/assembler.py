# -*- coding: utf-8 -*-

import importlib
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field

import yaml

from common.L3_0_base import BaseModule

logger = logging.getLogger(__name__)


@dataclass
class FeatureInstance:
    name: str
    description: str = ""
    category: str = ""
    components: Dict[str, Any] = field(default_factory=dict)
    topology: Dict[str, Any] = field(default_factory=dict)
    training_config: Dict[str, Any] = field(default_factory=dict)

    def forward(self, input_data: Any) -> Any:
        topo_type = self.topology.get("type", "sequential")
        connections = self.topology.get("connections", [])
        outputs = {}

        if topo_type == "sequential":
            result = input_data
            comp_order = [c["name"] for c in self._get_component_configs()]
            for cname in comp_order:
                if cname in self.components:
                    comp = self.components[cname]
                    if hasattr(comp, "step"):
                        result = comp.step(result)
                    elif hasattr(comp, "forward"):
                        result = comp.forward(result)
                    elif callable(comp):
                        result = comp(result)
                    outputs[cname] = result
            return result

        elif topo_type == "parallel_with_fusion":
            for cname, comp in self.components.items():
                if hasattr(comp, "step"):
                    outputs[cname] = comp.step(input_data)
                elif hasattr(comp, "forward"):
                    outputs[cname] = comp.forward(input_data)
                elif callable(comp):
                    outputs[cname] = comp(input_data)
            last_name = list(self.components.keys())[-1]
            return outputs.get(last_name, input_data)

        else:
            result = input_data
            for cname, comp in self.components.items():
                if hasattr(comp, "step"):
                    result = comp.step(result)
                elif hasattr(comp, "forward"):
                    result = comp.forward(result)
                elif callable(comp):
                    result = comp(result)
                outputs[cname] = result
            return result

    def _get_component_configs(self) -> List[Dict[str, Any]]:
        return []

    def get_all_params(self) -> Dict[str, Any]:
        params = {}
        for name, comp in self.components.items():
            if hasattr(comp, "get_trainable_params"):
                params[name] = comp.get_trainable_params()
            elif hasattr(comp, "parameters"):
                params[name] = list(comp.parameters())
        return params

    def __call__(self, input_data: Any) -> Any:
        return self.forward(input_data)


class FeatureAssembler(BaseModule):
    def __init__(self, config_path: Optional[str] = None):
        super().__init__()
        if config_path is None:
            config_path = self._resolve_config_path()
        self.config_path = config_path
        self._config: Dict[str, Any] = {}
        self._component_cache: Dict[str, Any] = {}
        self._feature_cache: Dict[str, FeatureInstance] = {}
        self._load_config()

    @staticmethod
    def _resolve_config_path() -> str:
        """P327 路由优先：优先从配置路由获取 feature_registry，失败回退候选路径（L8 降级）。"""
        try:
            from common.L3_0_base.config.config_router import get_config_path

            routed = get_config_path("feature_registry", required=False)
            if routed and Path(routed).is_file():
                return routed
        except Exception as e:
            logger.debug("_resolve_config_path 操作失败: %s", e)
        root = Path(__file__).resolve().parents[4]
        for rel in ("configs/common/registries/feature_registry.yaml",
                    "configs/common/registries/feature_registry.yaml"):
            candidate = root / rel
            if candidate.is_file():
                return str(candidate)
        return str(root / "configs" / "common" / "registries" / "feature_registry.yaml")

    def _load_config(self):
        cfg_path = Path(self.config_path)
        if not cfg_path.exists():
            logger.warning(f"Feature config not found: {cfg_path}")
            self._config = {"components": {}, "features": {}}
            return
        with open(cfg_path, "r", encoding="utf-8") as f:
            self._config = yaml.safe_load(f) or {}
        logger.info(f"Loaded {len(self._config.get('components', {}))} components, "
                    f"{len(self._config.get('features', {}))} features from {cfg_path.name}")

    def reload_config(self):
        self._load_config()
        self._component_cache.clear()
        self._feature_cache.clear()

    def list_components(self) -> List[str]:
        return list(self._config.get("components", {}).keys())

    def list_features(self) -> List[str]:
        return list(self._config.get("features", {}).keys())

    def get_component_info(self, comp_name: str) -> Optional[Dict[str, Any]]:
        return self._config.get("components", {}).get(comp_name)

    def get_feature_info(self, feat_name: str) -> Optional[Dict[str, Any]]:
        return self._config.get("features", {}).get(feat_name)

    def _get_component(self, comp_name: str):
        if comp_name in self._component_cache:
            return self._component_cache[comp_name]

        comp_cfg = self._config.get("components", {}).get(comp_name)
        if not comp_cfg:
            raise ValueError(f"Component not registered: {comp_name}")

        cls_path = comp_cfg.get("path", "")
        cls_name = comp_cfg.get("class", "")
        if not cls_path or not cls_name:
            raise ValueError(f"Component {comp_name} missing path/class config")

        try:
            module = importlib.import_module(cls_path)
            cls = getattr(module, cls_name)
        except (ImportError, AttributeError) as e:
            logger.warning(f"Failed to import component {comp_name}: {e}")
            raise

        init_args = {k: v for k, v in comp_cfg.items()
                     if k not in ("class", "path", "inputs", "outputs", "description")}
        try:
            instance = cls(**init_args)
        except TypeError:
            instance = cls()

        self._component_cache[comp_name] = instance
        logger.debug(f"Component '{comp_name}' instantiated")
        return instance

    def build_feature(self, feature_name: str) -> FeatureInstance:
        if feature_name in self._feature_cache:
            return self._feature_cache[feature_name]

        feat_cfg = self._config.get("features", {}).get(feature_name)
        if not feat_cfg:
            raise ValueError(f"Feature not registered: {feature_name}")

        if not feat_cfg.get("enabled", True):
            raise ValueError(f"Feature disabled: {feature_name}")

        components: Dict[str, Any] = {}
        comp_configs = feat_cfg.get("components", [])
        for comp_def in comp_configs:
            name = comp_def.get("name")
            comp_type = comp_def.get("component")
            if not name or not comp_type:
                continue
            try:
                components[name] = self._get_component(comp_type)
            except Exception as e:
                logger.warning(f"Failed to build component '{name}' ({comp_type}): {e}")

        topology = feat_cfg.get("topology", {"type": "sequential", "connections": []})
        training = feat_cfg.get("training", {})

        feat = FeatureInstance(
            name=feature_name,
            description=feat_cfg.get("description", ""),
            category=feat_cfg.get("category", ""),
            components=components,
            topology=topology,
            training_config=training,
        )
        feat._get_component_configs = lambda: comp_configs

        self._wire_components(feat, topology)
        self._feature_cache[feature_name] = feat
        logger.info(f"Feature '{feature_name}' built with {len(components)} components")
        return feat

    def _wire_components(self, feature: FeatureInstance, topology: Dict[str, Any]):
        connections = topology.get("connections", [])
        for conn in connections:
            src_name = conn.get("from")
            dst_name = conn.get("to")
            if not src_name or not dst_name:
                continue
            src_comp = feature.components.get(src_name)
            dst_comp = feature.components.get(dst_name)
            if src_comp and dst_comp and hasattr(dst_comp, "wire"):
                try:
                    dst_comp.wire(src_name, src_comp)
                except Exception as e:
                    logger.debug(f"Wire {src_name}->{dst_name} skipped: {e}")

    def has_feature(self, feature_name: str) -> bool:
        return feature_name in self._config.get("features", {})

    def has_component(self, comp_name: str) -> bool:
        return comp_name in self._config.get("components", {})
