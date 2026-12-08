# -*- coding: utf-8 -*-
"""模型架构树基类 — 通用多模态模型权重管理

功能：
1. 通用模型节点基类，支持语言/视觉/视频/音频等多模态
2. 通用模型树基类，按品牌+世代+模态组织
3. 支持世代循环加载
4. 支持认知统筹（梯度损失计算）
5. 配置驱动

日期: 2026-09-16
P323: 从LanguageModelTree泛化而来
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import yaml

_logger = logging.getLogger("ModelArchTree")


class ModelArchTreeNode:
    """模型架构树节点基类 — 代表一个第三方模型

    子类：
    - LanguageModelNode（语言模型）
    - VisionModelNode（视觉模型）
    - VideoModelNode（视频模型）
    - AudioModelNode（音频模型）
    """

    def __init__(
        self,
        model_name: str,
        model_brand: str,
        model_generation: str,
        model_modality: str = "language",
        weights_path: Optional[str] = None,
        mapping_config: Optional[str] = None,
        hidden_dim: int = 1024,
        num_layers: int = 24,
    ):
        """初始化模型节点

        Args:
            model_name: 模型名称（如qwen2.5-1.5b）
            model_brand: 品牌（如qwen, llama, deepseek, minimax）
            model_generation: 世代（如2.5, 3, 3.5, h3）
            model_modality: 模态（language/vision/video/audio）
            weights_path: 权重文件路径
            mapping_config: 参数名映射配置路径
            hidden_dim: 模型hidden_dim
            num_layers: 层数
        """
        self.model_name = model_name
        self.model_brand = model_brand
        self.model_generation = model_generation
        self.model_modality = model_modality
        self.weights_path = Path(weights_path) if weights_path else None
        self.mapping_config = mapping_config
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # 加载状态
        self.is_loaded = False
        self.state_dict: Optional[Dict[str, torch.Tensor]] = None
        self.load_report: Optional[Dict[str, Any]] = None

        # 认知统计
        self.cognitive_stats = {
            "usage_count": 0,
            "gradient_contribution": 0.0,
            "loss_contribution": 0.0,
        }

    def load_weights(self, target_model: torch.nn.Module, device: str = "cpu") -> bool:
        """加载权重到目标模型（子类实现具体逻辑）

        Args:
            target_model: 目标模型
            device: 设备

        Returns:
            是否加载成功
        """
        raise NotImplementedError("子类必须实现load_weights方法")

    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        return {
            "name": self.model_name,
            "brand": self.model_brand,
            "generation": self.model_generation,
            "modality": self.model_modality,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "is_loaded": self.is_loaded,
        }


class ModelArchTree:
    """模型架构树基类 — 管理多个第三方模型权重

    按品牌+世代+模态组织，支持世代循环加载和认知统筹。

    子类：
    - LanguageModelTree（语言模型树）
    - VisionModelTree（视觉模型树）
    - VideoModelTree（视频模型树）
    """

    def __init__(self, config_path: Optional[str] = None):
        """初始化模型树

        Args:
            config_path: 树配置文件路径（YAML）
        """
        self.nodes: Dict[str, ModelArchTreeNode] = {}
        self.brand_tree: Dict[str, Dict[str, List[str]]] = {}
        self.modality_tree: Dict[str, List[str]] = {}
        self.current_generation: Optional[str] = None
        self.current_brand: Optional[str] = None
        self.current_modality: Optional[str] = None

        if config_path:
            self._load_config(config_path)

    def _load_config(self, config_path: str):
        """从配置文件加载模型树（子类可重写）"""
        config_file = Path(config_path)
        if not config_file.exists():
            _logger.warning(f"配置文件不存在: {config_path}")
            return

        with open(config_file, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        models = config.get("models", [])
        for model_config in models:
            node = self._create_node_from_config(model_config)
            if node:
                self.add_node(node)

        _logger.info(f"从配置加载 {len(models)} 个模型节点")

    def _create_node_from_config(self, config: Dict[str, Any]) -> Optional[ModelArchTreeNode]:
        """从配置创建节点（子类重写）"""
        try:
            return ModelArchTreeNode(
                model_name=config["name"],
                model_brand=config["brand"],
                model_generation=config["generation"],
                model_modality=config.get("modality", "language"),
                weights_path=config.get("weights_path"),
                mapping_config=config.get("mapping_config"),
                hidden_dim=config.get("hidden_dim", 1024),
                num_layers=config.get("num_layers", 24),
            )
        except KeyError as e:
            _logger.warning(f"配置缺少必要字段: {e}")
            return None

    def add_node(self, node: ModelArchTreeNode):
        """添加模型节点"""
        self.nodes[node.model_name] = node

        # 更新品牌树
        if node.model_brand not in self.brand_tree:
            self.brand_tree[node.model_brand] = {}
        if node.model_generation not in self.brand_tree[node.model_brand]:
            self.brand_tree[node.model_brand][node.model_generation] = []
        self.brand_tree[node.model_brand][node.model_generation].append(node.model_name)

        # 更新模态树
        if node.model_modality not in self.modality_tree:
            self.modality_tree[node.model_modality] = []
        self.modality_tree[node.model_modality].append(node.model_name)

    def get_node(self, model_name: str) -> Optional[ModelArchTreeNode]:
        """获取模型节点"""
        return self.nodes.get(model_name)

    def get_models_by_brand(self, brand: str) -> List[ModelArchTreeNode]:
        """按品牌获取模型列表"""
        nodes = []
        if brand in self.brand_tree:
            for generation, model_names in self.brand_tree[brand].items():
                for name in model_names:
                    if name in self.nodes:
                        nodes.append(self.nodes[name])
        return nodes

    def get_models_by_modality(self, modality: str) -> List[ModelArchTreeNode]:
        """按模态获取模型列表"""
        nodes = []
        if modality in self.modality_tree:
            for name in self.modality_tree[modality]:
                if name in self.nodes:
                    nodes.append(self.nodes[name])
        return nodes

    def get_models_by_generation(self, generation: str) -> List[ModelArchTreeNode]:
        """按世代获取模型列表"""
        nodes = []
        for brand, generations in self.brand_tree.items():
            if generation in generations:
                for name in generations[generation]:
                    if name in self.nodes:
                        nodes.append(self.nodes[name])
        return nodes

    def get_generations(self, brand: str) -> List[str]:
        """获取品牌的所有世代"""
        if brand in self.brand_tree:
            return sorted(self.brand_tree[brand].keys())
        return []

    def get_brands(self) -> List[str]:
        """获取所有品牌"""
        return sorted(self.brand_tree.keys())

    def get_modalities(self) -> List[str]:
        """获取所有模态"""
        return sorted(self.modality_tree.keys())

    def load_generation(
        self,
        brand: str,
        generation: str,
        target_model: torch.nn.Module,
        device: str = "cpu",
    ) -> List[bool]:
        """加载一个世代的所有模型权重（世代循环加载）

        Args:
            brand: 品牌
            generation: 世代
            target_model: 目标模型
            device: 设备

        Returns:
            每个模型的加载结果列表
        """
        self.current_brand = brand
        self.current_generation = generation

        models = self.get_models_by_generation(generation)
        models = [m for m in models if m.model_brand == brand]

        results = []
        for model in models:
            success = model.load_weights(target_model, device)
            results.append(success)
            model.cognitive_stats["usage_count"] += 1

        _logger.info(f"世代 {brand}-{generation} 加载完成: {sum(results)}/{len(results)} 成功")
        return results

    def cognitive_orchestration(
        self,
        loss_dict: Dict[str, float],
        gradient_dict: Dict[str, float],
    ) -> Dict[str, Any]:
        """认知统筹 — 计算品牌+世代+模态的认知梯度损失

        Args:
            loss_dict: 各模型的损失字典
            gradient_dict: 各模型的梯度字典

        Returns:
            认知统筹结果
        """
        result = {
            "brand_losses": {},
            "generation_losses": {},
            "modality_losses": {},
            "total_cognitive_loss": 0.0,
        }

        # 按品牌聚合
        for model_name, loss_val in loss_dict.items():
            if model_name in self.nodes:
                brand = self.nodes[model_name].model_brand
                if brand not in result["brand_losses"]:
                    result["brand_losses"][brand] = 0.0
                result["brand_losses"][brand] += loss_val

        # 按世代聚合
        for model_name, loss_val in loss_dict.items():
            if model_name in self.nodes:
                generation = self.nodes[model_name].model_generation
                if generation not in result["generation_losses"]:
                    result["generation_losses"][generation] = 0.0
                result["generation_losses"][generation] += loss_val

        # 按模态聚合
        for model_name, loss_val in loss_dict.items():
            if model_name in self.nodes:
                modality = self.nodes[model_name].model_modality
                if modality not in result["modality_losses"]:
                    result["modality_losses"][modality] = 0.0
                result["modality_losses"][modality] += loss_val

        # 总认知损失
        result["total_cognitive_loss"] = sum(loss_dict.values())

        # [P445 S1] 结果落地：按最低损失选主导品牌/世代并回灌树当前状态。
        # 此前只把 loss 按品牌/世代/模态求和返回 dict，不产生加权权重、不回灌
        # current_generation（全库零调用方）。基类 generation_losses 的 key 是纯
        # 世代名（无品牌前缀），可直接回灌。L8：新增 key 不破坏原返回结构；
        # 落地失败仅告警，不影响聚合结果返回。
        try:
            result["dominant_brand"] = None
            result["dominant_generation"] = None
            if result["brand_losses"]:
                result["dominant_brand"] = min(
                    result["brand_losses"], key=result["brand_losses"].get)
                self.current_brand = result["dominant_brand"]
            if result["generation_losses"]:
                result["dominant_generation"] = min(
                    result["generation_losses"], key=result["generation_losses"].get)
                self.current_generation = result["dominant_generation"]
            result["orchestration_applied"] = bool(result["dominant_generation"])
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("[P445 S1] 认知统筹落地失败（不影响返回 dict）: %s", e)

        return result

    def get_tree_summary(self) -> Dict[str, Any]:
        """获取模型树摘要"""
        return {
            "total_models": len(self.nodes),
            "brands": self.get_brands(),
            "modalities": self.get_modalities(),
            "models_by_modality": {
                mod: len(nodes) for mod, nodes in self.modality_tree.items()
            },
            "current_brand": self.current_brand,
            "current_generation": self.current_generation,
            "current_modality": self.current_modality,
        }
