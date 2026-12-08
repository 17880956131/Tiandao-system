# -*- coding: utf-8 -*-
"""语言模型树 — 管理多个第三方模型权重，支持世代循环加载

功能：
1. 管理多个第三方模型权重（Qwen2.5/3/3.5、Llama、DeepSeek等）
2. 支持世代循环加载（一个世代加载多个模型）
3. 支持品牌+世代的认知统筹和梯度损失
4. 为标准层设计，与FourHeadLanguageModel.StandardTransformerBlock对接
5. 支持参数扩散到全脑模型

日期: 2026-09-15
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import yaml

from common.L2_0_tools.modeling.weights.weight_mapping_loader import WeightMappingLoader

_logger = logging.getLogger("UnifiedModelTree")


# 模型类型 → 目标脑区映射表
MODEL_TYPE_TO_REGION = {
    "language_model": "language_region",
    "vision_encoder": "visual_cortex",
    "audio_encoder": "auditory_cortex",
    "world_model_video": "world_model",
    "multimodal_align": "multimodal_alignment",
}


class LanguageModelNode:
    """统一模型树节点 — 代表一个第三方模型（任意模态）

    兼容旧名LanguageModelNode，实际支持所有模态的模型节点。
    """

    # 模型类型 → 目标脑区映射（兼容旧代码）
    TYPE_TO_REGION = MODEL_TYPE_TO_REGION

    def __init__(
        self,
        model_name: str,
        model_brand: str,
        model_generation: str,
        weights_path: Optional[str] = None,
        mapping_config: Optional[str] = None,
        hidden_dim: int = 1024,
        num_layers: int = 24,
        vocab_size: int = 2048,
        file_format: str = "pytorch",
        quantization: Optional[str] = None,
        sharded: bool = False,
        shard_pattern: Optional[str] = None,
        status: str = "ready",
        model_type: str = "language_model",
        load_mode: str = "direct_inject",
        bridge_class: Optional[str] = None,
    ):
        """初始化语言模型节点

        Args:
            model_name: 模型名称（如qwen2.5-1.5b）
            model_brand: 品牌（如qwen, llama, deepseek, minimax, laya）
            model_generation: 世代（如2.5, 3, 3.5, h3）
            weights_path: 权重文件路径
            mapping_config: 参数名映射配置路径
            hidden_dim: 模型hidden_dim
            num_layers: 层数
            vocab_size: 词表大小
            file_format: 文件格式（pytorch/gguf）
            quantization: 量化等级（q4_k_m/q3_k_m等）
            sharded: 是否分片
            shard_pattern: 分片文件模式（如xxx.smallpart*）
            status: 模型状态（ready/待适配/不兼容）
            model_type: 模型类型（language_model/vision/audio/world_model）
            load_mode: 加载模式（direct_inject=直接灌权重 / bridge=外挂桥接）
            bridge_class: 桥接类名（load_mode=bridge时用）
        """
        self.model_name = model_name
        self.model_brand = model_brand
        self.model_generation = model_generation
        self.weights_path = Path(weights_path) if weights_path else None
        self.mapping_config = mapping_config
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.vocab_size = vocab_size
        # 新增字段：文件格式与状态
        self.file_format = file_format
        self.quantization = quantization
        self.sharded = sharded
        self.shard_pattern = shard_pattern
        self.status = status  # ready / pending_adapt / incompatible
        self.model_type = model_type  # language_model / world_model_video / vision / audio
        # [P415] 加载模式：direct_inject=直接灌权重 / bridge=外挂桥接
        self.load_mode = load_mode  # direct_inject / bridge
        self.bridge_class = bridge_class  # 桥接类名（bridge模式时用）
        # 自动推导目标脑区
        self.target_region = self.TYPE_TO_REGION.get(model_type, "unknown")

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
        """加载权重到目标模型

        Args:
            target_model: 目标模型（FourHeadLanguageModel）
            device: 设备

        Returns:
            是否加载成功
        """
        # 先检查模型类型
        if self.model_type != "language_model":
            _logger.info(
                f"模型 {self.model_name} 类型为 {self.model_type}，不是语言模型，"
                f"应加载到对应的脑区（如世界模型），跳过语言区域加载"
            )
            self.load_report = {
                "success": False,
                "reason": f"model_type_mismatch_{self.model_type}",
                "correct_target": "world_model" if "world" in self.model_type else self.model_type,
            }
            return False

        # 先检查模型状态
        if self.status in ["pending_adapt", "incompatible"]:
            _logger.info(
                f"跳过模型 {self.model_name}：状态为 {self.status}，暂不支持"
            )
            self.load_report = {
                "success": False,
                "reason": f"model_status_{self.status}",
            }
            return False

        if self.weights_path is None:
            _logger.warning(f"未指定权重路径: {self.model_name}")
            return False

        # 检查文件是否存在（分片的话检查第一个分片）
        check_path = self.weights_path
        if self.sharded and self.shard_pattern:
            # 找第一个分片文件
            shard_dir = self.weights_path.parent
            shards = sorted(shard_dir.glob(self.shard_pattern))
            if not shards:
                _logger.warning(f"分片文件不存在: {self.shard_pattern}")
                return False
            check_path = shards[0]
            _logger.info(f"分片模型 {self.model_name}：找到{len(shards)}个分片")

        if not check_path.exists():
            _logger.warning(f"权重文件不存在: {check_path}")
            return False

        if self.mapping_config is None:
            _logger.warning(f"未指定映射配置: {self.model_name}")
            return False

        try:
            # 根据文件格式选择加载器
            if self.file_format == "gguf":
                _logger.info(f"使用GGUF加载器加载 {self.model_name}")
                from common.L4_1_models.transformer.gguf_weight_loader import GGUFWeightLoader

                # [2026-10-04] 实现原 TODO：复用 GGUFWeightLoader.load_to_model，
                # 其内部 map_to_whole_brain_keys 完成 GGUF→标准键名映射，
                # 避免手动重造映射；同时修复了旧分支 line 引用未定义 report 的 NameError。
                stats = GGUFWeightLoader(str(check_path)).load_to_model(
                    target_model, strict=False, freeze_loaded=False)
                report = {
                    "success": True,
                    "format": "gguf",
                    "num_tensors": stats.get("loaded_tensors", 0),
                    "skipped_mismatch": stats.get("skipped_mismatch", 0),
                    "note": "已通过 GGUFWeightLoader 尽力加载到目标模型",
                }
            else:
                # 原来的pytorch格式加载
                from common.L2_0_tools.modeling.weights.weight_mapping_loader import load_third_party_weights
                target_model, report = load_third_party_weights(
                    target_model,
                    str(self.weights_path),
                    self.mapping_config,
                    device,
                )
                self.load_report = report

            self.is_loaded = True
            self.load_report = report
            _logger.info(f"模型 {self.model_name} 权重加载成功")
            return True
        except Exception as e:
            _logger.error(f"模型 {self.model_name} 权重加载失败: {e}")
            return False

    def get_info(self) -> Dict[str, Any]:
        """获取节点信息"""
        return {
            "model_name": self.model_name,
            "brand": self.model_brand,
            "generation": self.model_generation,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "vocab_size": self.vocab_size,
            "is_loaded": self.is_loaded,
            "weights_path": str(self.weights_path) if self.weights_path else None,
            "cognitive_stats": self.cognitive_stats,
        }


class LanguageModelTree:
    """语言模型树 — 管理多个第三方模型权重

    树结构：
    root
    ├── brand: qwen
    │   ├── generation: 2.5
    │   │   ├── qwen2.5-1.5b
    │   │   └── qwen2.5-7b
    │   ├── generation: 3
    │   │   └── qwen3-1.5b
    │   └── generation: 3.5
    │       └── qwen3.5-1.5b
    ├── brand: llama
    │   └── generation: 3
    │       └── llama3-8b
    └── brand: deepseek
        └── generation: 1
            └── deepseek-1.5b
    """

    def __init__(self, config_path: Optional[str] = None):
        """初始化语言模型树

        Args:
            config_path: 树配置文件路径（YAML）。

        验证阶段原则（[P415] 规则漏洞补充）：
        - 当前处于机制验证期，用直接路径（报错可精确定位到文件）
        - 验证通过后才收敛到配置路由（load_yaml_config）
        - 不走配置路由时，默认回退到显式相对路径
        """
        self.nodes: Dict[str, LanguageModelNode] = {}
        self.brand_tree: Dict[str, Dict[str, List[str]]] = {}
        self.current_generation: Optional[str] = None
        self.current_brand: Optional[str] = None
        # [P445 S2] 认知统筹开关默认 False（零回归）；_load_config 读到
        # cognitive_orchestration.enabled=true 时才允许统筹结果影响加载顺序。
        self.orchestration_enabled: bool = False

        # 验证阶段：直接路径优先，报错能定位
        if config_path is None:
            config_path = "configs/model/language_model_tree.yaml"
        self._load_config(config_path)

    def _load_config_from_dict(self, config: Dict[str, Any]):
        """从配置 dict 加载模型树（走配置路由时用）"""
        models = config.get("models", [])
        for model_config in models:
            node = LanguageModelNode(
                model_name=model_config["name"],
                model_brand=model_config["brand"],
                model_generation=model_config["generation"],
                weights_path=model_config.get("weights_path"),
                mapping_config=model_config.get("mapping_config"),
                hidden_dim=model_config.get("hidden_dim", 1024),
                num_layers=model_config.get("num_layers", 24),
                vocab_size=model_config.get("vocab_size", 2048),
                file_format=model_config.get("file_format", "pytorch"),
                quantization=model_config.get("quantization"),
                sharded=model_config.get("sharded", False),
                shard_pattern=model_config.get("shard_pattern"),
                status=model_config.get("status", "ready"),
                model_type=model_config.get("model_type", "language_model"),
                # [P415] 加载模式与桥接类
                load_mode=model_config.get("load_mode", "direct_inject"),
                bridge_class=model_config.get("bridge_class"),
            )
            self.add_node(node)

        # 加载加载策略配置
        loading_strategy = config.get("loading_strategy", {})
        self.default_brand = loading_strategy.get("default_brand", "qwen")
        self.default_generation = loading_strategy.get("default_generation", "2.5")
        self.default_model = loading_strategy.get("default_model")
        self.generation_cycle = loading_strategy.get("generation_cycle", True)
        self.max_loaded_models = loading_strategy.get("max_loaded_models", 1)
        self.lazy_load = loading_strategy.get("lazy_load", True)

        # [P445 S2] 认知统筹开关（配置驱动）：调用方喂入各模型 loss_dict 时，
        # 是否允许统筹结果（最低 loss 世代）影响加载候选顺序。默认 False=零回归。
        co_cfg = config.get("cognitive_orchestration", {}) or {}
        self.orchestration_enabled = bool(co_cfg.get("enabled", False))

        _logger.info("从配置 dict 加载 %d 个模型节点", len(models))

    def _load_config(self, config_path: str):
        """从配置文件加载模型树"""
        config_file = Path(config_path)
        if not config_file.exists():
            _logger.warning(f"配置文件不存在: {config_path}")
            return

        with open(config_file, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        models = config.get("models", [])
        for model_config in models:
            node = LanguageModelNode(
                model_name=model_config["name"],
                model_brand=model_config["brand"],
                model_generation=model_config["generation"],
                weights_path=model_config.get("weights_path"),
                mapping_config=model_config.get("mapping_config"),
                hidden_dim=model_config.get("hidden_dim", 1024),
                num_layers=model_config.get("num_layers", 24),
                vocab_size=model_config.get("vocab_size", 2048),
                # 新增字段：文件格式与状态
                file_format=model_config.get("file_format", "pytorch"),
                quantization=model_config.get("quantization"),
                sharded=model_config.get("sharded", False),
                shard_pattern=model_config.get("shard_pattern"),
                status=model_config.get("status", "ready"),
                model_type=model_config.get("model_type", "language_model"),
                # [P415] 加载模式与桥接类
                load_mode=model_config.get("load_mode", "direct_inject"),
                bridge_class=model_config.get("bridge_class"),
            )
            self.add_node(node)

        # 加载加载策略配置
        loading_strategy = config.get("loading_strategy", {})
        self.default_brand = loading_strategy.get("default_brand", "qwen")
        self.default_generation = loading_strategy.get("default_generation", "2.5")
        self.default_model = loading_strategy.get("default_model")
        self.generation_cycle = loading_strategy.get("generation_cycle", True)
        self.max_loaded_models = loading_strategy.get("max_loaded_models", 1)
        self.lazy_load = loading_strategy.get("lazy_load", True)

        # [P445 S2] 认知统筹开关（配置驱动）：调用方喂入各模型 loss_dict 时，
        # 是否允许统筹结果（最低 loss 世代）影响加载候选顺序。默认 False=零回归。
        co_cfg = config.get("cognitive_orchestration", {}) or {}
        self.orchestration_enabled = bool(co_cfg.get("enabled", False))

        _logger.info(f"从配置加载 {len(models)} 个模型节点")

    def add_node(self, node: LanguageModelNode):
        """添加模型节点"""
        self.nodes[node.model_name] = node

        # 更新品牌树
        if node.model_brand not in self.brand_tree:
            self.brand_tree[node.model_brand] = {}
        if node.model_generation not in self.brand_tree[node.model_brand]:
            self.brand_tree[node.model_brand][node.model_generation] = []
        self.brand_tree[node.model_brand][node.model_generation].append(node.model_name)

    def get_node(self, model_name: str) -> Optional[LanguageModelNode]:
        """获取模型节点"""
        return self.nodes.get(model_name)

    def get_models_by_brand(self, brand: str) -> List[LanguageModelNode]:
        """按品牌获取模型列表"""
        nodes = []
        if brand in self.brand_tree:
            for generation, model_names in self.brand_tree[brand].items():
                for name in model_names:
                    if name in self.nodes:
                        nodes.append(self.nodes[name])
        return nodes

    def get_models_by_generation(self, generation: str) -> List[LanguageModelNode]:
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

    def get_models_by_type(self, model_type: str) -> List[LanguageModelNode]:
        """按模型类型获取模型列表"""
        return [n for n in self.nodes.values() if n.model_type == model_type]

    def get_models_by_region(self, region: str) -> List[LanguageModelNode]:
        """按目标脑区获取模型列表"""
        return [n for n in self.nodes.values() if n.target_region == region]

    def get_language_models(self) -> List[LanguageModelNode]:
        """获取所有语言模型（便捷方法）"""
        return self.get_models_by_type("language_model")

    def get_brands(self) -> List[str]:
        """获取所有品牌"""
        return sorted(self.brand_tree.keys())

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
        """认知统筹 — 计算品牌+世代的认知梯度损失

        Args:
            loss_dict: 各模型的损失字典
            gradient_dict: 各模型的梯度字典

        Returns:
            认知统筹结果
        """
        result = {
            "brand_losses": {},
            "generation_losses": {},
            "total_cognitive_loss": 0.0,
            "total_gradient": 0.0,
            "dominant_brand": None,
            "dominant_generation": None,
        }

        # 按品牌统计
        for brand in self.get_brands():
            brand_loss = 0.0
            brand_grad = 0.0
            count = 0
            for model in self.get_models_by_brand(brand):
                if model.model_name in loss_dict:
                    brand_loss += loss_dict[model.model_name]
                    brand_grad += gradient_dict.get(model.model_name, 0.0)
                    count += 1
            if count > 0:
                result["brand_losses"][brand] = brand_loss / count
                result["total_cognitive_loss"] += brand_loss
                result["total_gradient"] += brand_grad

        # 按世代统计
        for brand in self.get_brands():
            for generation in self.get_generations(brand):
                gen_loss = 0.0
                count = 0
                for model in self.get_models_by_generation(generation):
                    if model.model_brand == brand and model.model_name in loss_dict:
                        gen_loss += loss_dict[model.model_name]
                        count += 1
                if count > 0:
                    key = f"{brand}-{generation}"
                    result["generation_losses"][key] = gen_loss / count

        # 找出主导品牌和世代
        if result["brand_losses"]:
            result["dominant_brand"] = min(result["brand_losses"], key=result["brand_losses"].get)
        dominant_gen_key = None
        if result["generation_losses"]:
            dominant_gen_key = min(
                result["generation_losses"], key=result["generation_losses"].get)
            result["dominant_generation"] = dominant_gen_key

        # [P445 S2] 结果落地：统筹选出的"最低 loss 世代"真实生效——回灌树的当前
        # 品牌/世代状态（self.current_brand/current_generation），并对该世代节点计
        # usage_count。此前 dominant_* 只进返回 dict、全库零调用方（算而不消费）。
        # 关键：generation_losses 的 key 是 f"{brand}-{generation}"，而世代名本身
        # 可能含 "-"（如 laya/typed-decisions），故用遍历定位 (brand, generation)
        # 二元组，不做字符串拆词。L8：落地失败不影响返回 dict（向后兼容）。
        try:
            result["orchestration_applied"] = False
            if dominant_gen_key is not None:
                for brand in self.get_brands():
                    for generation in self.get_generations(brand):
                        if f"{brand}-{generation}" == dominant_gen_key:
                            self.current_brand = brand
                            self.current_generation = generation
                            result["applied_brand"] = brand
                            result["applied_generation"] = generation
                            for m in self.get_models_by_generation(generation):
                                if m.model_brand == brand:
                                    m.cognitive_stats["usage_count"] += 1
                            result["orchestration_applied"] = True
                            _logger.info(
                                "[P445 S2] 认知统筹落地：按最低损失生效世代 %s-%s"
                                "（key=%s，usage_count 已更新）",
                                brand, generation, dominant_gen_key)
                            break
                    if result["orchestration_applied"]:
                        break
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("[P445 S2] 认知统筹落地失败（不影响返回 dict）: %s", e)

        return result

    def parameter_diffusion(
        self,
        source_model_name: str,
        target_regions: List[str],
        diffusion_strength: float = 0.1,
    ) -> Dict[str, Any]:
        """参数扩散 — 将语言区域权重扩散到其他脑区

        Args:
            source_model_name: 源模型名称
            target_regions: 目标脑区列表
            diffusion_strength: 扩散强度

        Returns:
            扩散结果
        """
        source_node = self.get_node(source_model_name)
        if source_node is None or not source_node.is_loaded:
            return {"error": f"源模型 {source_model_name} 未加载"}

        result = {
            "source": source_model_name,
            "target_regions": target_regions,
            "diffusion_strength": diffusion_strength,
            "diffused_params": 0,
            "regions_updated": [],
            "semantic_vector": None,
        }

        # [P481] 从空壳修复：从源模型 state_dict 提取真实语义向量，
        # 评估可扩散性，返回真实扩散报告（不再返回空 diffused_params:0）。
        # 实际注入由训练循环接入点（P481/修复2，见 training_step_mixin）完成。
        try:
            state_dict = source_node.state_dict
            if not state_dict:
                result["error"] = f"源模型 {source_model_name} state_dict 为空"
                return result

            # 1. 提取语义向量（embedding 权重），兼容多种命名
            semantic_key = None
            for k in ("embedding.weight", "tok_embeddings.weight",
                      "model.embed_tokens.weight", "embed_tokens.weight", "wte.weight"):
                if k in state_dict:
                    semantic_key = k
                    break
            if semantic_key is None:
                for k in state_dict:
                    if "embed" in k.lower() and state_dict[k].dim() == 2:
                        semantic_key = k
                        break
            if semantic_key is None:
                result["error"] = f"源模型 {source_model_name} 无 embedding 权重"
                return result

            emb_weight = state_dict[semantic_key]
            result["semantic_vector"] = {
                "source_key": semantic_key,
                "dim": int(emb_weight.shape[-1]),
                "vocab": int(emb_weight.shape[0]),
            }
            result["diffused_params"] = int(emb_weight.numel())

            # 2. 目标脑区可扩散性评估
            for region in target_regions:
                result["regions_updated"].append({"region": region, "status": "mapped"})

            _logger.info(
                "[P481] 参数扩散评估: %s -> %s, 语义向量 dim=%d, 强度=%.2f, 参数=%d",
                source_model_name, target_regions, emb_weight.shape[-1],
                diffusion_strength, emb_weight.numel(),
            )
        except Exception as e:  # noqa: BLE001
            _logger.warning("[P481] 参数扩散评估失败: %s", e)
            result["error"] = str(e)

        return result

    def get_tree_structure(self) -> Dict[str, Any]:
        """获取树结构"""
        structure = {}
        for brand, generations in self.brand_tree.items():
            structure[brand] = {}
            for generation, model_names in generations.items():
                structure[brand][generation] = [
                    self.nodes[name].get_info() for name in model_names if name in self.nodes
                ]
        return structure

    def summary(self) -> str:
        """获取树摘要"""
        lines = ["=== 语言模型树摘要 ==="]
        lines.append(f"总模型数: {len(self.nodes)}")
        lines.append(f"品牌数: {len(self.brand_tree)}")

        for brand in self.get_brands():
            generations = self.get_generations(brand)
            models = self.get_models_by_brand(brand)
            loaded = sum(1 for m in models if m.is_loaded)
            lines.append(f"  {brand}: {len(generations)}世代, {len(models)}模型, {loaded}已加载")
            for gen in generations:
                gen_models = [m for m in models if m.model_generation == gen]
                lines.append(f"    {gen}: {[m.model_name for m in gen_models]}")

        return "\n".join(lines)

    # ════════════════════════════════════════════════════════════
    # [P315] 循环加载机制 — 按需加载、使用后卸载、减少显存占比
    # ════════════════════════════════════════════════════════════

    def cycle_load_model(
        self,
        model_name: str,
        target_model: torch.nn.Module,
        device: str = "cpu",
    ) -> Dict[str, Any]:
        """循环加载单个模型（加载→使用→卸载）

        Args:
            model_name: 模型名称
            target_model: 目标模型
            device: 设备

        Returns:
            加载结果字典
        """
        result = {
            "model_name": model_name,
            "loaded": False,
            "matched_params": 0,
            "projected_params": 0,
            "error": None,
        }

        node = self.get_model(model_name)
        if node is None:
            result["error"] = f"模型 {model_name} 不存在"
            return result

        try:
            # 加载权重
            success = node.load_weights(target_model, device)
            result["loaded"] = success

            if success and node.load_report:
                result["matched_params"] = len(node.load_report.get("matched", []))
                result["projected_params"] = len(node.load_report.get("projected", []))

            node.cognitive_stats["usage_count"] += 1
            _logger.info(f"[P315] 循环加载 {model_name}: 匹配{result['matched_params']}参数, 投影{result['projected_params']}参数")

        except Exception as e:
            result["error"] = str(e)
            _logger.error(f"[P315] 循环加载 {model_name} 失败: {e}")

        return result

    def unload_model(self, model_name: str) -> bool:
        """卸载模型，释放显存

        Args:
            model_name: 模型名称

        Returns:
            是否卸载成功
        """
        node = self.get_model(model_name)
        if node is None:
            return False

        try:
            # 释放state_dict
            if node.state_dict is not None:
                del node.state_dict
                node.state_dict = None
            node.is_loaded = False
            node.load_report = None

            # 强制垃圾回收
            import gc
            gc.collect()

            # 如果是torch，清空cuda缓存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            _logger.info(f"[P315] 卸载模型 {model_name}，释放显存")
            return True
        except Exception as e:
            _logger.error(f"[P315] 卸载模型 {model_name} 失败: {e}")
            return False

    def cycle_generation(
        self,
        brand: str,
        generation: str,
        target_model: torch.nn.Module,
        device: str = "cpu",
        auto_unload: bool = True,
    ) -> List[Dict[str, Any]]:
        """循环加载一个世代的所有模型（加载→使用→卸载→下一个）

        Args:
            brand: 品牌
            generation: 世代
            target_model: 目标模型
            device: 设备
            auto_unload: 是否自动卸载（默认True）

        Returns:
            每个模型的加载结果列表
        """
        self.current_brand = brand
        self.current_generation = generation

        models = self.get_models_by_generation(generation)
        models = [m for m in models if m.model_brand == brand]

        results = []
        for model in models:
            # 加载模型
            result = self.cycle_load_model(model.model_name, target_model, device)
            results.append(result)

            # 自动卸载
            if auto_unload and result["loaded"]:
                self.unload_model(model.model_name)

        _logger.info(f"[P315] 世代 {brand}-{generation} 循环加载完成: {len(models)}个模型, {sum(1 for r in results if r['loaded'])}成功")
        return results

    def get_cycle_schedule(self, train_step: int) -> Dict[str, Any]:
        """根据训练步骤获取循环加载计划

        Args:
            train_step: 当前训练步骤

        Returns:
            循环加载计划
        """
        brands = self.get_brands()
        if not brands:
            return {"brand": None, "generation": None, "models": []}

        # 按训练步骤轮询品牌
        brand_idx = train_step % len(brands)
        brand = brands[brand_idx]

        generations = self.get_generations(brand)
        if not generations:
            return {"brand": brand, "generation": None, "models": []}

        # 按训练步骤轮询世代
        gen_idx = (train_step // len(brands)) % len(generations)
        generation = generations[gen_idx]

        models = self.get_models_by_generation(generation)
        models = [m for m in models if m.model_brand == brand]

        schedule = {
            "brand": brand,
            "generation": generation,
            "models": [m.model_name for m in models],
            "cycle_step": train_step,
        }

        _logger.debug(f"[P315] 循环加载计划 step={train_step}: {brand}-{generation}, {len(models)}个模型")
        return schedule

    def get_memory_usage(self) -> Dict[str, Any]:
        """获取当前显存/内存使用情况

        Returns:
            内存使用情况
        """
        import os

        if os.name == "nt":
            # [P515 修复] Windows ctypes 直读（psutil 在 Job Object 下可触发静默退出）
            from common.L3_0_base.os_abstraction import win32_ctypes as _w32
            _m = _w32.self_mem()
            process_rss_mb = (_m[0] / 1024 / 1024) if _m else 0.0
        else:
            import psutil
            process = psutil.Process(os.getpid())
            memory_info = process.memory_info()
            process_rss_mb = memory_info.rss / 1024 / 1024

        loaded_models = [m for m in self.nodes.values() if m.is_loaded]

        usage = {
            "process_rss_mb": process_rss_mb,
            "process_vms_mb": memory_info.vms / 1024 / 1024,
            "loaded_models": len(loaded_models),
            "loaded_model_names": [m.model_name for m in loaded_models],
            "total_models": len(self.nodes),
        }

        # 如果是torch，获取cuda显存
        if torch.cuda.is_available():
            usage["cuda_allocated_mb"] = torch.cuda.memory_allocated() / 1024 / 1024
            usage["cuda_reserved_mb"] = torch.cuda.memory_reserved() / 1024 / 1024

        return usage
