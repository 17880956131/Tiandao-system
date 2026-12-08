# -*- coding: utf-8 -*-
"""架构树配置加载器

从 configs/model/arch_tree/ 加载所有架构配置，
提供统一的查询 API。

[P393] 配置驱动的架构识别和权重映射
"""
from __future__ import annotations

import os
import logging
from typing import Any, Dict, List, Optional

import yaml

_logger = logging.getLogger("ArchTreeConfig")

# 架构树根目录
_ARCH_TREE_ROOT = os.path.join("configs", "model", "arch_tree")


class ArchTreeConfig:
    """架构树配置加载器（单例）"""

    _instance = None
    _architectures: Dict[str, Dict[str, Any]] = {}
    _loaded = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def load(cls, arch_tree_root: Optional[str] = None) -> None:
        """加载所有架构配置

        Args:
            arch_tree_root: 架构树根目录（默认用项目里的）
        """
        root = arch_tree_root or _ARCH_TREE_ROOT
        if not os.path.exists(root):
            _logger.warning("架构树目录不存在: %s", root)
            return

        cls._architectures = {}

        # 遍历所有子目录（递归加载，包括 auto_discovered/）
        for family_dir in os.listdir(root):
            family_path = os.path.join(root, family_dir)
            if not os.path.isdir(family_path):
                continue

            # 递归遍历该族下的所有 yaml 文件（包括子目录）
            for dirpath, dirnames, filenames in os.walk(family_path):
                for filename in filenames:
                    if not filename.endswith(".yaml") or filename.startswith("_"):
                        continue

                    filepath = os.path.join(dirpath, filename)
                    try:
                        with open(filepath, "r", encoding="utf-8") as f:
                            config = yaml.safe_load(f)

                        arch_name = filename.replace(".yaml", "")
                        cls._architectures[arch_name] = config
                        cls._architectures[arch_name]["_path"] = filepath

                        # 标记是否是自动发现的
                        rel_path = os.path.relpath(filepath, root)
                        cls._architectures[arch_name]["_is_auto_discovered"] = (
                            "auto_discovered" in rel_path
                        )

                    except Exception as e:
                        _logger.warning("加载架构配置失败 %s: %s", filepath, str(e)[:100])

        cls._loaded = True
        _logger.info("[P393] 架构树配置加载完成: %d 个架构", len(cls._architectures))

    @classmethod
    def get_all_architectures(cls) -> Dict[str, Dict[str, Any]]:
        """获取所有已加载的架构配置"""
        if not cls._loaded:
            cls.load()
        return cls._architectures

    @classmethod
    def get_arch_config(cls, arch_name: str) -> Optional[Dict[str, Any]]:
        """获取指定架构的配置"""
        if not cls._loaded:
            cls.load()
        return cls._architectures.get(arch_name)

    @classmethod
    def match_architecture(
        cls,
        gguf_arch: Optional[str] = None,
        weight_names: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """根据 GGUF architecture 和权重名，匹配最相似的架构族

        Args:
            gguf_arch: GGUF metadata 里的 general.architecture 字符串
            weight_names: 所有权重名列表

        Returns:
            匹配到的架构配置，没匹配上返回 None
        """
        if not cls._loaded:
            cls.load()

        best_match = None
        best_score = 0.0

        for arch_name, arch_config in cls._architectures.items():
            fingerprint = arch_config.get("fingerprint", {})
            score = 0.0

            # 第一优先级：GGUF architecture 前缀匹配
            if gguf_arch:
                gguf_arch_lower = str(gguf_arch).lower()
                for prefix in fingerprint.get("gguf_arch_prefix", []):
                    if gguf_arch_lower.startswith(prefix):
                        score += 0.7  # GGUF 前缀匹配权重 0.7
                        break

            # 第二优先级：权重名关键词匹配
            if weight_names and len(weight_names) > 0:
                name_set = set(weight_names)
                keywords = fingerprint.get("weight_name_keywords", [])
                matched = sum(1 for kw in keywords if any(kw in n for n in name_set))
                if len(keywords) > 0:
                    score += 0.3 * (matched / len(keywords))

            # 更新最佳匹配
            confidence = fingerprint.get("confidence", 0.8)
            score *= confidence  # 乘以该架构的识别置信度

            if score > best_score:
                best_score = score
                best_match = arch_config
                best_match["_matched_name"] = arch_name
                best_match["_match_score"] = score

        if best_match and best_score > 0.5:
            return best_match
        return None

    @classmethod
    def list_architectures(cls) -> List[str]:
        """列出所有已加载的架构名"""
        if not cls._loaded:
            cls.load()
        return list(cls._architectures.keys())

    # ========================================================================
    # [P393.1] 自动学习机制
    # ========================================================================
    @classmethod
    def auto_analyze_new_architecture(
        cls,
        gguf_arch: Optional[str] = None,
        weight_names: Optional[List[str]] = None,
        config_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """自动分析新模型，生成架构配置草稿

        Args:
            gguf_arch: GGUF metadata 里的 general.architecture 字符串
            weight_names: 所有权重名列表
            config_metadata: GGUF config metadata（结构参数）

        Returns:
            新架构配置草稿（待验证）
        """
        weight_names = weight_names or []
        config_metadata = config_metadata or {}

        # 第一步：提取权重名模式
        patterns = cls._extract_weight_patterns(weight_names)

        # 第二步：识别结构参数
        structure = cls._extract_structure_params(config_metadata)

        # 第三步：识别特殊特征
        features = cls._detect_special_features(weight_names, config_metadata)

        # 第四步：判断架构类型（dense / moe / multimodal）
        arch_type = cls._classify_arch_type(features)

        # 第五步：生成新架构名
        arch_name = cls._generate_arch_name(gguf_arch, features, arch_type)

        # 第六步：生成权重映射规则草稿
        mapping_rules = cls._generate_mapping_rules(weight_names, patterns)

        # 组装配置
        new_config = {
            "meta": {
                "family": arch_name,
                "version": "1.0-auto",
                "confidence": 0.70,
                "created": "auto_discovered",
                "auto_discovered": True,
                "needs_verification": True,
                "description": f"自动发现的新架构: {gguf_arch or 'unknown'}",
            },
            "fingerprint": {
                "gguf_arch_prefix": [gguf_arch] if gguf_arch else [],
                "weight_name_keywords": list(patterns.get("keywords", [])),
                "special_features": features,
            },
            "default_config": structure,
            "weight_mapping": mapping_rules,
            "layer_cropping": {
                "enabled": True,
                "max_layers": 6,
                "strategy": "first_n",
            },
        }

        _logger.info(
            "[P393.1] 自动发现新架构: %s (类型=%s, 特征=%s)",
            arch_name, arch_type, features,
        )

        return new_config

    @classmethod
    def _extract_weight_patterns(cls, weight_names: List[str]) -> Dict[str, Any]:
        """从权重名列表提取模式"""
        patterns = {
            "keywords": set(),
            "has_model_layers": False,
            "has_blk": False,
            "has_moe": False,
            "has_attention": False,
            "has_mlp": False,
        }

        for name in weight_names[:100]:  # 只看前100个
            if "model.layers" in name:
                patterns["has_model_layers"] = True
            if name.startswith("blk."):
                patterns["has_blk"] = True
            if "block_sparse_moe" in name or "expert_" in name:
                patterns["has_moe"] = True
            if "attn" in name or "self_attn" in name:
                patterns["has_attention"] = True
            if "mlp" in name or "ffn" in name:
                patterns["has_mlp"] = True

            # 提取关键词
            parts = name.split(".")
            for part in parts:
                if len(part) > 3 and not part.isdigit():
                    patterns["keywords"].add(part)

        patterns["keywords"] = list(patterns["keywords"])[:20]  # 只保留前20个

        return patterns

    @classmethod
    def _extract_structure_params(cls, config: Dict[str, Any]) -> Dict[str, Any]:
        """从 GGUF metadata 提取结构参数"""
        structure = {
            "hidden_dim": 1024,
            "num_layers": 6,
            "num_heads": 16,
            "num_kv_heads": 4,
            "vocab_size": 32000,
            "context_length": 4096,
        }

        # 尝试从常见字段名提取
        for key, value in config.items():
            key_lower = key.lower()
            try:
                if "block_count" in key_lower or "num_hidden_layers" in key_lower:
                    structure["num_layers"] = min(int(value), 32)
                elif "embedding_length" in key_lower or "hidden_size" in key_lower:
                    structure["hidden_dim"] = int(value)
                elif "head_count" in key_lower and "kv" not in key_lower:
                    structure["num_heads"] = int(value)
                elif "head_count_kv" in key_lower or "num_key_value_heads" in key_lower:
                    structure["num_kv_heads"] = int(value)
                elif "vocab_size" in key_lower:
                    structure["vocab_size"] = int(value)
                elif "context_length" in key_lower or "max_position_embeddings" in key_lower:
                    structure["context_length"] = int(value)
            except (ValueError, TypeError):
                continue

        return structure

    @classmethod
    def _detect_special_features(
        cls,
        weight_names: List[str],
        config: Dict[str, Any],
    ) -> List[str]:
        """自动检测特殊特征"""
        features = []

        # 检查 sliding_window
        sw = 0
        for key, value in config.items():
            if "sliding_window" in key.lower():
                try:
                    sw = int(value)
                    break
                except (ValueError, TypeError):
                    continue
        if sw > 0:
            features.append("sliding_window")

        # 检查 MoE
        has_moe = any("block_sparse_moe" in n or "experts" in n for n in weight_names)
        if has_moe:
            features.append("moe")

        # 检查 GQA
        # （需要知道 num_heads 和 num_kv_heads，这里先跳过）

        # 检查 ROPE
        has_rope = any("rope" in n.lower() for n in weight_names)
        if has_rope:
            features.append("rope")

        return features

    @classmethod
    def _classify_arch_type(cls, features: List[str]) -> str:
        """根据特征判断架构类型"""
        if "moe" in features:
            return "moe_transformer"
        return "dense_transformer"

    @classmethod
    def _generate_arch_name(
        cls,
        gguf_arch: Optional[str],
        features: List[str],
        arch_type: str,
    ) -> str:
        """自动生成架构名"""
        base = gguf_arch or "auto"
        base = base.lower().replace("-", "_").replace(".", "_")

        if "moe" in features:
            return f"{base}_moe"
        return base

    @classmethod
    def _generate_mapping_rules(
        cls,
        weight_names: List[str],
        patterns: Dict[str, Any],
    ) -> List[Dict[str, str]]:
        """自动生成权重映射规则草稿"""
        rules = []

        # TODO: 自动生成映射规则
        # 现在先生成空的，后面再完善
        _logger.info("[P393.1] 自动生成映射规则草稿（待完善）")

        return rules

    @classmethod
    def save_auto_discovered_architecture(
        cls,
        arch_name: str,
        config: Dict[str, Any],
    ) -> str:
        """保存自动发现的新架构配置到配置库

        Args:
            arch_name: 架构名
            config: 架构配置

        Returns:
            保存的文件路径
        """
        # 确定保存目录
        arch_type = "moe" if "moe" in config.get("fingerprint", {}).get("special_features", []) else "dense"
        save_dir = os.path.join(_ARCH_TREE_ROOT, arch_type, "auto_discovered")
        os.makedirs(save_dir, exist_ok=True)

        filepath = os.path.join(save_dir, f"{arch_name}.yaml")

        try:
            with open(filepath, "w", encoding="utf-8") as f:
                yaml.dump(config, f, allow_unicode=True, default_flow_style=False, sort_keys=False)

            _logger.info("[P393.1] 自动发现的架构已保存: %s", filepath)

            # 重新加载配置
            cls.load()

            return filepath
        except Exception as e:
            _logger.error("[P393.1] 保存自动发现的架构失败: %s", str(e)[:100])
            return ""


# 便捷函数
def get_arch_config(arch_name: str) -> Optional[Dict[str, Any]]:
    """获取指定架构的配置"""
    return ArchTreeConfig.get_arch_config(arch_name)


def match_architecture(
    gguf_arch: Optional[str] = None,
    weight_names: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """匹配架构族"""
    return ArchTreeConfig.match_architecture(gguf_arch, weight_names)


def list_architectures() -> List[str]:
    """列出所有架构"""
    return ArchTreeConfig.list_architectures()
