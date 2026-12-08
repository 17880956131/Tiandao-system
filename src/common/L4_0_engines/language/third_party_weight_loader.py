# -*- coding: utf-8 -*-
"""
第三方权重加载器 — 完整的第三方模型权重加载流程

功能：
    1. 自动检测模型架构（Qwen2/Qwen3/Llama/DeepSeek）
    2. 参数名映射对齐
    3. 维度不匹配时自动投影对齐
    4. 支持多种格式：pytorch_bin / safetensors / gguf

创建时间：2026-09-16
关联事故：P310 第三方权重对齐与语言模型树缺失事故
"""
from __future__ import annotations

import os
import json
import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional, Dict, Any, List

from common.L3_0_base.config.config_router import load_yaml_config
from common.L4_0_engines.language.cross_architecture_projection import (
    WeightMigrationProjector,
)
import logging
_logger = logging.getLogger(__name__)


class ThirdPartyWeightLoader:
    """
    第三方权重加载器

    用法：
        loader = ThirdPartyWeightLoader(target_model=our_standard_layer)
        state_dict = loader.load_from_file("qwen2-7b.safetensors")
        our_standard_layer.load_state_dict(state_dict, strict=False)
    """

    def __init__(
        self,
        target_model: nn.Module,
        config_name: str = "standard_model_mapping",
        device: Optional[torch.device] = None,
    ):
        self.target_model = target_model
        self.device = device or torch.device("cpu")

        # 加载映射配置
        self.mapping_config = load_yaml_config(config_name)

        # 检测到的架构（自动识别）
        self.detected_architecture: Optional[str] = None

        # 投影器（初始化后创建）
        self.projector: Optional[WeightMigrationProjector] = None

    def _detect_architecture(self, state_dict: dict, model_path: str) -> str:
        """
        自动检测模型架构

        检测方法：
            1. 从文件名猜
            2. 从参数名特征判断
            3. 从config.json读
        """
        filename = os.path.basename(model_path).lower()

        # 1. 从文件名猜
        if "qwen3" in filename:
            return "qwen3"
        elif "qwen2" in filename or "qwen" in filename:
            return "qwen2"
        elif "llama" in filename:
            return "llama"
        elif "deepseek" in filename:
            return "deepseek"

        # 2. 从参数名特征判断
        param_names = list(state_dict.keys())

        # QK-Norm是Qwen3特有的
        has_q_norm = any("q_norm" in name for name in param_names)
        has_k_norm = any("k_norm" in name for name in param_names)
        if has_q_norm and has_k_norm:
            return "qwen3"

        # Qwen/Llama都有的特征：model.layers.x.self_attn.xxx
        has_self_attn = any("self_attn" in name for name in param_names)
        if has_self_attn:
            return "qwen2"  # 默认当Qwen2处理

        # 3. 都没识别到，用默认
        return self.mapping_config["general"].get("default_architecture", "qwen2")

    def _load_from_safetensors(self, path: str) -> dict:
        """从safetensors格式加载"""
        try:
            from safetensors.torch import load_file
            return load_file(path)
        except ImportError as e:
            _logger.debug("_load_from_safetensors 执行失败: %s", e)
            raise ImportError("需要安装safetensors库：pip install safetensors")

    def _load_from_pytorch(self, path: str) -> dict:
        """从pytorch .bin格式加载（P494 四十九轮：走配置化装载池统一吞吐）"""
        from common.L5_0_core.loading_pool import load_via_pool
        return load_via_pool(
            path,
            lambda _p: torch.load(_p, map_location="cpu", weights_only=True),
            pool_key="third_party_weights",
        )

    def _load_from_gguf(self, path: str) -> dict:
        """从GGUF格式加载（需要gguf库）"""
        try:
            import gguf
            reader = gguf.GGUFReader(path)

            state_dict = {}
            for tensor in reader.tensors:
                # [2026-10-04] 实现原 TODO：GGUF tensor 名 → PyTorch state_dict 名
                # 转换（如 "blk.0.attn_q.weight" → "model.layers.0.self_attn.q_proj.weight"），
                # 使后续 WeightMigrationProjector 的 mapping_config 能正确匹配。
                name = self._gguf_name_to_pytorch(tensor.name)
                state_dict[name] = torch.tensor(tensor.data)

            return state_dict
        except ImportError as e:
            _logger.debug("_load_from_gguf 执行失败: %s", e)
            raise ImportError("需要安装gguf库：pip install gguf")

    @staticmethod
    def _gguf_name_to_pytorch(name: str) -> str:
        """GGUF tensor 名 → PyTorch state_dict 名（Qwen/Llama 风格）

        覆盖标准 GGUF 命名字段：token_embd / output / blk.{i}.attn_* / ffn_* / norm。
        层内子模块先替换（避免 `attn_output.weight` 被顶层 `output.weight` 误命中），
        顶层字段用精确匹配。
        """
        n = name
        # 层内子模块（先替换，避免子串误命中）
        n = n.replace("attn_q.weight", "self_attn.q_proj.weight")
        n = n.replace("attn_q.bias", "self_attn.q_proj.bias")
        n = n.replace("attn_k.weight", "self_attn.k_proj.weight")
        n = n.replace("attn_k.bias", "self_attn.k_proj.bias")
        n = n.replace("attn_v.weight", "self_attn.v_proj.weight")
        n = n.replace("attn_v.bias", "self_attn.v_proj.bias")
        n = n.replace("attn_output.weight", "self_attn.o_proj.weight")
        n = n.replace("attn_output.bias", "self_attn.o_proj.bias")
        n = n.replace("ffn_up.weight", "mlp.up_proj.weight")
        n = n.replace("ffn_down.weight", "mlp.down_proj.weight")
        n = n.replace("ffn_gate.weight", "mlp.gate_proj.weight")
        n = n.replace("attn_norm.weight", "input_layernorm.weight")
        n = n.replace("attn_norm.bias", "input_layernorm.bias")
        n = n.replace("ffn_norm.weight", "post_attention_layernorm.weight")
        n = n.replace("ffn_norm.bias", "post_attention_layernorm.bias")
        # 层前缀：blk.{i}.xxx → model.layers.{i}.xxx
        n = n.replace("blk.", "model.layers.")
        # 顶层 final norm / 顶层字段（精确匹配整个名字）
        n = n.replace("output_norm.weight", "model.norm.weight")
        if n == "output.weight":
            n = "lm_head.weight"
        elif n == "token_embd.weight":
            n = "model.embed_tokens.weight"
        return n

    def _load_state_dict(self, model_path: str) -> dict:
        """根据文件后缀自动选择加载方式"""
        ext = os.path.splitext(model_path)[1].lower()

        if ext == ".safetensors":
            return self._load_from_safetensors(model_path)
        elif ext == ".bin":
            return self._load_from_pytorch(model_path)
        elif ext == ".gguf":
            return self._load_from_gguf(model_path)
        elif ext == ".pt" or ext == ".pth":
            return self._load_from_pytorch(model_path)
        else:
            # 尝试所有方式
            for loader in [self._load_from_safetensors, self._load_from_pytorch]:
                try:
                    return loader(model_path)
                except Exception as e:
                    _logger.error("_load_state_dict 执行失败: %s", e)
                    continue
            raise ValueError(f"无法识别的模型文件格式：{model_path}")

    def load_from_file(self, model_path: str) -> dict:
        """
        完整的第三方权重加载流程：
            1. 加载原始state_dict
            2. 自动检测架构
            3. 参数名映射
            4. 维度投影对齐
            5. 返回可以直接加载到目标模型的state_dict
        """
        print(f"开始加载第三方权重：{model_path}")

        # 第一步：加载原始state_dict
        print("  [1/4] 加载原始模型文件...")
        state_dict = self._load_state_dict(model_path)
        print(f"       加载了 {len(state_dict)} 个参数")

        # 第二步：自动检测架构
        print("  [2/4] 自动检测模型架构...")
        self.detected_architecture = self._detect_architecture(state_dict, model_path)
        arch_config = self.mapping_config[self.detected_architecture]
        print(f"       检测到架构：{self.detected_architecture} ({arch_config['model_name']})")

        # 第三步：创建投影器，做参数映射+维度对齐
        print("  [3/4] 参数名映射与维度对齐...")
        self.projector = WeightMigrationProjector(
            source_state_dict=state_dict,
            target_model=self.target_model,
            mapping_config=arch_config,
            device=self.device,
        )
        projected_state_dict = self.projector.project_all()

        # 第四步：完成
        print(f"  [4/4] 完成！共对齐 {len(projected_state_dict)} 个参数")

        return projected_state_dict

    def get_load_summary(self) -> Dict[str, Any]:
        """获取加载摘要"""
        return {
            "detected_architecture": self.detected_architecture,
            "has_projector": self.projector is not None,
            "projection_layer_count": len(self.projector.projection_layers) if self.projector else 0,
        }


class MultiModelWeightTree:
    """
    语言模型树 — 管理多个第三方模型权重

    支持：
        - 同时加载多个模型
        - 不同世代的模型叠加
        - 不同品牌的模型融合

    这就是"语言模型树"的核心
    """

    def __init__(self, target_model: nn.Module):
        self.target_model = target_model
        self.loaded_models: Dict[str, dict] = {}  # model_id → state_dict
        self.loaders: Dict[str, ThirdPartyWeightLoader] = {}

    def add_model(self, model_id: str, model_path: str):
        """添加一个模型到树里"""
        print(f"\n=== 加载模型到语言模型树：{model_id} ===")

        loader = ThirdPartyWeightLoader(target_model=self.target_model)
        state_dict = loader.load_from_file(model_path)

        self.loaded_models[model_id] = state_dict
        self.loaders[model_id] = loader

        print(f"模型 {model_id} 加载完成")

    def fuse_models(self, model_ids: Optional[List[str]] = None, weights: Optional[List[float]] = None) -> dict:
        """
        融合多个模型的权重（加权平均）

        用法：
            fused = tree.fuse_models(["qwen2", "qwen3"], weights=[0.6, 0.4])
        """
        if model_ids is None:
            model_ids = list(self.loaded_models.keys())

        if weights is None:
            weights = [1.0 / len(model_ids)] * len(model_ids)

        assert len(model_ids) == len(weights), "模型数量和权重数量不一致"

        print(f"\n=== 融合 {len(model_ids)} 个模型权重 ===")

        # 收集所有参数名
        all_param_names = set()
        for model_id in model_ids:
            all_param_names.update(self.loaded_models[model_id].keys())

        # 加权平均
        fused = {}
        for param_name in all_param_names:
            param_sum = None
            weight_sum = 0.0

            for model_id, w in zip(model_ids, weights):
                if param_name in self.loaded_models[model_id]:
                    param = self.loaded_models[model_id][param_name].float()
                    if param_sum is None:
                        param_sum = param * w
                    else:
                        # 形状可能不一样，只融合形状一样的
                        if param_sum.shape == param.shape:
                            param_sum += param * w
                    weight_sum += w

            if param_sum is not None and weight_sum > 0:
                fused[param_name] = (param_sum / weight_sum).to(self.target_model.dtype)

        print(f"融合完成，共 {len(fused)} 个参数")
        return fused

    def get_all_param_names(self) -> List[str]:
        """获取所有加载过的模型的参数名"""
        names = set()
        for state_dict in self.loaded_models.values():
            names.update(state_dict.keys())
        return sorted(list(names))
