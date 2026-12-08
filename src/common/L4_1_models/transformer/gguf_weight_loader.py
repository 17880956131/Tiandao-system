# -*- coding: utf-8 -*-
"""
GGUF量化模型权重加载器
[P171] 从Ollama的GGUF格式模型中提取权重，直接加载到天道项目模型中

支持：
1. 读取GGUF元数据（架构、层数、维度等）
2. 提取并反量化权重张量
3. 键名映射到天道项目模型格式
4. 部分层加载（层数不匹配时取前N层）
5. 词表大小适配
"""
from __future__ import annotations

import os
import logging
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path

import torch
import numpy as np

logger = logging.getLogger(__name__)


class GGUFWeightLoader:
    """GGUF量化模型权重加载器"""

    # GGUF到天道项目的键名映射
    # [P188] 修正：四头模型使用output_norm（非final_norm），原映射导致输出归一化权重永远加载不上
    KEY_MAPPING = {
        "token_embd.weight": "embedding.weight",
        "output_norm.weight": "output_norm.weight",
        "output.weight": "lm_head.weight",
    }

    # 层内键名映射（GGUF → FourHeadLanguageModel简洁命名）
    LAYER_KEY_MAPPING = {
        "attn_norm.weight": "norm1.weight",
        "attn_q.weight": "W_Q.weight",
        "attn_q.bias": "W_Q.bias",
        "attn_k.weight": "W_K.weight",
        "attn_k.bias": "W_K.bias",
        "attn_v.weight": "W_V.weight",
        "attn_v.bias": "W_V.bias",
        "attn_output.weight": "out_proj.weight",
        "ffn_norm.weight": "norm2.weight",
        "ffn_gate.weight": "gate_proj.weight",
        "ffn_up.weight": "up_proj.weight",
        "ffn_down.weight": "down_proj.weight",
    }

    def __init__(self, gguf_path: str):
        """
        Args:
            gguf_path: GGUF文件路径
        """
        self.gguf_path = gguf_path
        self._reader = None
        self._metadata = None
        self._weights_cache = None

    def _get_reader(self):
        """获取GGUF读取器（懒加载）"""
        if self._reader is None:
            from gguf import GGUFReader
            self._reader = GGUFReader(self.gguf_path)
        return self._reader

    def get_metadata(self) -> Dict[str, Any]:
        """读取模型元数据"""
        if self._metadata is not None:
            return self._metadata

        reader = self._get_reader()
        metadata = {
            "architecture": "unknown",
            "num_layers": 0,
            "hidden_size": 0,
            "num_attention_heads": 0,
            "num_kv_heads": 0,
            "intermediate_size": 0,
            "vocab_size": 0,
            "max_position_embeddings": 0,
            "quantization_type": "unknown",
            "num_tensors": len(reader.tensors),
        }

        # 解析架构
        arch_field = reader.fields.get("general.architecture")
        if arch_field is not None and hasattr(arch_field, 'parts'):
            try:
                metadata["architecture"] = str(arch_field.parts[4].tobytes().decode('utf-8'))
            except Exception as e:
                logger.debug("get_metadata 执行失败: %s", e)

        # 解析量化类型
        ftype_field = reader.fields.get("general.file_type")
        if ftype_field is not None:
            try:
                ftype = int(ftype_field.parts[3][0])
                quant_map = {
                    0: "FP32", 1: "FP16", 2: "Q4_0", 3: "Q4_1",
                    7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K",
                    11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L",
                    14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M",
                }
                metadata["quantization_type"] = quant_map.get(ftype, f"type_{ftype}")
            except Exception as e:
                logger.debug("get_metadata 执行失败: %s", e)

        # 解析架构参数（qwen2格式）
        arch = metadata["architecture"]
        prefix = arch if arch else "qwen2"

        field_mappings = {
            f"{prefix}.block_count": "num_layers",
            f"{prefix}.embedding_length": "hidden_size",
            f"{prefix}.attention.head_count": "num_attention_heads",
            f"{prefix}.attention.head_count_kv": "num_kv_heads",
            f"{prefix}.feed_forward_length": "intermediate_size",
            f"{prefix}.context_length": "max_position_embeddings",
        }

        for field_name, meta_key in field_mappings.items():
            field = reader.fields.get(field_name)
            if field is not None:
                try:
                    metadata[meta_key] = int(field.parts[3][0])
                except Exception as e:
                    logger.debug("get_metadata 执行失败: %s", e)

        # 词表大小从token_embd权重形状推断
        # GGUF中shape格式是[hidden_size, vocab_size]，与PyTorch相反
        for tensor in reader.tensors:
            if tensor.name == "token_embd.weight":
                try:
                    shape = list(tensor.shape)
                    if len(shape) >= 2:
                        metadata["vocab_size"] = int(shape[1])  # GGUF: [hidden, vocab]
                    elif len(shape) == 1:
                        metadata["vocab_size"] = int(shape[0])
                except Exception as e:
                    logger.debug("get_metadata 执行失败: %s", e)
                break

        self._metadata = metadata
        return metadata

    def extract_all_weights(self) -> Dict[str, torch.Tensor]:
        """提取所有权重张量（反量化为FP32）"""
        if self._weights_cache is not None:
            return self._weights_cache

        from gguf import dequantize, GGMLQuantizationType

        reader = self._get_reader()
        weights = {}

        for tensor in reader.tensors:
            try:
                qtype = tensor.tensor_type
                # FP32张量直接使用，量化张量使用dequantize反量化
                if qtype == GGMLQuantizationType.F32:
                    arr = np.array(tensor.data, dtype=np.float32)
                else:
                    arr = dequantize(tensor.data, qtype)
                    if arr.dtype != np.float32:
                        arr = arr.astype(np.float32)

                weights[tensor.name] = torch.from_numpy(arr.copy())
            except Exception as e:
                logger.debug(f"跳过张量 {tensor.name}: {e}")

        self._weights_cache = weights
        logger.info(f"从GGUF提取了 {len(weights)} 个张量")
        return weights

    def map_to_whole_brain_keys(
        self,
        weights: Dict[str, torch.Tensor],
        target_num_layers: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        将GGUF键名映射为天道项目模型键名

        Args:
            weights: GGUF格式的权重字典
            target_num_layers: 目标层数（如果小于源层数，只取前N层）

        Returns:
            天道项目格式的权重字典
        """
        metadata = self.get_metadata()
        source_layers = metadata["num_layers"]

        if target_num_layers is None:
            target_num_layers = source_layers

        mapped = {}
        layers_to_load = min(source_layers, target_num_layers)

        # 映射非层权重
        for gguf_key, td_key in self.KEY_MAPPING.items():
            if gguf_key in weights:
                mapped[td_key] = weights[gguf_key]

        # 映射层权重
        for layer_idx in range(layers_to_load):
            layer_prefix = f"blk.{layer_idx}."
            for gguf_suffix, td_suffix in self.LAYER_KEY_MAPPING.items():
                gguf_key = f"{layer_prefix}{gguf_suffix}"
                if gguf_key in weights:
                    td_key = f"layers.{layer_idx}.{td_suffix}"
                    mapped[td_key] = weights[gguf_key]

        logger.info(
            f"键名映射完成: {len(weights)} -> {len(mapped)}, "
            f"加载层数: {layers_to_load}/{source_layers}"
        )
        return mapped

    def load_to_model(
        self,
        model: torch.nn.Module,
        target_num_layers: Optional[int] = None,
        strict: bool = False,
        freeze_loaded: bool = True,
    ) -> Dict[str, Any]:
        """
        直接加载GGUF权重到模型

        Args:
            model: 目标模型
            target_num_layers: 目标层数
            strict: 是否严格匹配
            freeze_loaded: 是否冻结加载的权重

        Returns:
            加载结果统计
        """
        # 提取权重
        weights = self.extract_all_weights()

        # 映射键名
        mapped_weights = self.map_to_whole_brain_keys(weights, target_num_layers)

        # [P189] 异构架构尽力加载：逐键按形状匹配，跳过size mismatch（不崩溃）
        model_sd = model.state_dict()
        compatible = {}
        skipped_mismatch = {}
        for k, v in mapped_weights.items():
            if k in model_sd and model_sd[k].shape == v.shape:
                compatible[k] = v
            else:
                skipped_mismatch[k] = (tuple(v.shape),
                                       tuple(model_sd[k].shape) if k in model_sd else None)
        missing_keys = sorted(set(model_sd.keys()) - set(compatible.keys()))
        result = model.load_state_dict(compatible, strict=False)

        # 冻结加载的权重
        if freeze_loaded:
            loaded_keys = set(compatible.keys())
            for name, param in model.named_parameters():
                if name in loaded_keys:
                    param.requires_grad = False

        stats = {
            "total_source_tensors": len(weights),
            "total_mapped_tensors": len(mapped_weights),
            "loaded_tensors": len(compatible),
            "skipped_mismatch": len(skipped_mismatch),
            "skipped_mismatch_keys": list(skipped_mismatch.keys())[:20],
            "missing_keys": len(missing_keys),
            "unexpected_keys": len(result.unexpected_keys) if hasattr(result, 'unexpected_keys') else 0,
            "frozen": freeze_loaded,
            "metadata": self.get_metadata(),
        }

        logger.info(f"GGUF权重加载完成: {stats}")
        return stats


def load_gguf_weights(
    model: torch.nn.Module,
    gguf_path: str,
    target_num_layers: Optional[int] = None,
    strict: bool = False,
    freeze_loaded: bool = True,
) -> Dict[str, Any]:
    """
    便捷函数：加载GGUF权重到模型

    Args:
        model: 目标模型
        gguf_path: GGUF文件路径
        target_num_layers: 目标层数
        strict: 是否严格匹配
        freeze_loaded: 是否冻结加载的权重

    Returns:
        加载结果统计
    """
    loader = GGUFWeightLoader(gguf_path)
    return loader.load_to_model(model, target_num_layers, strict, freeze_loaded)


# 测试代码
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    gguf_path = os.environ.get(
        "TIANDAO_GGUF_BLOB",
        str(Path.home() / ".ollama" / "models" / "blobs"
            / "sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515"),
    )

    loader = GGUFWeightLoader(gguf_path)

    # 测试元数据
    metadata = loader.get_metadata()
    print("=== 模型元数据 ===")
    for k, v in metadata.items():
        print(f"  {k}: {v}")

    # 测试权重提取
    weights = loader.extract_all_weights()
    print(f"\n=== 权重提取 ===")
    print(f"  总张量数: {len(weights)}")
    total_params = sum(p.numel() for p in weights.values())
    print(f"  总参数量: {total_params:,}")

    # 测试键名映射
    mapped = loader.map_to_whole_brain_keys(weights, target_num_layers=12)
    print(f"\n=== 键名映射（目标12层）===")
    print(f"  映射后张量数: {len(mapped)}")
    print(f"  示例键: {list(mapped.keys())[:5]}")
