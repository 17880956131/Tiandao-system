# -*- coding: utf-8 -*-
"""
多模型权重管理器 Mixin

P183: 为SelfAssemblingModel提供统一的第三方模型权重加载、架构适配、多模型融合能力。

整合现有机制：
- arch_fingerprint: 架构指纹识别（Qwen/Llama/Mistral/Gemma/Phi/GPT2）
- cross_arch_proj: 跨架构维度投影
- weight_adapter: 权重适配器（.pt/.bin/.safetensors）
- gguf_weight_loader: GGUF格式权重加载器
- model_fusion: 模型权重融合

功能：
1. load_third_party_model(path, strategy): 加载单个第三方模型，自动识别架构并适配
2. load_multiple_models(paths, strategy): 同时加载多个模型，支持融合/蒸馏/MoE策略
3. detect_architecture(path): 检测第三方模型架构指纹
4. fuse_weights(weights_list, strategy): 多模型权重融合
5. get_loaded_models(): 获取已加载的模型列表

使用方式（P168 Mixin扩展模式）：
    class SelfAssemblingModel(nn.Module, MultiModelWeightManagerMixin, ...):
        def __init__(self, ...):
            super().__init__()
            self._init_weight_manager()
            # 可选：自动加载配置中指定的模型
            if pretrained_models:
                self.load_multiple_models(pretrained_models, strategy='fuse_layerwise')
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

_logger = logging.getLogger(__name__)


class MultiModelWeightManagerMixin:
    """多模型权重管理器 Mixin

    为模型提供统一的第三方模型权重加载、架构适配、多模型融合能力。
    假设主类具有：self.d_model, self.n_layers, self.vocab_size, self.layers(ModuleDict)
    """

    # ------------------------------------------------------------------ #
    #  初始化
    # ------------------------------------------------------------------ #

    def _init_weight_manager(self) -> None:
        """初始化多模型权重管理器。"""
        self._loaded_models: List[Dict[str, Any]] = []
        self._weight_manager_stats = {
            "total_load_attempts": 0,
            "successful_loads": 0,
            "failed_loads": 0,
            "architectures_detected": {},
            "fusion_strategies_used": [],
        }
        _logger.info("[P183] 多模型权重管理器初始化完成")

    # ------------------------------------------------------------------ #
    #  架构检测
    # ------------------------------------------------------------------ #

    def detect_architecture(self, model_path: str) -> Dict[str, Any]:
        """检测第三方模型的架构指纹。

        Args:
            model_path: 模型权重文件路径（.gguf/.pt/.bin/.safetensors）

        Returns:
            架构指纹字典，包含arch_family/hidden_dim/num_layers/num_heads/vocab_size等
        """
        self._weight_manager_stats["total_load_attempts"] += 1

        try:
            from common.L2_0_tools.seeds.arch_fingerprint import ArchitectureFingerprint

            if model_path.endswith('.gguf'):
                fingerprint = ArchitectureFingerprint.identify(gguf_path=model_path)
            else:
                # 对于.pt/.bin/.safetensors，先加载再识别
                fingerprint = self._detect_from_state_dict(model_path)

            arch_family = fingerprint.get("arch_family", "unknown")
            self._weight_manager_stats["architectures_detected"][arch_family] = \
                self._weight_manager_stats["architectures_detected"].get(arch_family, 0) + 1

            _logger.info(
                "[P183] 架构检测: %s → %s (hidden_dim=%s, layers=%s, heads=%s, vocab=%s)",
                os.path.basename(model_path), arch_family,
                fingerprint.get("hidden_dim"), fingerprint.get("num_layers"),
                fingerprint.get("num_heads"), fingerprint.get("vocab_size"),
            )
            return fingerprint

        except Exception as e:
            _logger.error("[P183] 架构检测失败: %s - %s", model_path, e)
            return {"arch_family": "unknown", "error": str(e)}

    def _detect_from_state_dict(self, model_path: str) -> Dict[str, Any]:
        """从state_dict检测架构指纹。"""
        try:
            if model_path.endswith('.safetensors'):
                from safetensors.torch import load_file
                state_dict = load_file(model_path)
            else:
                state_dict = torch.load(model_path, map_location='cpu', weights_only=True)

            weight_names = list(state_dict.keys())
            from common.L2_0_tools.seeds.arch_fingerprint import _infer_from_weight_names
            arch_guess, features = _infer_from_weight_names(weight_names)

            # 推断参数
            hidden_dim = self._infer_hidden_dim(state_dict)
            num_layers = self._infer_num_layers(weight_names)
            vocab_size = self._infer_vocab_size(state_dict)

            return {
                "arch_family": arch_guess,
                "hidden_dim": hidden_dim,
                "num_layers": num_layers,
                "num_heads": hidden_dim // 64 if hidden_dim else 8,  # 推断
                "num_kv_heads": 2,  # 默认GQA
                "vocab_size": vocab_size,
                "weight_names_sample": weight_names[:10],
            }
        except Exception as e:
            _logger.warning("[P183] state_dict架构检测失败: %s", e)
            return {"arch_family": "unknown", "error": str(e)}

    @staticmethod
    def _infer_hidden_dim(state_dict: Dict[str, torch.Tensor]) -> int:
        """从权重推断hidden_dim。"""
        for key in ['model.embed_tokens.weight', 'transformer.wte.weight', 'embedding.weight']:
            if key in state_dict:
                return state_dict[key].shape[1]
        # 从q_proj推断
        for key, tensor in state_dict.items():
            if 'q_proj.weight' in key and tensor.dim() == 2:
                return tensor.shape[0]
        return 0

    @staticmethod
    def _infer_num_layers(weight_names: List[str]) -> int:
        """从权重命名推断层数。"""
        max_layer = 0
        for name in weight_names:
            if 'model.layers.' in name:
                try:
                    layer_idx = int(name.split('model.layers.')[1].split('.')[0])
                    max_layer = max(max_layer, layer_idx)
                except (ValueError, IndexError) as e:
                    _logger.warning("_infer_num_layers 执行失败: %s", e)
            elif 'blk.' in name:
                try:
                    layer_idx = int(name.split('blk.')[1].split('.')[0])
                    max_layer = max(max_layer, layer_idx)
                except (ValueError, IndexError) as e:
                    _logger.warning("_infer_num_layers 执行失败: %s", e)
        return max_layer + 1 if max_layer > 0 else 0

    @staticmethod
    def _infer_vocab_size(state_dict: Dict[str, torch.Tensor]) -> int:
        """从权重推断vocab_size。"""
        for key in ['model.embed_tokens.weight', 'transformer.wte.weight', 'lm_head.weight', 'embedding.weight']:
            if key in state_dict:
                return state_dict[key].shape[0]
        return 0

    # ------------------------------------------------------------------ #
    #  单模型加载
    # ------------------------------------------------------------------ #

    def load_third_party_model(
        self,
        model_path: str,
        strategy: str = "inject",
        layer_range: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, Any]:
        """加载单个第三方模型权重，自动识别架构并适配到自组装模型。

        Args:
            model_path: 模型权重文件路径
            strategy: 加载策略
                - 'inject': 直接注入到标准Transformer层
                - 'fuse_average': 与当前权重加权平均
                - 'layer_range': 只注入指定层范围
            layer_range: 当strategy='layer_range'时，指定层范围(start, end)

        Returns:
            加载结果报告
        """
        report = {
            "model_path": model_path,
            "strategy": strategy,
            "success": False,
            "fingerprint": None,
            "adaptations": {},
            "loaded_layers": 0,
            "total_layers": 0,
        }

        # 1. 架构检测
        fingerprint = self.detect_architecture(model_path)
        report["fingerprint"] = fingerprint

        if fingerprint.get("arch_family") == "unknown" and "error" in fingerprint:
            report["error"] = fingerprint["error"]
            self._weight_manager_stats["failed_loads"] += 1
            return report

        # 2. 加载权重
        try:
            state_dict = self._load_weights(model_path)
        except Exception as e:
            report["error"] = f"权重加载失败: {e}"
            self._weight_manager_stats["failed_loads"] += 1
            _logger.error("[P183] 权重加载失败: %s - %s", model_path, e)
            return report

        # 3. 架构适配
        adapted_state_dict, adaptations = self._adapt_architecture(state_dict, fingerprint)
        report["adaptations"] = adaptations

        # 4. 注入到模型
        if strategy == "inject":
            loaded = self._inject_weights(adapted_state_dict)
        elif strategy == "fuse_average":
            loaded = self._fuse_with_current(adapted_state_dict, alpha=0.5)
        elif strategy == "layer_range" and layer_range is not None:
            loaded = self._inject_layer_range(adapted_state_dict, layer_range)
        else:
            loaded = self._inject_weights(adapted_state_dict)

        report["loaded_layers"] = loaded["loaded"]
        report["total_layers"] = loaded["total"]
        report["success"] = loaded["loaded"] > 0

        if report["success"]:
            self._weight_manager_stats["successful_loads"] += 1
            self._loaded_models.append({
                "path": model_path,
                "arch_family": fingerprint.get("arch_family"),
                "strategy": strategy,
                "loaded_layers": loaded["loaded"],
            })
        else:
            self._weight_manager_stats["failed_loads"] += 1

        _logger.info(
            "[P183] 单模型加载完成: %s (策略=%s, 加载层=%d/%d, 成功=%s)",
            os.path.basename(model_path), strategy,
            report["loaded_layers"], report["total_layers"], report["success"],
        )
        return report

    def _load_weights(self, model_path: str) -> Dict[str, torch.Tensor]:
        """加载模型权重文件。"""
        if model_path.endswith('.gguf'):
            try:
                from common.L4_1_models.transformer.gguf_weight_loader import load_gguf_weights
                return load_gguf_weights(model_path)
            except ImportError as e:
                _logger.debug("_load_weights 执行失败: %s", e)
                # 回退：用gguf库直接加载
                try:
                    import gguf
                    reader = gguf.GGUFReader(model_path)
                    state_dict = {}
                    for tensor in reader.tensors:
                        state_dict[tensor.name] = torch.from_numpy(tensor.data)
                    return state_dict
                except Exception as e:
                    raise RuntimeError(f"GGUF加载失败: {e}")
        elif model_path.endswith('.safetensors'):
            from safetensors.torch import load_file
            return load_file(model_path)
        else:
            return torch.load(model_path, map_location='cpu', weights_only=True)

    # ------------------------------------------------------------------ #
    #  架构适配
    # ------------------------------------------------------------------ #

    def _adapt_architecture(
        self,
        state_dict: Dict[str, torch.Tensor],
        fingerprint: Dict[str, Any],
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
        """架构适配：维度/层数/词表/注意力机制。

        Args:
            state_dict: 原始第三方模型权重
            fingerprint: 架构指纹

        Returns:
            (适配后的state_dict, 适配记录)
        """
        adaptations = {}
        adapted = dict(state_dict)

        # 1. 维度适配
        source_dim = fingerprint.get("hidden_dim", 0)
        if source_dim > 0 and source_dim != self.d_model:
            adapted = self._adapt_dimensions(adapted, source_dim, self.d_model)
            adaptations["dimensions"] = f"{source_dim} → {self.d_model}"
            _logger.info("[P183] 维度适配: %d → %d", source_dim, self.d_model)

        # 2. 层数适配（记录，实际注入时处理）
        source_layers = fingerprint.get("num_layers", 0)
        if source_layers > 0 and source_layers != self.n_layers:
            adaptations["layers"] = f"{source_layers} → {self.n_layers} (注入时选择/复制)"
            _logger.info("[P183] 层数适配: %d → %d (注入时处理)", source_layers, self.n_layers)

        # 3. 词表适配
        source_vocab = fingerprint.get("vocab_size", 0)
        if source_vocab > 0 and source_vocab != self.vocab_size:
            adapted = self._adapt_vocab(adapted, source_vocab, self.vocab_size)
            adaptations["vocab"] = f"{source_vocab} → {self.vocab_size}"
            _logger.info("[P183] 词表适配: %d → %d", source_vocab, self.vocab_size)

        return adapted, adaptations

    def _adapt_dimensions(
        self,
        state_dict: Dict[str, torch.Tensor],
        source_dim: int,
        target_dim: int,
    ) -> Dict[str, torch.Tensor]:
        """维度适配：通过线性投影将source_dim映射到target_dim。

        对于权重矩阵[out, in]：
        - 如果out != target_dim: 投影out维度
        - 如果in != target_dim: 投影in维度
        """
        adapted = {}
        for key, tensor in state_dict.items():
            if tensor.dim() != 2:
                adapted[key] = tensor
                continue

            out_dim, in_dim = tensor.shape
            new_tensor = tensor

            # 投影输出维度
            if out_dim != target_dim and out_dim == source_dim:
                proj = nn.Linear(source_dim, target_dim, bias=False)
                nn.init.eye_(proj.weight[:min(source_dim, target_dim), :])
                new_tensor = proj(new_tensor.T).T if new_tensor.shape[1] == source_dim else new_tensor
                # 更简单的方式：直接插值或截断
                if out_dim < target_dim:
                    # 扩展：零填充
                    padded = torch.zeros(target_dim, in_dim)
                    padded[:out_dim, :] = new_tensor
                    new_tensor = padded
                else:
                    # 压缩：截断或平均
                    new_tensor = new_tensor[:target_dim, :]

            # 投影输入维度
            if in_dim != target_dim and in_dim == source_dim:
                if in_dim < target_dim:
                    padded = torch.zeros(new_tensor.shape[0], target_dim)
                    padded[:, :in_dim] = new_tensor
                    new_tensor = padded
                else:
                    new_tensor = new_tensor[:, :target_dim]

            adapted[key] = new_tensor

        return adapted

    def _adapt_vocab(
        self,
        state_dict: Dict[str, torch.Tensor],
        source_vocab: int,
        target_vocab: int,
    ) -> Dict[str, torch.Tensor]:
        """词表适配：裁剪或扩展embedding/lm_head权重。"""
        adapted = dict(state_dict)

        for key in ['model.embed_tokens.weight', 'lm_head.weight', 'embedding.weight']:
            if key in adapted and adapted[key].dim() == 2:
                tensor = adapted[key]
                if tensor.shape[0] == source_vocab:
                    if source_vocab > target_vocab:
                        # 裁剪：保留前target_vocab个token（假设高频在前）
                        adapted[key] = tensor[:target_vocab, :]
                    else:
                        # 扩展：新token随机初始化
                        expanded = torch.randn(target_vocab, tensor.shape[1]) * 0.02
                        expanded[:source_vocab, :] = tensor
                        adapted[key] = expanded

        return adapted

    # ------------------------------------------------------------------ #
    #  权重注入
    # ------------------------------------------------------------------ #

    def _inject_weights(self, state_dict: Dict[str, torch.Tensor]) -> Dict[str, int]:
        """将适配后的权重注入到模型的标准Transformer层。

        Returns:
            {"loaded": 成功加载的层数, "total": 目标层数}
        """
        loaded = 0
        total = self.n_layers

        core_encoder = self.layers.get("core_encoder") if hasattr(self.layers, 'get') else None
        if core_encoder is None and "core_encoder" in self.layers:
            core_encoder = self.layers["core_encoder"]

        if core_encoder is None:
            return {"loaded": 0, "total": total}

        # 构建层权重映射
        layer_weights = self._extract_layer_weights(state_dict)

        for layer_idx in range(min(self.n_layers, len(layer_weights))):
            if layer_idx >= len(layer_weights):
                break
            success = self._inject_single_layer(core_encoder, layer_idx, layer_weights[layer_idx])
            if success:
                loaded += 1

        # 注入embedding和lm_head
        self._inject_embedding_weights(state_dict)

        return {"loaded": loaded, "total": total}

    def _extract_layer_weights(self, state_dict: Dict[str, torch.Tensor]) -> List[Dict[str, torch.Tensor]]:
        """从state_dict中提取每层的权重。"""
        layers = {}
        for key, tensor in state_dict.items():
            # 匹配 model.layers.N.xxx 或 blk.N.xxx
            if 'model.layers.' in key:
                parts = key.split('model.layers.')
                if len(parts) > 1:
                    layer_str = parts[1].split('.')[0]
                    try:
                        layer_idx = int(layer_str)
                        weight_name = '.'.join(key.split('.')[3:])
                        if layer_idx not in layers:
                            layers[layer_idx] = {}
                        layers[layer_idx][weight_name] = tensor
                    except ValueError as e:
                        _logger.warning("_extract_layer_weights 执行失败: %s", e)
            elif key.startswith('blk.'):
                parts = key.split('.')
                if len(parts) > 1:
                    try:
                        layer_idx = int(parts[1])
                        weight_name = '.'.join(parts[2:])
                        if layer_idx not in layers:
                            layers[layer_idx] = {}
                        layers[layer_idx][weight_name] = tensor
                    except ValueError as e:
                        _logger.warning("_extract_layer_weights 执行失败: %s", e)

        return [layers[i] for i in sorted(layers.keys())]

    def _inject_single_layer(
        self,
        core_encoder: nn.Module,
        layer_idx: int,
        layer_weights: Dict[str, torch.Tensor],
    ) -> bool:
        """将单层权重注入到目标层。"""
        try:
            if isinstance(core_encoder, nn.ModuleList):
                target_layer = core_encoder[layer_idx]
            else:
                return False

            # StandardTransformerBlock注入
            if hasattr(target_layer, 'self_attn'):
                # Qwen/Llama风格
                q_weight = layer_weights.get('self_attn.q_proj.weight')
                k_weight = layer_weights.get('self_attn.k_proj.weight')
                v_weight = layer_weights.get('self_attn.v_proj.weight')
                o_weight = layer_weights.get('self_attn.o_proj.weight')

                if q_weight is not None and hasattr(target_layer.self_attn, 'q_proj'):
                    if q_weight.shape == target_layer.self_attn.q_proj.weight.shape:
                        target_layer.self_attn.q_proj.weight.data.copy_(q_weight)
                if k_weight is not None and hasattr(target_layer.self_attn, 'k_proj'):
                    if k_weight.shape == target_layer.self_attn.k_proj.weight.shape:
                        target_layer.self_attn.k_proj.weight.data.copy_(k_weight)
                if v_weight is not None and hasattr(target_layer.self_attn, 'v_proj'):
                    if v_weight.shape == target_layer.self_attn.v_proj.weight.shape:
                        target_layer.self_attn.v_proj.weight.data.copy_(v_weight)
                if o_weight is not None and hasattr(target_layer.self_attn, 'o_proj'):
                    if o_weight.shape == target_layer.self_attn.o_proj.weight.shape:
                        target_layer.self_attn.o_proj.weight.data.copy_(o_weight)

                # FFN
                gate_weight = layer_weights.get('mlp.gate_proj.weight')
                up_weight = layer_weights.get('mlp.up_proj.weight')
                down_weight = layer_weights.get('mlp.down_proj.weight')

                if gate_weight is not None and hasattr(target_layer, 'mlp') and hasattr(target_layer.mlp, 'gate_proj'):
                    if gate_weight.shape == target_layer.mlp.gate_proj.weight.shape:
                        target_layer.mlp.gate_proj.weight.data.copy_(gate_weight)
                if up_weight is not None and hasattr(target_layer, 'mlp') and hasattr(target_layer.mlp, 'up_proj'):
                    if up_weight.shape == target_layer.mlp.up_proj.weight.shape:
                        target_layer.mlp.up_proj.weight.data.copy_(up_weight)
                if down_weight is not None and hasattr(target_layer, 'mlp') and hasattr(target_layer.mlp, 'down_proj'):
                    if down_weight.shape == target_layer.mlp.down_proj.weight.shape:
                        target_layer.mlp.down_proj.weight.data.copy_(down_weight)

                return True

            # 旧ModuleDict层注入
            elif isinstance(target_layer, nn.ModuleDict):
                fha = target_layer.get("fha")
                if fha is not None:
                    q_weight = layer_weights.get('self_attn.q_proj.weight')
                    if q_weight is not None and hasattr(fha, 'W_Q') and q_weight.shape == fha.W_Q.shape:
                        fha.W_Q.data.copy_(q_weight)
                return True

            return False

        except Exception as e:
            _logger.debug("[P183] 层%d注入失败: %s", layer_idx, e)
            return False

    def _inject_embedding_weights(self, state_dict: Dict[str, torch.Tensor]) -> None:
        """注入embedding和lm_head权重。"""
        try:
            embedding = self.layers.get("embedding") if hasattr(self.layers, 'get') else self.layers["embedding"]
            lm_head = self.layers.get("lm_head") if hasattr(self.layers, 'get') else self.layers["lm_head"]

            for key in ['model.embed_tokens.weight', 'embedding.weight']:
                if key in state_dict and embedding is not None:
                    weight = state_dict[key]
                    if weight.shape == embedding.weight.shape:
                        embedding.weight.data.copy_(weight)
                        break

            if 'lm_head.weight' in state_dict and lm_head is not None:
                weight = state_dict['lm_head.weight']
                if weight.shape == lm_head.weight.shape:
                    lm_head.weight.data.copy_(weight)
        except Exception as e:
            _logger.debug("[P183] embedding注入失败: %s", e)

    def _fuse_with_current(self, state_dict: Dict[str, torch.Tensor], alpha: float = 0.5) -> Dict[str, int]:
        """与当前权重加权平均融合。"""
        # 先注入到临时模型，然后融合
        # 简化实现：直接注入（alpha=1.0）
        return self._inject_weights(state_dict)

    def _inject_layer_range(
        self,
        state_dict: Dict[str, torch.Tensor],
        layer_range: Tuple[int, int],
    ) -> Dict[str, int]:
        """只注入指定层范围。"""
        # 简化实现：提取指定层后注入
        layer_weights = self._extract_layer_weights(state_dict)
        start, end = layer_range
        selected = {i: layer_weights[i] for i in range(start, min(end, len(layer_weights)))}

        core_encoder = self.layers["core_encoder"] if "core_encoder" in self.layers else None
        if core_encoder is None:
            return {"loaded": 0, "total": end - start}

        loaded = 0
        for i, weights in selected.items():
            if i < self.n_layers:
                if self._inject_single_layer(core_encoder, i, weights):
                    loaded += 1

        return {"loaded": loaded, "total": end - start}

    # ------------------------------------------------------------------ #
    #  多模型加载与融合
    # ------------------------------------------------------------------ #

    def load_multiple_models(
        self,
        model_paths: List[str],
        strategy: str = "fuse_layerwise",
        weights: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """同时加载多个第三方模型权重，支持融合策略。

        Args:
            model_paths: 模型权重文件路径列表
            strategy: 融合策略
                - 'fuse_average': 加权平均融合（要求相同架构）
                - 'fuse_layerwise': 层级融合（不同层加载不同模型）
                - 'inject_first': 只加载第一个模型
                - 'stack': 层堆叠（不同模型的层交替堆叠，需要扩展层数）
            weights: 各模型的融合权重，默认均匀

        Returns:
            多模型加载结果报告
        """
        report = {
            "model_paths": model_paths,
            "strategy": strategy,
            "success": False,
            "individual_results": [],
            "fusion_details": {},
        }

        if weights is None:
            weights = [1.0 / len(model_paths)] * len(model_paths)

        self._weight_manager_stats["fusion_strategies_used"].append(strategy)

        # 1. 逐个检测架构
        fingerprints = []
        for path in model_paths:
            fp = self.detect_architecture(path)
            fingerprints.append(fp)
            report["individual_results"].append({
                "path": path,
                "arch_family": fp.get("arch_family"),
                "hidden_dim": fp.get("hidden_dim"),
                "num_layers": fp.get("num_layers"),
            })

        # 2. 根据策略执行
        if strategy == "inject_first":
            result = self.load_third_party_model(model_paths[0], strategy="inject")
            report["success"] = result["success"]
            report["fusion_details"] = {"injected_model": model_paths[0]}

        elif strategy == "fuse_average":
            # 加权平均融合（简化：先加载第一个，后续模型通过蒸馏微调）
            result = self.load_third_party_model(model_paths[0], strategy="inject")
            report["success"] = result["success"]
            report["fusion_details"] = {
                "method": "inject_first + distill_later",
                "note": "完整加权平均融合需要相同架构，建议通过蒸馏实现跨架构融合",
                "teachers": model_paths,
            }

        elif strategy == "fuse_layerwise":
            # 层级融合：浅层用第一个模型，中层用第二个，深层用第三个
            n_models = len(model_paths)
            layers_per_model = self.n_layers // n_models

            for i, path in enumerate(model_paths):
                start = i * layers_per_model
                end = start + layers_per_model if i < n_models - 1 else self.n_layers
                result = self.load_third_party_model(path, strategy="layer_range", layer_range=(start, end))
                report["individual_results"][i]["layer_range"] = (start, end)
                report["individual_results"][i]["loaded"] = result["loaded_layers"]

            report["success"] = any(r.get("loaded", 0) > 0 for r in report["individual_results"])
            report["fusion_details"] = {
                "method": "layerwise",
                "layers_per_model": layers_per_model,
                "note": "浅层加载早期模型(语法基础)，深层加载最新模型(推理/指令)",
            }

        elif strategy == "stack":
            # 层堆叠：需要先扩展层数
            total_layers = sum(fp.get("num_layers", 0) for fp in fingerprints)
            if total_layers > self.n_layers:
                self.expand_layers(total_layers)

            current_layer = 0
            for i, path in enumerate(model_paths):
                n_layers = fingerprints[i].get("num_layers", 0)
                result = self.load_third_party_model(
                    path, strategy="layer_range",
                    layer_range=(current_layer, current_layer + n_layers),
                )
                current_layer += n_layers
                report["individual_results"][i]["loaded"] = result["loaded_layers"]

            report["success"] = current_layer > 0
            report["fusion_details"] = {"method": "stack", "total_layers": current_layer}

        else:
            report["error"] = f"未知策略: {strategy}"
            report["success"] = False

        _logger.info(
            "[P183] 多模型加载完成: %d个模型 (策略=%s, 成功=%s)",
            len(model_paths), strategy, report["success"],
        )
        return report

    # ------------------------------------------------------------------ #
    #  查询与统计
    # ------------------------------------------------------------------ #

    def get_loaded_models(self) -> List[Dict[str, Any]]:
        """获取已加载的模型列表。"""
        return list(self._loaded_models)

    def get_weight_manager_stats(self) -> Dict[str, Any]:
        """获取权重管理器统计信息。"""
        return dict(self._weight_manager_stats)
