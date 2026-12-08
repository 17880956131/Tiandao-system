# -*- coding: utf-8 -*-
"""
FourHeadLanguageModel VWN Mixin — P168 代码长度治理提取

从 four_head_model.py 提取：
  - _vwn_read_slots / _vwn_write_slots / get_virtual_width_stats / reset_virtual_width_stats
  - load_pretrained_weights
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch

logger = logging.getLogger("FourHeadLanguageModel")


class FourHeadVwnMixin:
    """四头语言模型 VWN Mixin：虚拟宽度槽读写 + 预训练权重加载"""

    def _vwn_read_slots(self, x: torch.Tensor, loop_idx: int) -> torch.Tensor:
        """[P170] VWN：从状态空间读取slots并注入到隐藏状态
        
        每次循环访问不同的slots，实现虚拟宽度扩展。
        """
        if not hasattr(self, 'virtual_width_state') or self.virtual_width_state is None:
            return x
        
        batch_size, seq_len, d_model = x.shape
        vwn = self.virtual_width_state
        
        # 计算本次循环要访问的slots（轮询方式，每次循环访问不同的slots）
        num_access = vwn.num_access_slots
        start_idx = (loop_idx * num_access) % vwn.num_slots
        slot_indices = torch.arange(start_idx, start_idx + num_access) % vwn.num_slots
        
        # 更新访问统计
        for idx in slot_indices:
            vwn.slot_access_count[idx] += 1
        
        # 读取选中的slots
        selected_slots = vwn.state_slots[slot_indices]  # (num_access, slot_dim)
        
        # 将slot信息注入到隐藏状态（广播相加）
        slot_agg = selected_slots.mean(dim=0, keepdim=True).unsqueeze(0)  # (1, 1, d_model)
        
        # 使用投影确保维度匹配
        if vwn.input_proj is not None and not isinstance(vwn.input_proj, nn.Identity):
            slot_agg = vwn.output_proj(slot_agg)
        
        x = x + slot_agg * 0.1  # 小权重注入，避免干扰主计算
        
        return x
    
    def _vwn_write_slots(self, x: torch.Tensor, loop_idx: int) -> torch.Tensor:
        """[P170] VWN：将计算结果写回到状态空间
        
        将隐藏状态的信息写回到对应的slots中。
        """
        if not hasattr(self, 'virtual_width_state') or self.virtual_width_state is None:
            return x
        
        vwn = self.virtual_width_state
        
        # 计算本次循环要写回的slots
        num_access = vwn.num_access_slots
        start_idx = (loop_idx * num_access) % vwn.num_slots
        slot_indices = torch.arange(start_idx, start_idx + num_access) % vwn.num_slots
        
        # 计算隐藏状态的均值（作为要写回的信息）
        hidden_mean = x.mean(dim=(0, 1)).detach()  # (d_model,)
        
        # 投影到slot维度
        if vwn.input_proj is not None and not isinstance(vwn.input_proj, nn.Identity):
            hidden_mean = vwn.input_proj(hidden_mean.unsqueeze(0)).squeeze(0)
        
        # 门控写回（保留旧状态的90%，加入新信息的10%）
        with torch.no_grad():
            for i, slot_idx in enumerate(slot_indices):
                vwn.state_slots[slot_idx] = (
                    vwn.state_slots[slot_idx] * 0.9 + hidden_mean * 0.1
                )
                vwn.slot_write_count[slot_idx] += 1
        
        return x
    
    def get_virtual_width_stats(self) -> dict:
        """[P170] 获取虚拟宽度状态空间统计"""
        if hasattr(self, 'virtual_width_state') and self.virtual_width_state is not None:
            return self.virtual_width_state.get_slot_access_stats()
        return {}
    
    def reset_virtual_width_stats(self):
        """[P170] 重置虚拟宽度状态空间统计"""
        if hasattr(self, 'virtual_width_state') and self.virtual_width_state is not None:
            self.virtual_width_state.reset_stats()

    def load_pretrained_weights(self, weights_path: str, strict: bool = False) -> Dict[str, Any]:
        """加载第三方预训练权重到标准Transformer层

        设计原则：
        - 只加载标准层（embedding + layers + output_norm + lm_head）的权重
        - I头、四头认知层、认知意识矩阵保持随机初始化（后续训练）
        - 支持Qwen2.5等兼容架构的权重文件

        Args:
            weights_path: 权重文件路径（.pt/.pth/.bin）
            strict: 是否严格匹配（False时跳过不匹配的键）

        Returns:
            加载报告字典
        """
        import os
        report = {
            "path": weights_path,
            "loaded": 0,
            "skipped": 0,
            "mismatched": [],
            "errors": [],
        }

        if not os.path.exists(weights_path):
            report["errors"].append(f"文件不存在: {weights_path}")
            return report

        try:
            # 加载权重文件
            if weights_path.endswith('.pt') or weights_path.endswith('.pth'):
                checkpoint = torch.load(weights_path, map_location='cpu', weights_only=False)
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                elif isinstance(checkpoint, dict):
                    state_dict = checkpoint
                else:
                    state_dict = checkpoint.state_dict() if hasattr(checkpoint, 'state_dict') else {}
            else:
                # 尝试用transformers加载
                try:
                    from transformers import AutoModelForCausalLM
                    pretrained = AutoModelForCausalLM.from_pretrained(weights_path, torch_dtype='auto')
                    state_dict = pretrained.state_dict()
                    del pretrained
                except Exception as e:
                    report["errors"].append(f"不支持的格式: {e}")
                    return report

            # 标准层参数名映射（Qwen2.5 → 本模型）
            # Qwen2.5: model.embed_tokens.weight → embedding.weight
            # Qwen2.5: model.layers.N.input_layernorm.weight → layers.N.norm1.weight
            # Qwen2.5: model.layers.N.self_attn.q_proj.weight → layers.N.W_Q.weight
            # Qwen2.5: model.layers.N.self_attn.k_proj.weight → layers.N.W_K.weight
            # Qwen2.5: model.layers.N.self_attn.v_proj.weight → layers.N.W_V.weight
            # Qwen2.5: model.layers.N.self_attn.o_proj.weight → layers.N.out_proj.weight
            # Qwen2.5: model.layers.N.post_attention_layernorm.weight → layers.N.norm2.weight
            # Qwen2.5: model.layers.N.mlp.gate_proj.weight → layers.N.gate_proj.weight
            # Qwen2.5: model.layers.N.mlp.up_proj.weight → layers.N.up_proj.weight
            # Qwen2.5: model.layers.N.mlp.down_proj.weight → layers.N.down_proj.weight
            # Qwen2.5: model.norm.weight → output_norm.weight
            # Qwen2.5: lm_head.weight → lm_head.weight

            name_mapping = {
                'model.embed_tokens.weight': 'embedding.weight',
                'model.norm.weight': 'output_norm.weight',
                'lm_head.weight': 'lm_head.weight',
            }

            # 构建层映射
            for i in range(self.n_layers):
                layer_map = {
                    f'model.layers.{i}.input_layernorm.weight': f'layers.{i}.norm1.weight',
                    f'model.layers.{i}.self_attn.q_proj.weight': f'layers.{i}.W_Q.weight',
                    f'model.layers.{i}.self_attn.q_proj.bias': f'layers.{i}.W_Q.bias',
                    f'model.layers.{i}.self_attn.k_proj.weight': f'layers.{i}.W_K.weight',
                    f'model.layers.{i}.self_attn.k_proj.bias': f'layers.{i}.W_K.bias',
                    f'model.layers.{i}.self_attn.v_proj.weight': f'layers.{i}.W_V.weight',
                    f'model.layers.{i}.self_attn.v_proj.bias': f'layers.{i}.W_V.bias',
                    f'model.layers.{i}.self_attn.o_proj.weight': f'layers.{i}.out_proj.weight',
                    f'model.layers.{i}.post_attention_layernorm.weight': f'layers.{i}.norm2.weight',
                    f'model.layers.{i}.mlp.gate_proj.weight': f'layers.{i}.gate_proj.weight',
                    f'model.layers.{i}.mlp.up_proj.weight': f'layers.{i}.up_proj.weight',
                    f'model.layers.{i}.mlp.down_proj.weight': f'layers.{i}.down_proj.weight',
                }
                name_mapping.update(layer_map)

            # 只加载标准层参数（排除I头、认知层、意识矩阵）
            standard_prefixes = ['embedding.', 'layers.', 'output_norm.', 'lm_head.']

            model_state = self.state_dict()
            loaded_keys = []

            for src_key, value in state_dict.items():
                # 映射参数名
                dst_key = name_mapping.get(src_key, src_key)

                # 只加载标准层参数
                if not any(dst_key.startswith(p) for p in standard_prefixes):
                    report["skipped"] += 1
                    continue

                if dst_key not in model_state:
                    report["mismatched"].append(f"{src_key} → {dst_key} (目标不存在)")
                    continue

                if model_state[dst_key].shape != value.shape:
                    report["mismatched"].append(
                        f"{src_key} → {dst_key} (形状不匹配: {value.shape} vs {model_state[dst_key].shape})"
                    )
                    continue

                model_state[dst_key] = value
                loaded_keys.append(dst_key)
                report["loaded"] += 1

            # 加载到模型
            self.load_state_dict(model_state, strict=False)
            report["loaded_keys"] = loaded_keys

            _logger.info(
                f"预训练权重加载完成: {report['loaded']}个参数, "
                f"{report['skipped']}个跳过, {len(report['mismatched'])}个不匹配"
            )

        except Exception as e:
            report["errors"].append(f"加载异常: {str(e)[:200]}")
            _logger.error(f"预训练权重加载失败: {e}")

        return report
