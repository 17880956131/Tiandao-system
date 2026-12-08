# -*- coding: utf-8 -*-
"""
跨架构投影层 — 用于第三方权重加载时的维度对齐

解决问题：
    源模型维度（如DeepSeek的1536维）和目标标准层维度（如896维）不一样
    直接加载会形状不匹配报错

解决方法：
    用一个线性投影层把源维度投影到目标维度
    比如：1536 → 896

创建时间：2026-09-16
关联事故：P310 第三方权重对齐与语言模型树缺失事故
"""
from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional, Tuple


class CrossArchitectureProjection(nn.Module):
    """
    跨架构维度投影层

    用法：
        proj = CrossArchitectureProjection(source_dim=1536, target_dim=896)
        projected = proj(source_tensor)  # source_tensor: [*, 1536] → [*, 896]
    """

    def __init__(
        self,
        source_dim: int,
        target_dim: int,
        bias: bool = False,
        projection_type: str = "linear",
    ):
        super().__init__()
        self.source_dim = source_dim
        self.target_dim = target_dim
        self.projection_type = projection_type

        if source_dim == target_dim:
            # 维度一样，不需要投影，直接恒等映射
            self.projection = nn.Identity()
            self.needs_projection = False
        else:
            self.needs_projection = True
            if projection_type == "linear":
                # 简单线性投影
                self.projection = nn.Linear(source_dim, target_dim, bias=bias)
            elif projection_type == "mlp":
                # MLP投影（中间加一层隐藏层）
                hidden_dim = (source_dim + target_dim) // 2
                self.projection = nn.Sequential(
                    nn.Linear(source_dim, hidden_dim, bias=bias),
                    nn.GELU(),
                    nn.Linear(hidden_dim, target_dim, bias=bias),
                )
            else:
                raise ValueError(f"Unknown projection_type: {projection_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向计算：把源维度投影到目标维度
        
        支持两种情况：
        1. 普通投影：输入形状[*, source_dim] → [*, target_dim]
        2. embedding投影：输入形状[source_dim, *] → [target_dim, *]
           （用于词表embedding权重，vocab_size在第一维）
        """
        # 检查输入最后一维是否匹配source_dim
        if x.shape[-1] == self.source_dim:
            # 普通投影：最后一维是source_dim
            return self.projection(x)
        elif x.shape[0] == self.source_dim:
            # embedding投影：第一维是source_dim（vocab_size）
            # 转置 → 投影 → 转置回来
            x_t = x.transpose(0, -1)  # [*, source_dim]
            projected_t = self.projection(x_t)  # [*, target_dim]
            projected = projected_t.transpose(0, -1)  # [target_dim, *]
            return projected
        else:
            # 维度不匹配，尝试截断或填充
            return self._truncate_or_pad(x)

    def _truncate_or_pad(self, x: torch.Tensor) -> torch.Tensor:
        """截断或填充第一维（用于大词表embedding）"""
        if x.shape[0] > self.source_dim:
            # 源比目标大，截断
            return x[:self.source_dim]
        elif x.shape[0] < self.source_dim:
            # 源比目标小，零填充
            pad_size = self.source_dim - x.shape[0]
            return torch.nn.functional.pad(x, (0, 0, 0, pad_size))
        else:
            return x

    def freeze_projection(self):
        """冻结投影层参数（加载第三方权重时先用这个，训练后再放开）"""
        for param in self.parameters():
            param.requires_grad = False

    def unfreeze_projection(self):
        """放开投影层参数（微调阶段用）"""
        for param in self.parameters():
            param.requires_grad = True

    def extra_repr(self) -> str:
        return (
            f"source_dim={self.source_dim}, "
            f"target_dim={self.target_dim}, "
            f"needs_projection={self.needs_projection}"
        )


class WeightMigrationProjector:
    """
    权重迁移投影器 — 批量处理多个参数的维度对齐

    用法：
        projector = WeightMigrationProjector(
            source_model=source_state_dict,
            target_model=target_model,
            mapping_config=qwen_mapping_config,
        )
        projected_state_dict = projector.project()
        target_model.load_state_dict(projected_state_dict, strict=False)
    """

    def __init__(
        self,
        source_state_dict: dict,
        target_model: nn.Module,
        mapping_config: dict,
        device: Optional[torch.device] = None,
    ):
        self.source_state_dict = source_state_dict
        self.target_model = target_model
        self.mapping_config = mapping_config
        self.device = device or torch.device("cpu")

        # 目标模型的参数名和形状
        self.target_shapes = {
            name: param.shape for name, param in target_model.named_parameters()
        }

        # 投影层缓存
        self.projection_layers: dict[Tuple[int, int], CrossArchitectureProjection] = {}

    def _get_projection(
        self, source_dim: int, target_dim: int
    ) -> CrossArchitectureProjection:
        """获取或创建投影层（缓存，避免重复创建）"""
        key = (source_dim, target_dim)
        if key not in self.projection_layers:
            self.projection_layers[key] = CrossArchitectureProjection(
                source_dim=source_dim,
                target_dim=target_dim,
            ).to(self.device)
        return self.projection_layers[key]

    def project_parameter(
        self, source_param_name: str, source_param: torch.Tensor, target_param_name: str
    ) -> Optional[torch.Tensor]:
        """
        投影单个参数：把源参数对齐到目标参数的形状

        返回：投影后的参数，或者 None（不匹配/不需要投影）
        """
        # 目标参数不存在
        if target_param_name not in self.target_shapes:
            return None

        source_shape = source_param.shape
        target_shape = self.target_shapes[target_param_name]

        # 形状完全一样，直接返回
        if source_shape == target_shape:
            return source_param

        # 形状不一样，需要投影
        # 只处理2维矩阵（权重矩阵），偏置和1维向量不处理
        if len(source_shape) != 2 or len(target_shape) != 2:
            print(f"  [警告] 非2维参数不支持投影: {source_param_name} {source_shape} → {target_param_name} {target_shape}")
            return None

        source_out, source_in = source_shape
        target_out, target_in = target_shape

        # 输入维度一样，输出维度不一样（比如d_model变了，但是attention_head_dim没变）
        if source_in == target_in:
            proj = self._get_projection(source_out, target_out)
            projected = proj(source_param.T).T  # [out, in] → [in, out] → [out, in]
            return projected

        # 输出维度一样，输入维度不一样
        elif source_out == target_out:
            proj = self._get_projection(source_in, target_in)
            projected = proj(source_param)
            return projected

        # 两个维度都不一样：做两次投影
        # 先投影输入维度，再投影输出维度
        else:
            # 第一次：投影输入维度 [source_out, source_in] → [source_out, target_in]
            proj_in = self._get_projection(source_in, target_in)
            temp = proj_in(source_param)  # [source_out, target_in]

            # 第二次：投影输出维度 [source_out, target_in] → [target_out, target_in]
            proj_out = self._get_projection(source_out, target_out)
            projected = proj_out(temp.T).T  # [source_out, target_in] → [target_in, source_out] → [target_in, target_out] → [target_out, target_in]

            print(f"  [信息] 两个维度都不一样，双投影: {source_param_name} {source_shape} → {target_param_name} {target_shape}")
            return projected

    def project_all(self) -> dict:
        """
        批量投影所有参数

        返回：投影后的state_dict，可以直接加载到目标模型
        """
        result = {}
        mapping = self.mapping_config.get("parameter_mapping", {})

        matched_count = 0
        projected_count = 0
        skipped_count = 0

        for source_name, source_param in self.source_state_dict.items():
            # 尝试匹配映射规则
            target_name = None

            # 直接匹配
            if source_name in mapping:
                target_name = mapping[source_name]

            # 带{i}的层映射（layers.{i}）
            else:
                for src_pattern, tgt_pattern in mapping.items():
                    if "{i}" not in src_pattern:
                        continue
                    # 尝试匹配层号
                    parts = source_name.split(".")
                    for i, part in enumerate(parts):
                        if part.isdigit():
                            src_pat = src_pattern.replace("{i}", part)
                            tgt_pat = tgt_pattern.replace("{i}", part)
                            if source_name == src_pat:
                                target_name = tgt_pat
                                break
                    if target_name:
                        break

            if target_name is None:
                skipped_count += 1
                continue

            # 投影参数
            projected = self.project_parameter(source_name, source_param, target_name)
            if projected is not None:
                result[target_name] = projected
                matched_count += 1
                if projected.shape != source_param.shape:
                    projected_count += 1

        print(f"权重迁移统计：")
        print(f"  匹配成功：{matched_count} 个参数")
        print(f"  其中投影对齐：{projected_count} 个参数")
        print(f"  跳过：{skipped_count} 个参数")

        return result

    def load_projection_weights(self, model):
        """
        把投影层的参数也加到模型里（保存checkpoint时需要）

        [2026-10-04] 实现原 TODO：把缓存投影层注册为目标模型的 submodule，
        使其参数纳入 model.state_dict()，从而能被 checkpoint 保存与加载。
        命名规范 `_cross_arch_proj_{source}_{target}`，避免与业务参数冲突。
        """
        # 先移除模型上已注册的同名旧投影层，避免重复注册/残留
        existing = getattr(model, "_proj_modules", None) or {}
        for attr_name in list(existing.keys()):
            if hasattr(model, attr_name):
                delattr(model, attr_name)
        registered = {}
        for key, proj in self.projection_layers.items():
            attr_name = f"_cross_arch_proj_{key[0]}_{key[1]}"
            setattr(model, attr_name, proj)  # nn.Module.__setattr__ 自动入 _modules
            registered[attr_name] = {"source_dim": key[0], "target_dim": key[1]}
        model._proj_modules = registered
        return registered
