# -*- coding: utf-8 -*-
"""
多层循环映射加载器 — 把第三方模型的多层权重，通过循环机制对接我们的标准层

解决问题：
    第三方模型很大（比如28层，1536维）
    我们的模型很小（比如6层，896维）
    直接加载形状不匹配

解决方法：
    1. 把第三方模型的每一层权重，都投影到我们的维度
    2. 然后把这些投影后的层，按顺序分配到我们的循环次数上
    3. 比如：第三方28层 → 我们6层循环4次=24个虚拟层位置
    4. 每个虚拟层位置，对应第三方模型的一层
    5. 这样我们的模型在每一次循环的时候，用的是第三方模型不同层的权重

核心思想：
    拿时间换空间！
    参数量不变、显存不变
    但是能利用第三方模型的全部知识

创建时间：2026-09-17
关联事故：P310 第三方权重对齐与语言模型树缺失事故
"""
from __future__ import annotations

import logging
import re

import torch
import torch.nn as nn
from typing import Optional, Dict, List, Tuple

from .cross_architecture_projection import CrossArchitectureProjection

logger = logging.getLogger(__name__)


class MultiLayerLoopMapper:
    """
    多层循环映射器

    把第三方模型的多层权重，按层顺序映射到我们的循环层位置上

    用法：
        mapper = MultiLayerLoopMapper(
            source_num_layers=28,      # 第三方模型层数
            target_num_layers=6,       # 我们的实际层数
            num_loops=4,               # 循环次数
        )
        layer_mapping = mapper.get_layer_mapping()
        # 结果：{0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5,  # 第1次循环，用0-5层
        #        0: 6, 1: 7, 2: 8, 3: 9, 4: 10, 5: 11, # 第2次循环，用6-11层
        #        ...}
    """

    def __init__(
        self,
        source_num_layers: int,
        target_num_layers: int,
        num_loops: int,
        mapping_strategy: str = "sequential",
    ):
        """
        Args:
            source_num_layers: 第三方模型的层数
            target_num_layers: 我们的实际层数
            num_loops: 循环次数
            mapping_strategy: 映射策略
                - sequential: 顺序映射（前N层用前N层，后N层用后N层）
                - uniform: 均匀采样（从第三方模型均匀采样）
                - random: 随机采样
        """
        self.source_num_layers = source_num_layers
        self.target_num_layers = target_num_layers
        self.num_loops = num_loops
        self.mapping_strategy = mapping_strategy

        # 计算总虚拟层数 = 实际层数 × 循环次数
        self.total_virtual_layers = target_num_layers * num_loops

    def get_layer_mapping(self) -> Dict[Tuple[int, int], int]:
        """
        获取层映射表

        Returns:
            字典：{(loop_idx, target_layer_idx): source_layer_idx}
            比如：{(0, 0): 0, (0, 1): 1, ..., (1, 0): 6, (1, 1): 7, ...}
        """
        mapping = {}

        if self.mapping_strategy == "sequential":
            # 顺序映射：把第三方模型的层，按顺序分配到我们的虚拟层位置上
            # 如果第三方层数 >= 虚拟层数，就按顺序取前N层
            # 如果第三方层数 < 虚拟层数，就循环使用

            virtual_layer = 0
            for loop_idx in range(self.num_loops):
                for target_idx in range(self.target_num_layers):
                    source_idx = virtual_layer % self.source_num_layers
                    mapping[(loop_idx, target_idx)] = source_idx
                    virtual_layer += 1

        elif self.mapping_strategy == "uniform":
            # 均匀采样：从第三方模型均匀采样N层
            for loop_idx in range(self.num_loops):
                for target_idx in range(self.target_num_layers):
                    # 计算当前虚拟层位置
                    virtual_layer = loop_idx * self.target_num_layers + target_idx
                    # 均匀映射到第三方层
                    source_idx = int(virtual_layer * self.source_num_layers / self.total_virtual_layers)
                    source_idx = min(source_idx, self.source_num_layers - 1)
                    mapping[(loop_idx, target_idx)] = source_idx

        else:
            raise ValueError(f"Unknown mapping_strategy: {self.mapping_strategy}")

        return mapping

    def get_info(self) -> Dict:
        """获取映射信息"""
        return {
            "source_num_layers": self.source_num_layers,
            "target_num_layers": self.target_num_layers,
            "num_loops": self.num_loops,
            "total_virtual_layers": self.total_virtual_layers,
            "mapping_strategy": self.mapping_strategy,
            "source_utilization": min(1.0, self.total_virtual_layers / self.source_num_layers),
        }


class LoopWeightInjector:
    """
    循环权重注入器

    把第三方模型的多层权重，通过循环机制注入到我们的模型里

    工作流程：
        1. 加载第三方模型的所有层权重
        2. 用MultiLayerLoopMapper确定层映射
        3. 对每一层的每一个参数，用CrossArchitectureProjection做维度投影
        4. 把投影后的权重，存储到循环层的缓存里
        5. 模型在每一次循环的时候，从缓存里取对应层的权重

    注意：
        这个注入器不是直接修改模型参数，
        而是在循环前向传播的时候，临时替换层的权重
        这样可以做到：
        - 参数量不变（还是我们自己的参数量）
        - 但是每一次循环用的是第三方模型不同层的权重
    """

    def __init__(
        self,
        source_state_dict: Optional[Dict[str, torch.Tensor]],
        target_model: nn.Module,
        source_num_layers: int,
        target_num_layers: int,
        num_loops: int,
        device: Optional[torch.device] = None,
        mmap_reader: Optional[object] = None,
        second_pass_enabled: bool = True,
    ):
        """[P422] mmap_reader 分支：source_state_dict 可为 None，
        权重按层从 mmap 读取器实时反量化（不预缓存，内存峰值=单层）

        [P843] second_pass_enabled: 二次投影开关（kill switch）
            True=启用 1D 截断/零填充 + 2D top-left 子矩阵截断（治本——253 跳过→投影）
            False=回退旧行为（非2D return None，2D 用随机 Linear）——一行回退
        """
        self.source_state_dict = source_state_dict or {}
        self.target_model = target_model
        self.source_num_layers = source_num_layers
        self.target_num_layers = target_num_layers
        self.num_loops = num_loops
        self.device = device or torch.device("cpu")
        self.mmap_reader = mmap_reader  # [P422] 页级按需读取器（可选）
        self.second_pass_enabled = second_pass_enabled  # [P843] kill switch

        # 层映射器
        self.layer_mapper = MultiLayerLoopMapper(
            source_num_layers=source_num_layers,
            target_num_layers=target_num_layers,
            num_loops=num_loops,
        )

        # 层映射表
        self.layer_mapping = self.layer_mapper.get_layer_mapping()

        # 投影层缓存：{(source_dim, target_dim): proj_layer}
        self.projection_layers: Dict[Tuple[int, int], CrossArchitectureProjection] = {}

        # 循环权重缓存：{(loop_idx, layer_idx, param_name): projected_param}
        self.loop_weight_cache: Dict[Tuple[int, int, str], torch.Tensor] = {}

        # 目标模型的参数形状
        self.target_shapes = {
            name: param.shape for name, param in target_model.named_parameters()
        }

        logger.info(
            f"LoopWeightInjector初始化: "
            f"第三方{source_num_layers}层 → 我们{target_num_layers}层×{num_loops}次循环"
        )

    def _get_projection(self, source_dim: int, target_dim: int) -> CrossArchitectureProjection:
        """获取或创建投影层"""
        key = (source_dim, target_dim)
        if key not in self.projection_layers:
            self.projection_layers[key] = CrossArchitectureProjection(
                source_dim=source_dim,
                target_dim=target_dim,
            ).to(self.device)
        return self.projection_layers[key]

    def _truncate_pad_2d(
        self,
        source_param: torch.Tensor,
        target_shape: torch.Size,
    ) -> torch.Tensor:
        """[P843] 2D 截断/零填充适配——top-left 子矩阵策略

        替代旧随机 nn.Linear 投影（旧法=源权重×随机矩阵=信息全毁）。
        新法：取源权重左上 min(s,t)×min(s,t) 子矩阵，目标更大则零填充。
        这保留了源权重最显著的子空间（前列=先学的特征方向），
        是模型 surgery 的标准做法（与 shape_diff:139 剔除先例一致——不硬凑）。
        """
        s_out, s_in = source_param.shape
        t_out, t_in = target_shape

        # 行维截断/填充
        if s_out >= t_out:
            row_part = source_param[:t_out, :]  # 截断
        else:
            # 行填充：[s_out, s_in] → [t_out, s_in]，下半零填
            row_part = torch.zeros(t_out, s_in,
                                   dtype=source_param.dtype, device=source_param.device)
            row_part[:s_out, :] = source_param

        # 列维截断/填充
        if s_in >= t_in:
            result = row_part[:, :t_in]  # 截断
        else:
            # 列填充：[t_out, s_in] → [t_out, t_in]，右半零填
            result = torch.zeros(t_out, t_in,
                                 dtype=source_param.dtype, device=source_param.device)
            result[:, :s_in] = row_part

        return result

    def _truncate_pad_1d(
        self,
        source_param: torch.Tensor,
        target_shape: torch.Size,
    ) -> torch.Tensor:
        """[P843] 1D 截断/零填充适配——norms/biases 专用

        旧法：line 234 直接 return None（253 跳过主因）。
        新法：取前 min(s,t) 元素，目标更长则零填充。
        对 RMSNorm.weight 而言，前 N 个元素对应前 N 个隐藏维的缩放——
        截断到目标维度是合理的（与 2D top-left 策略一致）。
        """
        s_len = source_param.shape[0]
        t_len = target_shape[0]

        if s_len >= t_len:
            return source_param[:t_len].clone()
        else:
            result = torch.zeros(t_len,
                                 dtype=source_param.dtype, device=source_param.device)
            result[:s_len] = source_param
            return result

    def _project_param(
        self,
        source_param: torch.Tensor,
        target_shape: torch.Size,
    ) -> Optional[torch.Tensor]:
        """
        投影单个参数

        [P843] 二次投影修复：
          - 2D 矩阵：top-left 截断/零填充（替代旧随机 Linear 投影）
          - 1D 向量（norm/bias）：截断/零填充（旧法 return None=253 跳过主因）
          - 3D+：如实 return None（不硬凑——shape_diff:139 先例）

        Returns:
            投影后的参数，或者None（不支持投影）
        """
        source_shape = source_param.shape

        # [P524-修复] 统一设备：source_state_dict 来自标准模型（cpu），
        # target 模型在 xpu/gpu——不迁移直接进 proj 矩阵乘 →
        # "Expected all tensors to be on the same device, mat2 on cpu vs xpu:0"
        # → 接线失败回退硬对齐（丢 18 层知识）。入口统一迁移，全程同设备。
        if source_param.device != self.device:
            source_param = source_param.to(self.device)

        # 形状一样，直接返回
        if source_shape == target_shape:
            return source_param

        # [P843] kill switch：二次投影关闭 → 回退旧行为（非2D return None）
        if not self.second_pass_enabled:
            if len(source_shape) != 2 or len(target_shape) != 2:
                return None

        # ---- [P843] 二次投影分支 ----

        # 2D 权重矩阵：top-left 截断/零填充
        if len(source_shape) == 2 and len(target_shape) == 2:
            return self._truncate_pad_2d(source_param, target_shape)

        # 1D 向量（RMSNorm.weight / bias）：截断/零填充
        if len(source_shape) == 1 and len(target_shape) == 1:
            return self._truncate_pad_1d(source_param, target_shape)

        # 3D+ 或维度数不匹配：如实不投影（shape_diff:139 先例）
        return None

    def inject_weights(self) -> Dict:
        """
        执行权重注入（source 键驱动，兼容现代/旧式层命名）

        现代 gguf_to_state_dict 命名: layers.core_encoder.{i}.fha._inner.W_Q.weight
        旧式命名:                   layers.{i}.W_Q.weight

        Returns:
            注入统计信息
        """
        stats = {
            "total_source_params": len(self.source_state_dict),
            "matched_params": 0,
            "projected_params": 0,
            "skipped_params": 0,
            "loop_layers": self.num_loops * self.target_num_layers,
            # [P843] 详细分类统计
            "proj_2d_truncate": 0,
            "proj_1d_truncate": 0,
            "skip_1d_old_behavior": 0,
            "skip_3d_or_mismatch": 0,
            "skip_no_target": 0,
            "skip_unmapped_layer": 0,
            "skip_unparseable": 0,
            "second_pass_enabled": self.second_pass_enabled,
        }

        # [P422] mmap 分支：权重按层实时读取（不预缓存，内存峰值=单层 float32），
        # 层映射关系照常建立，get_loop_layer_weights 时按需反量化
        if self.mmap_reader is not None:
            stats["mmap_mode"] = True
            stats["dequantized_on_demand"] = 0
            logger.info(
                "[P422] mmap 页级模式：%d 源层 → %d 层×%d 循环实时按需读取（不预缓存）",
                self.source_num_layers, self.target_num_layers, self.num_loops,
            )
            return stats

        # 反向层映射：(source_layer_idx) -> (loop_idx, target_layer_idx)
        rev = {}
        for (loop_idx, target_layer_idx), source_layer_idx in self.layer_mapping.items():
            rev.setdefault(source_layer_idx, []).append((loop_idx, target_layer_idx))

        def _split_source_name(sname: str) -> tuple:
            """返回 (source_layer_idx, param_suffix)；无法识别层索引返回 None

            兼容三种命名：
              1. layers.core_encoder.{i}.fha._inner.W_Q.weight   （gguf 现代，attn 带 fha 段）
              2. layers.core_encoder.{i}.norm1.weight            （gguf 现代，norm/ffn 无 fha 段）
              3. layers.{i}.W_Q.weight                           （旧式）
            """
            m = re.match(r"^layers\.core_encoder\.(\d+)\.fha\._inner\.(.*)$", sname)
            if m:
                return int(m.group(1)), m.group(2)
            m = re.match(r"^layers\.core_encoder\.(\d+)\.(.*)$", sname)
            if m:
                return int(m.group(1)), m.group(2)
            m = re.match(r"^layers\.(\d+)\.(.*)$", sname)
            if m:
                return int(m.group(1)), m.group(2)
            return None

        for source_name, source_param in self.source_state_dict.items():
            sp = _split_source_name(source_name)
            if sp is None:
                stats["skipped_params"] += 1
                stats["skip_unparseable"] += 1
                continue
            source_layer_idx, param_suffix = sp
            if source_layer_idx not in rev:
                stats["skipped_params"] += 1
                stats["skip_unmapped_layer"] += 1
                continue
            for loop_idx, target_layer_idx in rev[source_layer_idx]:
                target_name = f"layers.{target_layer_idx}.{param_suffix}"
                target_shape = self.target_shapes.get(target_name)
                if target_shape is None:
                    # [P422 阶段C] FFN 键名别名兜底：学生（FourHeadLanguageModel）
                    # 真实 FFN 键是 up_proj/down_proj；旧加载器（gguf_to_state_dict）
                    # 输出 ff1/ff2（SelfAssemblingModel 命名）——别名映射后仍注入
                    alt = (param_suffix.replace("ff1.", "up_proj.")
                                        .replace("ff2.", "down_proj."))
                    if alt != param_suffix:
                        target_name = f"layers.{target_layer_idx}.{alt}"
                        target_shape = self.target_shapes.get(target_name)
                if target_shape is None:
                    stats["skip_no_target"] += 1
                    continue
                projected = self._project_param(source_param, target_shape)
                if projected is not None:
                    if source_param.shape == target_shape:
                        stats["matched_params"] += 1
                    else:
                        stats["projected_params"] += 1
                        # [P843] 细分投影类型
                        if len(source_param.shape) == 2:
                            stats["proj_2d_truncate"] += 1
                        elif len(source_param.shape) == 1:
                            stats["proj_1d_truncate"] += 1
                    self.loop_weight_cache[(loop_idx, target_layer_idx, target_name)] = projected
                else:
                    stats["skipped_params"] += 1
                    # [P843] 细分跳过原因
                    if not self.second_pass_enabled and len(source_param.shape) != 2:
                        stats["skip_1d_old_behavior"] += 1
                    else:
                        stats["skip_3d_or_mismatch"] += 1

        logger.info(
            f"循环权重注入完成: "
            f"匹配={stats['matched_params']}, "
            f"投影={stats['projected_params']}, "
            f"跳过={stats['skipped_params']}"
        )

        return stats

    def get_loop_layer_weights(
        self,
        loop_idx: int,
        layer_idx: int,
    ) -> Dict[str, torch.Tensor]:
        """
        获取指定循环、指定层的权重

        在模型前向传播的时候，每一次循环都调用这个函数，
        临时替换层的权重

        [P422] mmap 分支：从 mmap 读取器按需反量化该源层（用完即散，
        不驻留），只 touch 对应层页——mapped 推理每轮循环只调入当前层

        Returns:
            权重字典：{param_name: weight}
        """
        if self.mmap_reader is not None:
            # 层映射反查：当前 (loop, target_layer) 对应的源层
            source_layer_idx = None
            for (l_idx, lyr_idx), src_idx in self.layer_mapping.items():
                if l_idx == loop_idx and lyr_idx == layer_idx:
                    source_layer_idx = src_idx
                    break
            if source_layer_idx is None:
                return {}
            src = self.mmap_reader.layer_weights(source_layer_idx)
            weights = {}
            target_shape_map = self.target_shapes
            for suffix, wten in src.items():
                target_name = f"layers.{layer_idx}.{suffix}"
                tshape = target_shape_map.get(target_name)
                if tshape is None:
                    # [P422 阶段C] 同完整分支：ff1/ff2 → up_proj/down_proj 别名兜底
                    alt = (suffix.replace("ff1.", "up_proj.")
                                  .replace("ff2.", "down_proj."))
                    if alt != suffix:
                        target_name = f"layers.{layer_idx}.{alt}"
                        tshape = target_shape_map.get(target_name)
                if tshape is None:
                    continue
                wten = wten.to(self.device) if wten.device != self.device else wten
                projected = self._project_param(wten, tshape)
                if projected is not None:
                    weights[suffix] = projected
            return weights

        weights = {}
        for (l_idx, lyr_idx, param_name), weight in self.loop_weight_cache.items():
            if l_idx == loop_idx and lyr_idx == layer_idx:
                # 去掉层前缀，只保留参数名。兼容两种命名：
                #   gguf_to_state_dict 现代命名: layers.core_encoder.{i}.fha._inner.W_Q.weight
                #   旧式命名:                layers.{i}.W_Q.weight
                param_suffix = param_name
                for _prefix in (f"layers.core_encoder.{layer_idx}.fha._inner.",
                                f"layers.{layer_idx}."):
                    if param_suffix.startswith(_prefix):
                        param_suffix = param_suffix[len(_prefix):]
                        break
                weights[param_suffix] = weight
        return weights

    def get_info(self) -> Dict:
        """获取注入器信息"""
        return {
            **self.layer_mapper.get_info(),
            "cached_weights": len(self.loop_weight_cache),
            "projection_layers": len(self.projection_layers),
        }
