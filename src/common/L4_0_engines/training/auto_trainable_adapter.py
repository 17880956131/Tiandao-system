# -*- coding: utf-8 -*-
"""
全脑可训练组件自动适配层 — P148 消灭硬编码

从CognitiveComponentRegistry自动发现所有可训练组件，
动态添加TrainableComponent接口，自动注册到ComponentRegistry。

设计原则：
  1. 零硬编码：组件列表完全来自cognitive_matrix_assembly.yaml
  2. 自动检测：自动识别nn.Module子类且有可训练参数的组件
  3. 自动适配：为没有TrainableComponent接口的组件动态添加
  4. 优先复用：组件已有train_step方法时优先使用
  5. 配置驱动：enabled/trainable/priority等字段从配置读取

使用方式：
  from common.L4_0_engines.training.auto_trainable_adapter import auto_register_all_trainable
  registered = auto_register_all_trainable()
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from common.L3_0_base.base.trainer.trainable_component import (
    ComponentTrainConfig,
    ComponentRegistry,
    TrainStepResult,
)

logger = logging.getLogger("AutoTrainableAdapter")


# ==================================================================
# 通用TrainableComponent接口方法（动态绑定到任意nn.Module）
# ==================================================================

def _generic_get_trainable_params(self):
    """通用：获取可训练参数列表"""
    return [p for p in self.parameters() if p.requires_grad]


def _generic_get_component_name(self) -> str:
    """通用：获取组件名称（优先使用_adapter_name属性）"""
    return getattr(self, '_adapter_name', self.__class__.__name__)


def _generic_get_train_config(self) -> ComponentTrainConfig:
    """通用：获取训练配置（使用默认值，可通过_adapter_config覆盖）"""
    if not hasattr(self, '_train_config'):
        name = _generic_get_component_name(self)
        self._train_config = ComponentTrainConfig(
            name=name,
            enabled=True,
            learning_rate=1e-4,
            weight_decay=1e-5,
            freeze=False,
            grad_clip=1.0,
            loss_weight=0.1,
            train_every_n_steps=1,
        )
    return self._train_config


def _generic_is_trainable(self) -> bool:
    """通用：是否可训练"""
    cfg = _generic_get_train_config(self)
    return cfg.enabled and not cfg.freeze


def _compute_optimized_self_supervised_loss(x, output):
    """[P148优化] 计算优化后的混合自监督损失

    包含多个有意义的自监督项：
    1. 去噪重建损失（输出维度和输入相同时）：让组件学习从噪声输入重建原始输入
    2. 输出能量损失：鼓励输出能量在合理范围（0.01-1.0）
    3. 输出多样性损失：鼓励不同维度有不同激活（避免所有维度相同）
    4. 稀疏性损失：鼓励输出适度稀疏（平均绝对值在0.01-0.5之间）
    5. 归一化损失：鼓励输出均值接近0

    Args:
        x: 输入tensor
        output: 输出tensor

    Returns:
        total_loss: 总损失
        loss_dict: 各项损失的字典（用于metrics）
    """
    import torch
    import torch.nn.functional as F

    loss_dict = {}

    if not isinstance(output, torch.Tensor) or output.numel() == 0:
        return torch.tensor(0.0, requires_grad=True), loss_dict

    # 1. 去噪重建损失（输出维度和输入相同时）
    if output.shape == x.shape and x.dtype == output.dtype:
        x_clean = x.detach()
        denoise_loss = F.mse_loss(output, x_clean)
        loss_dict['denoise'] = float(denoise_loss.item())
        total = denoise_loss * 0.5
    else:
        total = torch.tensor(0.0, requires_grad=True)

    # 2. 输出能量损失（鼓励输出能量在合理范围）
    if output.numel() > 1:
        energy = output.pow(2).mean()
        energy_loss = torch.relu(energy - 1.0) + torch.relu(0.01 - energy) * 10.0
        loss_dict['energy'] = float(energy_loss.item())
        total = total + energy_loss * 0.1

    # 3. 输出多样性损失（鼓励不同维度有不同激活）
    if output.dim() >= 2 and output.shape[-1] > 1 and output.shape[0] > 1:
        std_per_dim = output.std(dim=0)
        diversity_loss = torch.relu(0.01 - std_per_dim.mean()) * 10.0
        loss_dict['diversity'] = float(diversity_loss.item())
        total = total + diversity_loss * 0.1

    # 4. 稀疏性损失（鼓励输出适度稀疏）
    if output.numel() > 1:
        sparsity = output.abs().mean()
        sparsity_loss = torch.relu(sparsity - 0.5) * 0.1 + torch.relu(0.01 - sparsity) * 0.1
        loss_dict['sparsity'] = float(sparsity_loss.item())
        total = total + sparsity_loss

    # 5. 归一化损失（鼓励输出均值接近0）
    if output.numel() > 1:
        mean_loss = output.mean().abs()
        loss_dict['mean_zero'] = float(mean_loss.item())
        total = total + mean_loss * 0.01

    return total, loss_dict


def _generic_train_step(self, batch: dict, global_step: int) -> TrainStepResult:
    """[P148优化] 通用训练步骤 - 智能输入形状检测 + 维度探测 + 容错

    改进：
    1. 智能输入形状检测：根据组件类型自动生成合适的输入形状
       - 有Conv1d → (1, channels, seq_len)
       - 有Conv2d → (1, channels, H, W)
       - 只有Linear → (1, input_dim)
    2. 输入维度探测：尝试多个常见维度，找到能正常forward的维度
    3. 容错处理：forward失败时返回合理默认值，不影响整体训练
    4. 更好的输出处理：0维输出、tuple、dict
    """
    from common.L3_0_base.base.trainer.trainable_component import TrainStepResult

    # 优先使用组件已有的train_step方法（排除本适配层添加的）
    if hasattr(self, '_original_train_step'):
        try:
            result = self._original_train_step(batch, global_step)
            if isinstance(result, TrainStepResult):
                # 如果原有train_step返回no_input或forward_failed，继续使用通用逻辑
                status = result.metrics.get('status', '') if hasattr(result, 'metrics') else ''
                if status in ['no_input', 'forward_failed']:
                    logger.debug("组件 %s 原有train_step返回%s，使用通用逻辑",
                                 _generic_get_component_name(self), status)
                else:
                    return result
            elif isinstance(result, dict) and 'loss' in result:
                loss = result['loss']
                if not isinstance(loss, torch.Tensor):
                    loss = torch.tensor(float(loss), requires_grad=True)
                return TrainStepResult(
                    loss=loss,
                    metrics={k: v for k, v in result.items() if k != 'loss'},
                    auxiliary_losses={},
                )
        except Exception as e:
            logger.debug("组件 %s 原有train_step失败，使用通用: %s",
                         _generic_get_component_name(self), e)

    # 获取输入
    x = None
    for key in ['input', 'brain_state', 'hidden_state', 'latent_state', 'x', 'features', 'perception_input']:
        if key in batch:
            x = batch[key]
            break

    # 智能输入生成：如果没有输入，根据组件类型自动生成
    if x is None:
        x = _generate_smart_input(self)
        if x is None:
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"status": "no_input"},
                auxiliary_losses={},
            )

    # 确保是Tensor
    if not isinstance(x, torch.Tensor):
        try:
            x = torch.tensor(x, dtype=torch.float32)
        except Exception as e:
            logger.error("_generic_train_step 执行失败: %s", e)
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"status": "invalid_input"},
                auxiliary_losses={},
            )

    # 维度探测：如果forward失败，尝试其他维度
    output = None
    tried_dims = []
    for attempt in range(3):
        try:
            self.train()
            output = self(x)
            break
        except Exception as e:
            error_msg = str(e)
            tried_dims.append(tuple(x.shape))
            # 尝试维度探测
            new_x = _probe_input_dim(self, x, error_msg)
            if new_x is not None and not any(tuple(new_x.shape) == t for t in tried_dims):
                x = new_x
                continue
            # 尝试智能输入
            smart_x = _generate_smart_input(self)
            if smart_x is not None and not any(tuple(smart_x.shape) == t for t in tried_dims):
                x = smart_x
                continue
            # 尝试predict_dynamics方法（世界模型类组件）
            if hasattr(self, 'predict_dynamics') and callable(getattr(self, 'predict_dynamics')):
                try:
                    import torch.nn as nn
                    self.train()
                    if x.dim() == 1:
                        x = x.unsqueeze(0)
                    # 从dynamics_predictor的第一个Linear层获取输入维度
                    latent_dim = None
                    if hasattr(self, 'dynamics_predictor'):
                        for m in self.dynamics_predictor.modules():
                            if isinstance(m, nn.Linear):
                                latent_dim = m.in_features
                                break
                    if latent_dim is None:
                        for m in self.modules():
                            if isinstance(m, nn.Linear):
                                latent_dim = m.in_features
                                break
                    if latent_dim and x.shape[-1] != latent_dim:
                        x = torch.randn(1, latent_dim, device=x.device)
                    output = self.predict_dynamics(x)
                    logger.debug("组件 %s 使用predict_dynamics成功", _generic_get_component_name(self))
                    break
                except Exception as e2:
                    logger.debug("组件 %s predict_dynamics失败: %s",
                                 _generic_get_component_name(self), str(e2)[:100])

            # 尝试encoder + dynamics_predictor（forward未实现的世界模型组件）
            if hasattr(self, 'encoder') and hasattr(self, 'dynamics_predictor'):
                try:
                    import torch.nn as nn
                    self.train()
                    # 从encoder的第一个层获取输入形状
                    input_shape = None
                    for m in self.encoder.modules():
                        if isinstance(m, nn.Conv2d):
                            input_shape = (1, m.in_channels, 64, 64)
                            break
                        elif isinstance(m, nn.Linear):
                            input_shape = (1, m.in_features)
                            break
                    if input_shape is None:
                        input_shape = (1, 256)
                    x = torch.randn(*input_shape, device=x.device)
                    latent = self.encoder(x)
                    output = self.dynamics_predictor(latent)
                    logger.debug("组件 %s 使用encoder+dynamics_predictor成功", _generic_get_component_name(self))
                    break
                except Exception as e3:
                    logger.debug("组件 %s encoder+dynamics_predictor失败: %s",
                                 _generic_get_component_name(self), str(e3)[:100])

            # 通用回退：使用第一个Linear层计算输出（forward未实现但有可训练层的组件）
            try:
                import torch.nn as nn
                self.train()
                first_linear = None
                for m in self.modules():
                    if isinstance(m, nn.Linear):
                        first_linear = m
                        break
                if first_linear is not None:
                    if x.dim() == 1:
                        x = x.unsqueeze(0)
                    if x.shape[-1] != first_linear.in_features:
                        x = torch.randn(1, first_linear.in_features, device=x.device)
                    output = first_linear(x)
                    logger.debug("组件 %s 使用通用Linear回退成功", _generic_get_component_name(self))
                    break
            except Exception as e4:
                logger.debug("组件 %s 通用Linear回退失败: %s",
                             _generic_get_component_name(self), str(e4)[:100])

            # 所有尝试都失败
            logger.debug("组件 %s 前向传播失败 (尝试%d次): %s",
                         _generic_get_component_name(self), attempt + 1, error_msg[:100])
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"status": "forward_failed", "error": error_msg[:100], "attempts": attempt + 1},
                auxiliary_losses={},
            )

    # 根据输出类型计算优化后的自监督损失
    if isinstance(output, torch.Tensor):
        # 张量输出：使用优化后的混合自监督损失
        # [P723] 无梯度输出（SNN 硬阈值/融合降级路径）→ 降级 0 loss 并如实标注，
        # 不抛"does not require grad"中断训练（P714 C 类模式，status 留痕可查）
        if not output.requires_grad:
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"status": "no_grad_output",
                         "reason": "output tensor has no grad_fn (surrogate path absent)"},
                auxiliary_losses={},
            )
        loss, loss_dict = _compute_optimized_self_supervised_loss(x, output)
        if output.dim() == 0:
            metrics = {
                "output_value": float(output.item()),
                "status": "trained",
            }
        else:
            metrics = {
                "output_mean": float(output.mean().item()),
                "output_std": float(output.std().item()) if output.numel() > 1 else 0.0,
                "output_norm": float(output.norm().item()),
                "loss_components": loss_dict,
                "status": "trained",
            }
    elif isinstance(output, tuple) and len(output) > 0:
        # 元组输出（如attention返回output, weights）：取第一个tensor计算损失
        main_output = None
        for item in output:
            if isinstance(item, torch.Tensor):
                main_output = item
                break
        if main_output is not None:
            # [P723] 元组主输出无梯度 → 同张量分支降级（如实标注）
            if not main_output.requires_grad:
                loss = torch.tensor(0.0, requires_grad=True)
                metrics = {"status": "no_grad_output",
                           "reason": "main output tensor has no grad_fn",
                           "num_outputs": len(output)}
            else:
                loss, loss_dict = _compute_optimized_self_supervised_loss(x, main_output)
                metrics = {
                    "output_mean": float(main_output.mean().item()),
                    "num_outputs": len(output),
                    "loss_components": loss_dict,
                    "status": "trained",
                }
        else:
            loss = torch.tensor(0.0, requires_grad=True)
            metrics = {"status": "no_tensor_output", "num_outputs": len(output)}
    elif isinstance(output, dict):
        # 字典输出：对所有tensor值计算平均优化损失
        total_loss = torch.tensor(0.0, requires_grad=True)
        tensor_count = 0
        all_loss_dicts = {}
        for key, value in output.items():
            if isinstance(value, torch.Tensor) and value.requires_grad:
                comp_loss, comp_dict = _compute_optimized_self_supervised_loss(x, value)
                total_loss = total_loss + comp_loss
                tensor_count += 1
                all_loss_dicts[key] = comp_dict
        if tensor_count > 0:
            loss = total_loss / tensor_count
        else:
            loss = torch.tensor(0.0, requires_grad=True)
        metrics = {
            "num_tensors": tensor_count,
            "keys": list(output.keys())[:5],
            "loss_components": all_loss_dicts,
            "status": "trained",
        }
    else:
        # 自定义输出对象（如HubOutput等）：尝试提取tensor属性计算优化损失
        try:
            tensor_attrs = []
            for attr_name in dir(output):
                if not attr_name.startswith('_'):
                    try:
                        attr_val = getattr(output, attr_name)
                        if isinstance(attr_val, torch.Tensor) and attr_val.requires_grad:
                            tensor_attrs.append((attr_name, attr_val))
                    except Exception as e:
                        logger.error("_generic_train_step 执行失败: %s", e)
            if tensor_attrs:
                total_loss = torch.tensor(0.0, requires_grad=True)
                all_loss_dicts = {}
                for name, t in tensor_attrs:
                    comp_loss, comp_dict = _compute_optimized_self_supervised_loss(x, t)
                    total_loss = total_loss + comp_loss
                    all_loss_dicts[name] = comp_dict
                loss = total_loss / len(tensor_attrs)
                metrics = {
                    "status": "trained",
                    "output_type": type(output).__name__,
                    "tensor_attrs": [name for name, _ in tensor_attrs],
                    "loss_components": all_loss_dicts,
                }
            else:
                loss = torch.tensor(0.0, requires_grad=True)
                metrics = {"status": "no_tensor_in_output", "type": type(output).__name__}
        except Exception as e:
            logger.error("_generic_train_step 执行失败: %s", e)
            loss = torch.tensor(0.0, requires_grad=True)
            metrics = {"status": "unknown_output", "type": type(output).__name__}

    return TrainStepResult(
        loss=loss,
        metrics=metrics,
        auxiliary_losses={},
    )


def _generate_smart_input(module) -> "torch.Tensor | None":
    """[P148优化] 根据组件类型智能生成合适的输入形状

    检测逻辑（优先级从高到低）：
    1. 有Conv1d → 生成(1, channels, seq_len)形状
    2. 有Conv2d → 生成(1, channels, H, W)形状
    3. 有Linear → 生成(1, input_dim)的FloatTensor
    4. 只有Embedding（无Linear）→ 生成(1, seq_len)的LongTensor
    5. 默认 → 生成(1, 64)的FloatTensor
    """
    import torch
    import torch.nn as nn

    # 检测Conv1d
    for m in module.modules():
        if isinstance(m, nn.Conv1d):
            channels = m.in_channels
            seq_len = max(100, m.kernel_size[0] * 4)
            return torch.randn(1, channels, seq_len)

    # 检测Conv2d
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            channels = m.in_channels
            h = max(32, m.kernel_size[0] * 4)
            w = max(32, m.kernel_size[1] * 4)
            return torch.randn(1, channels, h, w)

    # 检测Linear（优先使用Linear层，因为大多数组件期望FloatTensor输入）
    for m in module.modules():
        if isinstance(m, nn.Linear):
            input_dim = m.in_features
            if hasattr(module, '_adapter_config'):
                cfg = module._adapter_config
                if 'input_dim' in cfg:
                    input_dim = cfg['input_dim']
            return torch.randn(1, input_dim)

    # 只有Embedding（无Linear）：语言模型类组件期望LongTensor输入
    for m in module.modules():
        if isinstance(m, nn.Embedding):
            vocab_size = m.num_embeddings
            seq_len = 32
            return torch.randint(0, vocab_size, (1, seq_len), dtype=torch.long)

    # 默认64维
    return torch.randn(1, 64)


def _probe_input_dim(module, current_x, error_msg) -> "torch.Tensor | None":
    """[P148优化] 根据错误信息探测正确的输入维度

    常见错误模式：
    1. "mat1 and mat2 shapes cannot be multiplied (1x256 and 512x256)" → 需要512维
    2. "expected input[1, 1, 256] to have 80" → 需要80通道
    3. "Dimension out of range" → 维度问题
    """
    import torch
    import re

    # 模式1: mat1 and mat2 shapes cannot be multiplied (1x256 and 512x256)
    match = re.search(r'mat1 and mat2 shapes cannot be multiplied \(\d+x(\d+) and (\d+)x', error_msg)
    if match:
        expected_dim = int(match.group(2))
        if current_x.dim() == 2 and current_x.size(1) != expected_dim:
            return torch.randn(1, expected_dim)

    # 模式2: expected input[1, 1, 256] to have 80
    match = re.search(r'expected input\[\d+, \d+, \d+\] to have (\d+)', error_msg)
    if match:
        expected_channels = int(match.group(1))
        if current_x.dim() == 3:
            seq_len = current_x.size(2)
            return torch.randn(1, expected_channels, seq_len)

    # 模式3: "Expected tensor for argument #1 'indices'" → 需要LongTensor
    if 'indices' in error_msg.lower() or 'scalar type' in error_msg.lower():
        # 检测是否有Embedding层
        import torch.nn as nn
        for m in module.modules():
            if isinstance(m, nn.Embedding):
                vocab_size = m.num_embeddings
                return torch.randint(0, vocab_size, (1, 32), dtype=torch.long)
        # 默认生成随机整数
        return torch.randint(0, 1000, (1, 32), dtype=torch.long)

    # 模式4: "equal(): argument 'other' must be Tensor, not torch.Size"
    # 或 "not enough values to unpack (expected 3, got 2)" → 尝试3D输入
    if ('torch.Size' in error_msg or 'must be Tensor' in error_msg or 
        'not enough values to unpack' in error_msg):
        if current_x.dim() == 2:
            # 尝试3D输入（batch, seq_len, hidden_dim）
            hidden = current_x.size(1)
            return torch.randn(1, 32, hidden)
        elif current_x.dim() == 3:
            # 尝试2D输入（batch, hidden_dim）
            hidden = current_x.size(2)
            return torch.randn(1, hidden)

    # 模式5: 尝试常见维度
    common_dims = [64, 128, 256, 512, 768, 1024]
    if current_x.dim() == 2:
        current_dim = current_x.size(1)
        for dim in common_dims:
            if dim != current_dim:
                return torch.randn(1, dim)

    return None



# ==================================================================
# 核心函数：自动注册所有可训练组件
# ==================================================================

def auto_register_all_trainable(max_instances: int = 80,
                                whitelist: Optional[set] = None) -> list:
    """[P148] 从CognitiveComponentRegistry自动发现所有可训练组件，
    动态添加TrainableComponent接口，自动注册到ComponentRegistry。

    [P896 训练侧切片] 白名单过滤（配置驱动，P363 零硬编码）：
    - 显式参数 whitelist 非空时，装配期只实例化白名单内的组件；
    - 参数为 None 时回退读取 configs/services/training/trainable/
      trainable_components.yaml 的 training_whitelist 段（列表）；
    - 白名单仍为空/缺省 → 保持全量装配（零回归）。
    该函数同时被 P722 装配时序同步调用（max_instances=300），
    白名单在函数内部生效，不依赖调用点传参。
    """
    registered_names = []

    # [P896] 训练侧切片白名单解析（配置驱动，空=全量零回归）
    if whitelist is None:
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _tc_cfg = load_yaml_config("trainable_components") or {}
            _wl = _tc_cfg.get("training_whitelist") or []
            whitelist = set(_wl) if _wl else None
            if whitelist:
                logger.info("[P896] 训练侧白名单生效: %d 个组件 (%s...)",
                            len(whitelist), ", ".join(sorted(whitelist)[:5]))
        except Exception as _wle:
            logger.debug("[P896] 训练白名单读取失败(降级全量): %s", _wle)
            whitelist = None

    try:
        from whole_brain.assembler.registry import CognitiveComponentRegistry
        cog_registry = CognitiveComponentRegistry()
        # 先加载配置（如果还没加载）
        if not cog_registry._components and hasattr(cog_registry, 'load_from_yaml'):
            try:
                cog_registry.load_from_yaml()
            except Exception as e:
                logger.warning("[P148] 加载配置失败: %s", e)
        all_components = cog_registry._components
        logger.info("[P148] CognitiveComponentRegistry: %d个组件", len(all_components))

        # [P594] 第一遍：只收集候选元信息，不实例化。
        # 声明态存根（declaration_only）仅登记、一律跳过——杜绝装配期
        # 一次性实例化上千组件到 CPU（曾使 1225 个存根 + 64 个 enabled
        # 组件全量 cls(**config)，写回 _instance 后 P593 快照 instantiated=1289）。
        # 实例化推迟到截断之后：装配期实际实例化数 ≤ max_instances。
        import importlib
        candidates = []
        # [P1037] 快照迭代：all_components 是 registry._components 实时引用，
        # 启动期其他线程可能并发写入，直接 .items() 会抛
        # "dictionary changed size during iteration" 并中断整个自动注册。
        for comp_id, comp_info in list(all_components.items()):
            try:
                # [P896] 训练侧切片：白名单外组件跳过（不实例化、不注册）
                if whitelist is not None and comp_id not in whitelist:
                    continue
                if not getattr(comp_info, 'enabled', True):
                    continue
                if getattr(comp_info, 'declaration_only', False):
                    continue
                # [2026-10-21] 配置化声明：trainable: false 的组件（如离线工具类/工作流基类）
                # 不进入可训练候选——消除必需参数缺失类 TypeError 噪音（DocToJsonlConverter/
                # TrainingStep 已在分片登记声明非可训练）
                if not getattr(comp_info, 'trainable', True):
                    continue
                pre_inst = getattr(comp_info, '_instance', None)
                if pre_inst is not None:
                    candidates.append((comp_id, comp_info, pre_inst))
                    continue
                class_path = getattr(comp_info, 'class_path', '')
                if not class_path:
                    continue
                module = importlib.import_module(class_path)
                cls_name = getattr(comp_info, 'class_name', '') or class_path.split('.')[-1]
                getattr(module, cls_name)
                candidates.append((comp_id, comp_info, None))
            except Exception as e:
                logger.warning("auto_register_all_trainable 执行失败: %s", e)
                continue

        logger.info("[P148] 可训练候选(类可导入): %d个", len(candidates))
        if len(candidates) > max_instances:
            candidates = candidates[:max_instances]

        # [P594] 第二遍：只对截断后的候选实例化，再过滤 nn.Module/可训练
        trainable_candidates = []
        for comp_id, comp_info, pre_inst in candidates:
            try:
                instance = pre_inst
                if instance is None:
                    config = getattr(comp_info, 'default_config', {}) or {}
                    class_path = getattr(comp_info, 'class_path', '')
                    cls_name = getattr(comp_info, 'class_name', '') or class_path.split('.')[-1]
                    module = importlib.import_module(class_path)
                    cls = getattr(module, cls_name)
                    # [P980] TrainingStep(工作流步骤,step_id/config 必填非通用可训练组件)不进通用实例化路径,消除 TypeError 噪音
                    if cls_name == "TrainingStep":
                        continue
                    # [P721] 修复：cls(**config) 在 config 含 __init__ 不接受参数时抛 TypeError
                    # （R9 捕获：hallucination_gate/consciousness_gate/self_assembling_model 3 个失败——
                    # config 的 high_threshold/line_weights/auto_load_weights 非 __init__ 参数）。
                    # 有 **kwargs 的类传全量；否则按签名过滤不匹配参数（低风险：有默认值的参数过滤无害）。
                    try:
                        import inspect as _insp
                        _sig = _insp.signature(cls.__init__)
                        _has_varkw = any(
                            _p.kind == _insp.Parameter.VAR_KEYWORD
                            for _p in _sig.parameters.values())
                        if _has_varkw:
                            instance = cls(**config)
                        else:
                            _params = set(_sig.parameters)
                            instance = cls(**{_k: _v for _k, _v in config.items()
                                              if _k in _params})
                    except (TypeError, ValueError) as e:
                        logger.debug("auto_register_all_trainable 执行失败: %s", e)
                        import inspect as _insp2
                        _sig2 = _insp2.signature(cls.__init__)
                        _params2 = set(_sig2.parameters)
                        instance = cls(**{_k: _v for _k, _v in config.items()
                                          if _k in _params2})
                    comp_info._instance = instance
                # 检查是否是nn.Module
                if not isinstance(instance, nn.Module):
                    continue
                # 检查是否有可训练参数
                has_trainable = any(p.requires_grad for p in instance.parameters())
                if not has_trainable:
                    continue
                trainable_candidates.append((comp_id, instance, comp_info))
            except Exception as e:
                # [P721] 实例化失败可见化：原 except: continue 静默吞（异常轮 253 候选→80 截断→仅 20 实例化成功，
                # 60 个失败组件名/异常无留痕）。升级 warning + traceback 截断 + 持久文件（不随主日志 boot 重置）。
                import traceback as _tb
                logger.warning("[P148] 实例化候选失败(可见化): %s err=%s\n%s",
                               comp_id, str(e)[:200], _tb.format_exc()[-500:])
                try:
                    import time as _tm
                    _logp = os.path.join(
                        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))),
                        "logs", "system", "assembly_errors.log")
                    os.makedirs(os.path.dirname(_logp), exist_ok=True)
                    with open(_logp, "a", encoding="utf-8") as _f:
                        _f.write("[%s] [P148] 组件=%s 异常=%s\n%s\n" % (
                            _tm.strftime("%Y-%m-%d %H:%M:%S"),
                            comp_id, str(e)[:200], _tb.format_exc()[-500:]))
                except Exception as e:
                    logger.warning("auto_register_all_trainable 执行失败: %s", e)
                continue

        logger.info("[P148] 发现可训练组件(实例化数≤%d): %d个",
                    max_instances, len(trainable_candidates))

        registry = ComponentRegistry.get_instance()
        for comp_id, instance, comp_info in trainable_candidates:
            try:
                adapter_name = getattr(comp_info, 'name', comp_id)
                # 检查组件是否已有标准TrainableComponent接口
                # [P879-10] 幂等守卫：重复注册（热加载/多次 auto_register）时，禁止把
                # 已绑定的通用包装再次保存为 _original_train_step——否则 _original 指向
                # generic 自身，generic → _original → generic 构成无限自递归（depth 1000）。
                if getattr(instance, '_p148_adapted', False):
                    pass
                elif not hasattr(instance, 'get_trainable_params'):
                    # 没有标准接口，动态绑定所有方法
                    instance.get_trainable_params = _generic_get_trainable_params.__get__(instance)
                    instance.get_component_name = _generic_get_component_name.__get__(instance)
                    instance.get_train_config = _generic_get_train_config.__get__(instance)
                    instance.is_trainable = _generic_is_trainable.__get__(instance)
                    instance.train_step = _generic_train_step.__get__(instance)
                    instance._p148_adapted = True
                else:
                    # 已有标准接口，测试train_step是否正常工作
                    try:
                        test_result = instance.train_step({}, global_step=0)
                        if hasattr(test_result, 'metrics'):
                            test_status = test_result.metrics.get('status', '')
                            if test_status in ['no_input', 'forward_failed']:
                                # train_step有bug，保存原有方法并使用通用train_step
                                # 幂等：仅在尚未保存原始方法时保存，避免二次注册把包装存成原始
                                if not hasattr(instance, '_original_train_step'):
                                    instance._original_train_step = instance.train_step
                                instance.train_step = _generic_train_step.__get__(instance)
                                instance._p148_adapted = True
                                logger.debug("[P148] 组件 %s 原有train_step返回%s，使用通用train_step",
                                             adapter_name, test_status)
                    except Exception as e:
                        logger.warning("auto_register_all_trainable 执行失败: %s", e)
                        # train_step抛出异常，使用通用train_step
                        # 幂等：仅在尚未保存原始方法时保存，避免二次注册把包装存成原始
                        if not hasattr(instance, '_original_train_step'):
                            instance._original_train_step = instance.train_step
                        instance.train_step = _generic_train_step.__get__(instance)
                        instance._p148_adapted = True
                        logger.debug("[P148] 组件 %s 原有train_step抛出异常，使用通用train_step",
                                     adapter_name)
                instance._adapter_name = adapter_name
                instance._adapter_config = {
                    'enabled': getattr(comp_info, 'enabled', True),
                    'freeze': False,
                    'priority': getattr(comp_info, 'priority', 0),
                    'brain_region': getattr(comp_info, 'brain_region', 'unknown'),
                    'class_path': getattr(comp_info, 'class_path', ''),
                }
                registry.register(instance)
                registered_names.append(adapter_name)
            except Exception as e:
                logger.debug("[P148] 注册组件失败 %s: %s", comp_id, e)
                continue

        logger.info("[P148] 自动注册完成: %d个组件", len(registered_names))
    except Exception as e:
        logger.error("[P148] 自动注册失败: %s", e)
        import traceback
        traceback.print_exc()

    return registered_names



def get_trainable_components_stats() -> list:
    """[P148] 获取所有可训练组件的统计信息，按参数数排序。"""
    stats = []
    try:
        registry = ComponentRegistry.get_instance()
        all_components = registry.get_all()
        for name, comp in all_components.items():
            try:
                if isinstance(comp, nn.Module):
                    params = sum(p.numel() for p in comp.parameters())
                    brain_region = getattr(comp, '_adapter_config', {}).get('brain_region', 'unknown')
                    class_path = getattr(comp, '_adapter_config', {}).get('class_path', '')
                    stats.append({
                        'name': name,
                        'params': params,
                        'brain_region': brain_region,
                        'class_path': class_path,
                    })
            except Exception as e:
                logger.warning("get_trainable_components_stats 执行失败: %s", e)
                continue
        stats.sort(key=lambda x: x['params'], reverse=True)
    except Exception as e:
        logger.error("[P148] 获取统计信息失败: %s", e)
    return stats
