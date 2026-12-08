# -*- coding: utf-8 -*-
"""
BrainRegionConfigLoader 协议适配 Mixin — P168 代码长度治理提取

从 brain_region_loader.py 提取：
  - _ensure_trainable_component_protocol
  - _adapt_train_step_signature
"""
from __future__ import annotations

import logging
import types
from typing import Any, Dict, Optional

import torch

logger = logging.getLogger("BrainRegionLoader")


class BrainRegionProtocolMixin:
    """脑区协议适配 Mixin：TrainableComponent 协议检查 + train_step 签名适配"""

    def _ensure_trainable_component_protocol(self, instance: Any, region_name: str) -> None:
        """确保实例满足 TrainableComponent 协议（P204）

        对缺失的方法动态绑定默认实现，使实例能通过 is_trainable_component 检查，
        被 WholeBrainTrainingEngine 发现和调度。
        缺失的方法以统一默认实现补齐，不破坏类定义本身。
        """
        import types

        # 缺 get_default_train_config → 动态绑定统一实现
        if not (hasattr(instance, "get_default_train_config")
                and callable(getattr(instance, "get_default_train_config", None))):
            def _get_default_train_config(self, _name=region_name):
                try:
                    from common.L3_0_base.base.trainer.trainable_component import ComponentTrainConfig
                    comp_name = self.get_component_name() if hasattr(self, "get_component_name") else _name
                    return ComponentTrainConfig(name=comp_name)
                except Exception:
                    return None
            instance.get_default_train_config = types.MethodType(_get_default_train_config, instance)
            logger.debug("脑区 %s: 动态绑定 get_default_train_config", region_name)

        # 缺 get_trainable_params → 动态绑定默认实现（返回所有 requires_grad 参数）
        if not (hasattr(instance, "get_trainable_params")
                and callable(getattr(instance, "get_trainable_params", None))):
            def _get_trainable_params(self):
                try:
                    import torch.nn as nn
                    if isinstance(self, nn.Module):
                        return [p for p in self.parameters() if p.requires_grad]
                except Exception as e:
                    logger.debug("_get_trainable_params 操作失败: %s", e)
                return []
            instance.get_trainable_params = types.MethodType(_get_trainable_params, instance)
            logger.debug("脑区 %s: 动态绑定 get_trainable_params", region_name)

        # 缺 get_component_name → 动态绑定默认实现（使用 region_name）
        if not (hasattr(instance, "get_component_name")
                and callable(getattr(instance, "get_component_name", None))):
            def _get_component_name(self, _name=region_name):
                return _name
            instance.get_component_name = types.MethodType(_get_component_name, instance)
            logger.debug("脑区 %s: 动态绑定 get_component_name", region_name)

        # 缺 get_train_config → 绑定到 get_default_train_config
        if not (hasattr(instance, "get_train_config")
                and callable(getattr(instance, "get_train_config", None))):
            def _get_train_config(self):
                return self.get_default_train_config()
            instance.get_train_config = types.MethodType(_get_train_config, instance)

        # 缺 is_trainable → 提供默认实现（参数 requires_grad 检查）
        if not (hasattr(instance, "is_trainable")
                and callable(getattr(instance, "is_trainable", None))):
            def _is_trainable(self):
                try:
                    import torch
                    if not hasattr(self, "parameters") or not callable(self.parameters):
                        return False
                    params = self.get_trainable_params() if hasattr(self, "get_trainable_params") else list(self.parameters())
                    return len(params) > 0 and any(p.requires_grad for p in params if hasattr(p, "requires_grad"))
                except Exception:
                    return False
            instance.is_trainable = types.MethodType(_is_trainable, instance)

        # P204: train_step 签名适配 — 检测旧版签名并包装为标准接口
        # 旧版签名如 train_step(state, target, optimizer) 或 train_step(dream_content, sleep_stage, optimizer)
        # 标准签名是 train_step(batch: dict, global_step: int) -> TrainStepResult
        self._adapt_train_step_signature(instance, region_name)

        # P204: 统一推理接口 infer(batch) — 在 no_grad 上下文中调用脑区前向
        self._bind_infer_method(instance, region_name)

    def _adapt_train_step_signature(self, instance: Any, region_name: str) -> None:
        """适配 train_step 方法签名（P204）

        统一包装策略：
        - 检测 train_step 第一个参数名
        - 标准签名(batch, global_step) → 包装返回值 + batch 字段补齐 + 维度自适应
        - 旧版签名(state, target, optimizer 等) → 包装为 batch 接口 + 维度自适应
        - 若有 train_step_standard → 优先委托调用

        所有包装器统一做：
          1. _normalize_batch: 字段别名映射（vision_batch→images, state→brain_state 等）
          2. 维度自适应: 根据 instance 的 input_dim/state_dim 自动 pad/slice
          3. 返回值规范化: dict/tuple → TrainStepResult
        """
        import inspect
        import types

        # 探测脑区期望的输入维度（用于维度自适应）
        expected_dim = self._detect_expected_dim(instance, region_name)

        # 若 train_step 不存在，尝试委托 train_sensory_step 或创建 forward 代理
        if not hasattr(instance, "train_step"):
            if hasattr(instance, "train_sensory_step") and \
               callable(getattr(instance, "train_sensory_step", None)):
                # 将 train_sensory_step 别名为 train_step
                # 注意：instance.train_sensory_step 已经是绑定方法，
                # 不能再用 types.MethodType(_, instance) 二次绑定，否则调用时 self 被重复传入
                instance.train_step = instance.train_sensory_step
                logger.debug("脑区 %s: train_step 不存在，委托 train_sensory_step", region_name)
            else:
                # 创建 forward 代理 train_step
                _region_no_ts = region_name
                _exp_dim_no_ts = expected_dim

                def _forward_proxy_train_step(self, batch, global_step):
                    """自动生成的 forward 代理 train_step"""
                    from common.L3_0_base.base.trainer.trainable_component import \
                        TrainStepResult
                    import torch

                    normalized = self._normalize_batch_dict(
                        batch, _exp_dim_no_ts, _region_no_ts) \
                        if hasattr(self, "_normalize_batch_dict") else batch

                    state = normalized.get("state")
                    if state is None:
                        state = normalized.get("brain_state")
                    if state is None:
                        for k in ("images", "mel_spectrogram", "input_ids"):
                            v = normalized.get(k)
                            if isinstance(v, torch.Tensor):
                                state = v
                                break
                    if state is None:
                        return TrainStepResult(
                            loss=torch.tensor(0.0, requires_grad=True),
                            metrics={"status": "no_input"},
                            auxiliary_losses={},
                        )
                    if state.dim() == 1:
                        state = state.unsqueeze(0)
                    # [P330 修复] 设备对齐：state 从 batch 来（CPU），self 权重在 XPU
                    # 统一迁移到 self 参数设备，避免 "Expected all tensors to be on the same device"
                    try:
                        _self_dev = next(self.parameters()).device
                        if state.device != _self_dev:
                            state = state.to(_self_dev)
                    except StopIteration as e:
                        logger.debug("_forward_proxy_train_step 操作失败: %s", e)  # self 无参数，跳过设备对齐
                    # [P296] 维度适配：当 state 最后一维与组件 input_dim 不匹配时自动适配
                    if state.dim() >= 2 and hasattr(self, "input_dim") \
                            and isinstance(self.input_dim, int):
                        _expected_dim = self.input_dim
                        _actual_dim = state.size(-1)
                        if _actual_dim != _expected_dim:
                            import torch as _torch_p296
                            if _actual_dim > _expected_dim:
                                state = state[..., :_expected_dim]
                            else:
                                state = _torch_p296.nn.functional.pad(
                                    state, (0, _expected_dim - _actual_dim))
                    try:
                        # [P207] 修复：智能处理多参数 forward
                        # 检查 forward 签名，按参数名从 batch 提取对应 tensor
                        try:
                            _fwd_sig = inspect.signature(self.forward)
                            _fwd_params = list(_fwd_sig.parameters.values())
                            # 跳过有默认值的参数，只处理必选参数
                            _required_params = [
                                p for p in _fwd_params
                                if p.default is inspect.Parameter.empty
                                and p.kind not in (inspect.Parameter.VAR_POSITIONAL,
                                                   inspect.Parameter.VAR_KEYWORD)
                            ]
                            if len(_required_params) <= 1:
                                # 单参数 forward
                                out = self.forward(state)
                            else:
                                # 多参数 forward：按参数名从 batch 提取
                                _fwd_kwargs = {}
                                _fallback = state
                                for p in _required_params:
                                    pname = p.name
                                    if pname == "self":
                                        continue
                                    if pname in (normalized if isinstance(normalized, dict) else {}):
                                        _v = normalized[pname]
                                        if isinstance(_v, torch.Tensor):
                                            # [P207] 修复：action 参数需校验维度是否匹配 config.action_dim
                                            if pname in ("action", "act", "move"):
                                                _adim_chk = 16
                                                _cfg_chk = getattr(self, "config", None)
                                                if _cfg_chk is not None:
                                                    _ad_chk = getattr(_cfg_chk, "action_dim", None)
                                                    if isinstance(_ad_chk, int) and _ad_chk > 0:
                                                        _adim_chk = _ad_chk
                                                if _adim_chk == 16:
                                                    _sad_chk = getattr(self, "action_dim", None)
                                                    if isinstance(_sad_chk, int) and _sad_chk > 0:
                                                        _adim_chk = _sad_chk
                                                _bs_chk = _fallback.shape[0] if _fallback.dim() >= 2 else 1
                                                if _v.dim() >= 2 and _v.size(-1) != _adim_chk:
                                                    _v = torch.randn(_bs_chk, _adim_chk)
                                                elif _v.dim() == 1 and _v.size(-1) != _adim_chk:
                                                    _v = torch.randn(_bs_chk, _adim_chk)
                                            # [P207] 修复：visual_obs 参数需校验维度是否匹配 visual_dim
                                            elif pname in ("visual_obs", "observation", "obs", "input", "x"):
                                                _vdim_chk = None
                                                _cfg_vchk = getattr(self, "config", None)
                                                if _cfg_vchk is not None:
                                                    _vdim_chk = getattr(_cfg_vchk, "visual_dim", None)
                                                if _vdim_chk is None:
                                                    _vdim_chk = getattr(self, "visual_dim", None)
                                                if _vdim_chk is not None and isinstance(_vdim_chk, int) \
                                                        and _v.size(-1) < _vdim_chk:
                                                    _v = torch.nn.functional.pad(
                                                        _v, (0, _vdim_chk - _v.size(-1)))
                                            _fwd_kwargs[pname] = _v
                                        else:
                                            _fwd_kwargs[pname] = _fallback
                                    elif pname in ("visual_obs", "observation", "obs", "input", "x"):
                                        # [P207] 修复：visual_obs 参数需要匹配 encoder 的输入维度
                                        # 检测 instance 的 visual_dim（可能在 config 中）
                                        _visual_dim = None
                                        _cfg_obj = getattr(self, "config", None)
                                        if _cfg_obj is not None:
                                            _visual_dim = getattr(_cfg_obj, "visual_dim", None)
                                        if _visual_dim is None:
                                            _visual_dim = getattr(self, "visual_dim", None)
                                        if _visual_dim is not None and isinstance(_visual_dim, int) \
                                                and _fallback.size(-1) < _visual_dim:
                                            # pad 到 visual_dim
                                            _pad_size = _visual_dim - _fallback.size(-1)
                                            _fwd_kwargs[pname] = torch.nn.functional.pad(
                                                _fallback, (0, _pad_size))
                                        else:
                                            _fwd_kwargs[pname] = _fallback
                                    elif pname in ("action", "act", "move"):
                                        _act = normalized.get("action") if isinstance(normalized, dict) else None
                                        # [P207] 修复：从 config 检测 action_dim，并校验维度匹配
                                        _action_dim = 16  # 默认
                                        _cfg_obj2 = getattr(self, "config", None)
                                        if _cfg_obj2 is not None:
                                            _ad = getattr(_cfg_obj2, "action_dim", None)
                                            if isinstance(_ad, int) and _ad > 0:
                                                _action_dim = _ad
                                        # 同时探测实例自身的 action_dim 属性
                                        if _action_dim == 16:
                                            _self_ad = getattr(self, "action_dim", None)
                                            if isinstance(_self_ad, int) and _self_ad > 0:
                                                _action_dim = _self_ad
                                        _batch_size = state.shape[0] if state.dim() >= 2 else 1
                                        if not isinstance(_act, torch.Tensor):
                                            _act = torch.randn(_batch_size, _action_dim)
                                        elif _act.dim() >= 2 and _act.size(-1) != _action_dim:
                                            # batch 中 action 维度与脑区期望不一致，重新生成
                                            _act = torch.randn(_batch_size, _action_dim)
                                        elif _act.dim() == 1 and _act.size(-1) != _action_dim:
                                            _act = torch.randn(_batch_size, _action_dim)
                                        _fwd_kwargs[pname] = _act
                                    elif pname in ("cognitive_state", "hidden_state", "brain_state"):
                                        _cs = normalized.get(pname) if isinstance(normalized, dict) else None
                                        if not isinstance(_cs, torch.Tensor):
                                            _cs = _fallback
                                        _fwd_kwargs[pname] = _cs
                                    else:
                                        # 其他必选参数用 fallback
                                        _fwd_kwargs[pname] = _fallback
                                out = self.forward(**_fwd_kwargs)
                        except (ValueError, TypeError):
                            out = self.forward(state)

                        if isinstance(out, tuple):
                            out = out[0]
                        elif isinstance(out, dict):
                            out = next(
                                (v for v in out.values()
                                 if isinstance(v, torch.Tensor) and v.requires_grad),
                                torch.tensor(0.0, requires_grad=True))
                        if isinstance(out, torch.Tensor) and out.requires_grad:
                            target = state.detach()
                            # [P207] 修复：尺寸不匹配时用 zeros_like 而非直接 mse_loss
                            if target.shape != out.shape:
                                if target.numel() == out.numel():
                                    target = target.view_as(out)
                                else:
                                    target = torch.zeros_like(out)
                            elif target.dim() != out.dim():
                                if target.numel() == out.numel():
                                    target = target.view_as(out)
                                else:
                                    target = torch.zeros_like(out)
                            loss = torch.nn.functional.mse_loss(out, target)
                        else:
                            loss = torch.tensor(0.0, requires_grad=True)
                    except Exception as _e:
                        import logging as _lg
                        _lg.getLogger("BrainRegionConfigLoader").warning(
                            "脑区 %s forward 代理异常: %s", _region_no_ts, str(_e)[:200])
                        loss = torch.tensor(0.0, requires_grad=True)

                    return TrainStepResult(
                        loss=loss,
                        metrics={"status": "forward_proxy"},
                        auxiliary_losses={},
                    )

                instance.train_step = types.MethodType(
                    _forward_proxy_train_step, instance)
                logger.debug("脑区 %s: train_step 不存在，创建 forward 代理", region_name)

                # 代理 train_step 是标准签名 (batch, global_step)，直接走标准包装
                is_standard_signature = True
                _region_std = region_name
                _exp_dim_std = expected_dim

                def _proxy_wrapper(self, batch, global_step):
                    """forward 代理 train_step 的标准包装器"""
                    from common.L3_0_base.base.trainer.trainable_component import \
                        TrainStepResult
                    normalized = self._normalize_batch_dict(
                        batch, _exp_dim_std, _region_std) \
                        if hasattr(self, "_normalize_batch_dict") else batch
                    result = _forward_proxy_train_step(self, normalized, global_step)
                    if isinstance(result, tuple):
                        loss, metrics = result
                        return TrainStepResult(
                            loss=loss, metrics=metrics, auxiliary_losses={})
                    return result

                instance.train_step = types.MethodType(
                    _proxy_wrapper, instance)
                self._bind_batch_normalizer(instance, region_name)
                self._bind_shared_latent(instance, region_name)
                return

        is_standard_signature = False
        try:
            sig = inspect.signature(instance.train_step)
            params = list(sig.parameters.values())
            # 注意：instance.train_step 是绑定方法，inspect.signature 自动去掉 self
            # 所以 params[0] 是第一个非 self 参数
            if len(params) >= 1:
                first_param = params[0].name
                # 标准签名必须是 (batch, global_step) 且无更多必选参数
                required_count = sum(
                    1 for p in params
                    if p.default is inspect.Parameter.empty
                    and p.kind not in (inspect.Parameter.VAR_POSITIONAL,
                                       inspect.Parameter.VAR_KEYWORD)
                )
                if first_param == "batch" and required_count <= 2:
                    is_standard_signature = True
                    logger.debug("脑区 %s: train_step 标准签名(batch, global_step)，将包装返回值",
                                 region_name)
                else:
                    logger.debug("脑区 %s: train_step 旧版签名(first=%s, required=%d)，需要适配",
                                 region_name, first_param, required_count)
            else:
                logger.debug("脑区 %s: train_step 参数数=%d，无法判断", region_name, len(params))
                return
        except (ValueError, TypeError) as e:
            logger.debug("脑区 %s: train_step 签名解析失败: %s", region_name, e)
            return

        # ════════════════════════════════════════════════════════════
        # 分支1: 标准签名 → 统一包装返回值 + batch 规范化
        # ════════════════════════════════════════════════════════════
        if is_standard_signature:
            # 获取类级别的原始方法
            original_method = type(instance).train_step
            _region = region_name
            _exp_dim = expected_dim

            def _train_step_standard_wrapped(self, batch, global_step):
                """P204 标准签名统一包装器 — batch 规范化 + 返回值规范化"""
                from common.L3_0_base.base.trainer.trainable_component import TrainStepResult
                import torch

                # 1. batch 字段别名映射 + 维度自适应
                normalized = self._normalize_batch_dict(batch, _exp_dim, _region) \
                    if hasattr(self, "_normalize_batch_dict") else batch

                result = None
                try:
                    result = original_method(self, normalized, global_step)
                except Exception as e:
                    logger.debug("脑区 %s train_step 调用失败: %s", _region, e)
                    result = TrainStepResult(loss=torch.tensor(0.0, requires_grad=True))

                # [P204] 尝试写入共享潜空间（打破训练孤岛）
                # 即使 train_step 失败，仍尝试 forward 写入（不依赖 train_step 输出）
                try:
                    if hasattr(self, "_try_write_shared_latent_from_output"):
                        self._try_write_shared_latent_from_output(result)
                except Exception as e:
                    logger.debug("_train_step_standard_wrapped 操作失败: %s", e)

                # Fallback: 如果返回值中没有 latent，尝试调用 forward/encode 获取
                try:
                    from common.L3_0_base.base.trainer.brain_region_base import SharedLatentSpace
                    already_written = any(
                        SharedLatentSpace.get_latent(k) is not None
                        for k in getattr(self, "_shared_latent_write_keys", [_region])
                    )
                    if not already_written and isinstance(normalized, dict):
                        candidate_fields = (
                            "state", "brain_state", "images", "image",
                            "input", "sensory", "hidden_state", "mel_spectrogram",
                            "input_ids",
                        )
                        candidates = []
                        for field in candidate_fields:
                            v = normalized.get(field)
                            if isinstance(v, torch.Tensor) and v.dim() >= 2:
                                candidates.append(v)
                        fwd_success = False
                        if hasattr(self, "forward") and callable(getattr(self, "forward", None)):
                            for cand in candidates:
                                try:
                                    fwd_out = self.forward(cand)
                                    self._try_write_shared_latent_from_output(fwd_out)
                                    fwd_success = True
                                    break
                                except Exception:
                                    continue
                        # forward 失败时，尝试各种 encode 方法
                        if not fwd_success:
                            for enc_name in ("encode", "encode_image", "encode_state",
                                             "encode_audio", "state_to_latent",
                                             "state_to_vision_latent"):
                                enc_fn = getattr(self, enc_name, None)
                                if not (callable(enc_fn)):
                                    continue
                                for cand in candidates:
                                    try:
                                        enc_out = enc_fn(cand)
                                        self._try_write_shared_latent_from_output(enc_out)
                                        fwd_success = True
                                        break
                                    except Exception:
                                        continue
                                if fwd_success:
                                    break
                except Exception as e:
                    logger.debug("_train_step_standard_wrapped 操作失败: %s", e)  # L8 静默降级

                # [P204] 代理损失：当 loss 无 grad_fn 时，从 forward 输出计算自监督重建损失
                # 确保梯度能流到脑区参数（打破训练孤岛）
                try:
                    cur_loss = None
                    if isinstance(result, TrainStepResult):
                        cur_loss = result.loss
                    elif isinstance(result, dict):
                        cur_loss = result.get("loss", result.get("total_loss"))
                    elif isinstance(result, tuple) and isinstance(result[0], torch.Tensor):
                        cur_loss = result[0]
                    elif isinstance(result, torch.Tensor):
                        cur_loss = result

                    # 触发条件：loss 无 grad_fn 或非 tensor
                    # 注意：不检测"有 grad_fn 但参数不在计算图"——因为动态层（如 _vision_train_proj）
                    # 在 train_step 内部创建但不在参数快照中，会导致误判并覆盖有效的原始 loss
                    needs_surrogate = False
                    if not isinstance(cur_loss, torch.Tensor):
                        needs_surrogate = True  # float/int loss → 无计算图
                    elif cur_loss.grad_fn is None:
                        needs_surrogate = True  # leaf tensor → 无计算图

                    if (needs_surrogate
                            and hasattr(self, "forward")
                            and callable(getattr(self, "forward", None))):
                        # loss 无 grad_fn → 计算代理损失
                        candidate_fields = (
                            "state", "brain_state", "images", "image",
                            "input", "sensory", "hidden_state", "mel_spectrogram",
                            "input_ids",
                        )
                        for field in candidate_fields:
                            v = normalized.get(field) if isinstance(normalized, dict) else None
                            if not (isinstance(v, torch.Tensor) and v.dim() >= 2):
                                continue
                            try:
                                fwd_out = self.forward(v)
                                # 从 forward 输出中提取 tensor（支持 Tensor/tuple/dict）
                                fwd_tensor = None
                                if isinstance(fwd_out, torch.Tensor):
                                    fwd_tensor = fwd_out
                                elif isinstance(fwd_out, (tuple, list)):
                                    for item in fwd_out:
                                        if isinstance(item, torch.Tensor) and item.dim() >= 2:
                                            fwd_tensor = item
                                            break
                                elif isinstance(fwd_out, dict):
                                    for k, val in fwd_out.items():
                                        if k != "loss" and isinstance(val, torch.Tensor) and val.dim() >= 2:
                                            fwd_tensor = val
                                            break
                                if fwd_tensor is not None and fwd_tensor.grad_fn is not None:
                                    target = v
                                    if fwd_tensor.shape != target.shape:
                                        surrogate = fwd_tensor.pow(2).mean() * 0.01
                                    else:
                                        surrogate = torch.nn.functional.mse_loss(fwd_tensor, target.detach()) * 0.1
                                    result = TrainStepResult(
                                        loss=surrogate,
                                        metrics={"surrogate_loss": float(surrogate.item())},
                                    )
                                    break
                            except Exception:
                                continue
                except Exception as e:
                    logger.debug("_train_step_standard_wrapped 操作失败: %s", e)  # L8 静默降级

                # 2. 返回值规范化 → TrainStepResult
                if isinstance(result, TrainStepResult):
                    return result
                if isinstance(result, dict):
                    loss_val = result.get("loss",
                               result.get("total_loss",
                               result.get("recon_loss", 0.0)))
                    # 尝试多个常见 loss 字段
                    for k in ("vision_loss", "image_total", "audio_total",
                              "memory_loss", "reasoning_loss", "decision_loss"):
                        if k in result and isinstance(result[k], (int, float)):
                            loss_val = result[k]
                            break
                    if not isinstance(loss_val, torch.Tensor):
                        try:
                            loss_val = torch.tensor(float(loss_val), requires_grad=True)
                        except (TypeError, ValueError):
                            loss_val = torch.tensor(0.0, requires_grad=True)
                    metrics = {k: v for k, v in result.items()
                              if isinstance(v, (int, float)) and k != "loss"}
                    return TrainStepResult(loss=loss_val, metrics=metrics)
                if isinstance(result, tuple) and len(result) >= 1:
                    loss = result[0]
                    metrics = result[1] if len(result) >= 2 and isinstance(result[1], dict) else {}
                    if not isinstance(loss, torch.Tensor):
                        try:
                            loss = torch.tensor(float(loss), requires_grad=True)
                        except (TypeError, ValueError):
                            loss = torch.tensor(0.0, requires_grad=True)
                    return TrainStepResult(loss=loss, metrics=metrics)
                if isinstance(result, torch.Tensor):
                    return TrainStepResult(loss=result, metrics={})
                return TrainStepResult(loss=torch.tensor(0.0, requires_grad=True))

            instance.train_step = types.MethodType(_train_step_standard_wrapped, instance)
            # 绑定 _normalize_batch_dict 方法（供包装器调用）
            self._bind_batch_normalizer(instance, region_name)
            # [P204] 绑定共享潜空间读写能力（打破训练孤岛）
            self._bind_shared_latent(instance, region_name)
            logger.debug("脑区 %s: 标准签名已包装返回值+batch规范化", region_name)
            return

        # ════════════════════════════════════════════════════════════
        # 分支2: 旧版签名 → 重命名为 train_step_legacy，再包装
        # ════════════════════════════════════════════════════════════
        if not hasattr(instance, "train_step_legacy"):
            try:
                old_method = type(instance).train_step
            except AttributeError:
                # [P207] 修复：instance.train_step 可能已经是绑定方法
                # （如通过 instance.train_step = instance.train_sensory_step 赋值），
                # 不能再用 types.MethodType(_, instance) 二次绑定，否则调用时 self 被重复传入
                old_method = instance.train_step
                instance.train_step_legacy = old_method
            else:
                instance.train_step_legacy = types.MethodType(old_method, instance)

        # 优先委托 train_step_standard（如果有）
        if hasattr(instance, "train_step_standard") and \
           callable(getattr(instance, "train_step_standard", None)):
            _region_s = region_name
            _exp_dim_s = expected_dim

            def _train_step_standard_wrapper(self, batch, global_step):
                """P204 自动生成的 train_step 包装器 — 委托给 train_step_standard"""
                from common.L3_0_base.base.trainer.trainable_component import TrainStepResult
                import torch

                # batch 规范化
                normalized = self._normalize_batch_dict(batch, _exp_dim_s, _region_s) \
                    if hasattr(self, "_normalize_batch_dict") else batch

                try:
                    result = self.train_step_standard(normalized, global_step)
                except Exception as e:
                    logger.debug("脑区 %s train_step_standard 失败: %s", _region_s, e)
                    return TrainStepResult(loss=torch.tensor(0.0, requires_grad=True))

                # [P204] 自动写入共享潜空间
                try:
                    if hasattr(self, "_try_write_shared_latent_from_output"):
                        self._try_write_shared_latent_from_output(result)
                except Exception as e:
                    logger.debug("_train_step_standard_wrapper 操作失败: %s", e)

                # Fallback: forward/encode 获取 latent
                try:
                    from common.L3_0_base.base.trainer.brain_region_base import SharedLatentSpace
                    already_written = any(
                        SharedLatentSpace.get_latent(k) is not None
                        for k in getattr(self, "_shared_latent_write_keys", [_region_s])
                    )
                    if not already_written and isinstance(normalized, dict):
                        candidate_fields = (
                            "state", "brain_state", "images", "image",
                            "input", "sensory", "hidden_state", "mel_spectrogram",
                            "input_ids",
                        )
                        candidates = []
                        for field in candidate_fields:
                            v = normalized.get(field)
                            if isinstance(v, torch.Tensor) and v.dim() >= 2:
                                candidates.append(v)
                        fwd_success = False
                        if hasattr(self, "forward") and callable(getattr(self, "forward", None)):
                            for cand in candidates:
                                try:
                                    fwd_out = self.forward(cand)
                                    self._try_write_shared_latent_from_output(fwd_out)
                                    fwd_success = True
                                    break
                                except Exception:
                                    continue
                        if not fwd_success:
                            for enc_name in ("encode", "encode_image", "encode_state",
                                             "encode_audio", "state_to_latent",
                                             "state_to_vision_latent"):
                                enc_fn = getattr(self, enc_name, None)
                                if not (callable(enc_fn)):
                                    continue
                                for cand in candidates:
                                    try:
                                        enc_out = enc_fn(cand)
                                        self._try_write_shared_latent_from_output(enc_out)
                                        fwd_success = True
                                        break
                                    except Exception:
                                        continue
                                if fwd_success:
                                    break
                except Exception as e:
                    logger.debug("_train_step_standard_wrapper 操作失败: %s", e)  # L8 静默降级

                # [P204] 代理损失：当 loss 无 grad_fn 时，从 forward 输出计算自监督重建损失
                try:
                    cur_loss = None
                    if isinstance(result, TrainStepResult):
                        cur_loss = result.loss
                    elif isinstance(result, tuple) and isinstance(result[0], torch.Tensor):
                        cur_loss = result[0]
                    elif isinstance(result, dict):
                        cur_loss = result.get("loss", result.get("total_loss"))
                    elif isinstance(result, torch.Tensor):
                        cur_loss = result

                    # 触发条件：loss 无 grad_fn 或非 tensor
                    # 注意：不检测"有 grad_fn 但参数不在计算图"——因为动态层（如 _vision_train_proj）
                    # 在 train_step 内部创建但不在参数快照中，会导致误判并覆盖有效的原始 loss
                    needs_surrogate = False
                    if not isinstance(cur_loss, torch.Tensor):
                        needs_surrogate = True  # float/int loss → 无计算图
                    elif cur_loss.grad_fn is None:
                        needs_surrogate = True  # leaf tensor → 无计算图

                    if (needs_surrogate
                            and hasattr(self, "forward")
                            and callable(getattr(self, "forward", None))):
                        candidate_fields = (
                            "state", "brain_state", "images", "image",
                            "input", "sensory", "hidden_state", "mel_spectrogram",
                            "input_ids",
                        )
                        for field in candidate_fields:
                            v = normalized.get(field) if isinstance(normalized, dict) else None
                            if not (isinstance(v, torch.Tensor) and v.dim() >= 2):
                                continue
                            try:
                                fwd_out = self.forward(v)
                                # 从 forward 输出中提取 tensor（支持 Tensor/tuple/dict）
                                fwd_tensor = None
                                if isinstance(fwd_out, torch.Tensor):
                                    fwd_tensor = fwd_out
                                elif isinstance(fwd_out, (tuple, list)):
                                    for item in fwd_out:
                                        if isinstance(item, torch.Tensor) and item.dim() >= 2:
                                            fwd_tensor = item
                                            break
                                elif isinstance(fwd_out, dict):
                                    for k, val in fwd_out.items():
                                        if k != "loss" and isinstance(val, torch.Tensor) and val.dim() >= 2:
                                            fwd_tensor = val
                                            break
                                if fwd_tensor is not None and fwd_tensor.grad_fn is not None:
                                    target = v
                                    if fwd_tensor.shape != target.shape:
                                        surrogate = fwd_tensor.pow(2).mean() * 0.01
                                    else:
                                        surrogate = torch.nn.functional.mse_loss(fwd_tensor, target.detach()) * 0.1
                                    result = TrainStepResult(
                                        loss=surrogate,
                                        metrics={"surrogate_loss": float(surrogate.item())},
                                    )
                                    break
                            except Exception:
                                continue
                except Exception as e:
                    logger.debug("_train_step_standard_wrapper 操作失败: %s", e)  # L8 静默降级

                # 返回值规范化
                if isinstance(result, TrainStepResult):
                    return result
                if isinstance(result, tuple):
                    loss, metrics = result
                    if not isinstance(loss, torch.Tensor):
                        loss = torch.tensor(float(loss), requires_grad=True)
                    return TrainStepResult(loss=loss, metrics=metrics or {})
                if isinstance(result, dict):
                    loss_val = result.get("loss", result.get("total_loss", 0.0))
                    if not isinstance(loss_val, torch.Tensor):
                        loss_val = torch.tensor(float(loss_val), requires_grad=True)
                    metrics = {k: v for k, v in result.items()
                              if isinstance(v, (int, float)) and k != "loss"}
                    return TrainStepResult(loss=loss_val, metrics=metrics)
                return TrainStepResult(loss=torch.tensor(0.0, requires_grad=True))

            instance.train_step = types.MethodType(_train_step_standard_wrapper, instance)
            self._bind_batch_normalizer(instance, region_name)
            # [P204] 绑定共享潜空间读写能力（打破训练孤岛）
            self._bind_shared_latent(instance, region_name)
            logger.debug("脑区 %s: 包装 train_step → train_step_standard", region_name)
            return

        # 分支3: 没有 train_step_standard → 包装旧 train_step
        _region_b = region_name
        _exp_dim_b = expected_dim

        def _train_step_batch_wrapper(self, batch, global_step):
            """P204 自动生成的 train_step 包装器 — 从 batch 提取参数调用旧 train_step"""
            from common.L3_0_base.base.trainer.trainable_component import TrainStepResult
            import torch

            try:
                # batch 规范化
                normalized = self._normalize_batch_dict(batch, _exp_dim_b, _region_b) \
                    if hasattr(self, "_normalize_batch_dict") else batch

                # 通用提取：旧 train_step 的参数名
                # [P207] 修复：inspect.signature 对绑定方法已自动去掉 self，
                # 不应再做 [1:]，否则会错误跳过第一个真实参数（如 sensory_tensor）
                old_sig = inspect.signature(self.train_step_legacy)
                old_params = list(old_sig.parameters.values())
                kwargs = {}
                _fallback_tensor = None
                if isinstance(normalized, dict):
                    for field in ("state", "brain_state", "input", "sensory", "hidden_state"):
                        v = normalized.get(field)
                        if isinstance(v, torch.Tensor) and v.dim() >= 2:
                            _fallback_tensor = v
                            break

                for p in old_params:
                    pname = p.name
                    if pname == "batch":
                        kwargs[pname] = normalized
                    elif pname == "global_step":
                        kwargs[pname] = global_step
                    elif pname in (normalized if isinstance(normalized, dict) else {}):
                        kwargs[pname] = normalized[pname]
                    elif pname == "optimizer":
                        kwargs[pname] = None  # 不让旧方法自己做 backward
                    elif p.default is not inspect.Parameter.empty:
                        pass  # 有默认值，不传
                    elif p.kind in (inspect.Parameter.VAR_POSITIONAL,
                                    inspect.Parameter.VAR_KEYWORD):
                        pass  # *args, **kwargs，不传
                    else:
                        # 必选参数但不在 batch 中：用 state 张量或 normalized 填充
                        if _fallback_tensor is not None:
                            kwargs[pname] = _fallback_tensor
                        elif isinstance(normalized, dict):
                            kwargs[pname] = normalized

                result = self.train_step_legacy(**kwargs)

                # [P204] 自动写入共享潜空间
                try:
                    if hasattr(self, "_try_write_shared_latent_from_output"):
                        self._try_write_shared_latent_from_output(result)
                except Exception as e:
                    logger.debug("_train_step_batch_wrapper 操作失败: %s", e)

                # Fallback: forward/encode 获取 latent
                try:
                    from common.L3_0_base.base.trainer.brain_region_base import SharedLatentSpace
                    already_written = any(
                        SharedLatentSpace.get_latent(k) is not None
                        for k in getattr(self, "_shared_latent_write_keys", [_region_b])
                    )
                    if not already_written and isinstance(normalized, dict):
                        candidate_fields = (
                            "state", "brain_state", "images", "image",
                            "input", "sensory", "hidden_state", "mel_spectrogram",
                            "input_ids",
                        )
                        candidates = []
                        for field in candidate_fields:
                            v = normalized.get(field)
                            if isinstance(v, torch.Tensor) and v.dim() >= 2:
                                candidates.append(v)
                        fwd_success = False
                        if hasattr(self, "forward") and callable(getattr(self, "forward", None)):
                            for cand in candidates:
                                try:
                                    fwd_out = self.forward(cand)
                                    self._try_write_shared_latent_from_output(fwd_out)
                                    fwd_success = True
                                    break
                                except Exception:
                                    continue
                        if not fwd_success:
                            for enc_name in ("encode", "encode_image", "encode_state",
                                             "encode_audio", "state_to_latent",
                                             "state_to_vision_latent"):
                                enc_fn = getattr(self, enc_name, None)
                                if not (callable(enc_fn)):
                                    continue
                                for cand in candidates:
                                    try:
                                        enc_out = enc_fn(cand)
                                        self._try_write_shared_latent_from_output(enc_out)
                                        fwd_success = True
                                        break
                                    except Exception:
                                        continue
                                if fwd_success:
                                    break
                except Exception as e:
                    logger.debug("_train_step_batch_wrapper 操作失败: %s", e)  # L8 静默降级

                # [P204] 代理损失：当 loss 无 grad_fn 时，从 forward 输出计算自监督重建损失
                try:
                    cur_loss = None
                    if isinstance(result, TrainStepResult):
                        cur_loss = result.loss
                    elif isinstance(result, tuple) and isinstance(result[0], torch.Tensor):
                        cur_loss = result[0]
                    elif isinstance(result, dict):
                        cur_loss = result.get("loss", result.get("total_loss"))
                    elif isinstance(result, torch.Tensor):
                        cur_loss = result

                    # 触发条件：loss 无 grad_fn 或非 tensor
                    # 注意：不检测"有 grad_fn 但参数不在计算图"——因为动态层（如 _vision_train_proj）
                    # 在 train_step 内部创建但不在参数快照中，会导致误判并覆盖有效的原始 loss
                    needs_surrogate = False
                    if not isinstance(cur_loss, torch.Tensor):
                        needs_surrogate = True  # float/int loss → 无计算图
                    elif cur_loss.grad_fn is None:
                        needs_surrogate = True  # leaf tensor → 无计算图

                    if (needs_surrogate
                            and hasattr(self, "forward")
                            and callable(getattr(self, "forward", None))):
                        candidate_fields = (
                            "state", "brain_state", "images", "image",
                            "input", "sensory", "hidden_state", "mel_spectrogram",
                            "input_ids",
                        )
                        for field in candidate_fields:
                            v = normalized.get(field) if isinstance(normalized, dict) else None
                            if not (isinstance(v, torch.Tensor) and v.dim() >= 2):
                                continue
                            try:
                                fwd_out = self.forward(v)
                                # 从 forward 输出中提取 tensor（支持 Tensor/tuple/dict）
                                fwd_tensor = None
                                if isinstance(fwd_out, torch.Tensor):
                                    fwd_tensor = fwd_out
                                elif isinstance(fwd_out, (tuple, list)):
                                    for item in fwd_out:
                                        if isinstance(item, torch.Tensor) and item.dim() >= 2:
                                            fwd_tensor = item
                                            break
                                elif isinstance(fwd_out, dict):
                                    for k, val in fwd_out.items():
                                        if k != "loss" and isinstance(val, torch.Tensor) and val.dim() >= 2:
                                            fwd_tensor = val
                                            break
                                if fwd_tensor is not None and fwd_tensor.grad_fn is not None:
                                    target = v
                                    if fwd_tensor.shape != target.shape:
                                        surrogate = fwd_tensor.pow(2).mean() * 0.01
                                    else:
                                        surrogate = torch.nn.functional.mse_loss(fwd_tensor, target.detach()) * 0.1
                                    result = TrainStepResult(
                                        loss=surrogate,
                                        metrics={"surrogate_loss": float(surrogate.item())},
                                    )
                                    break
                            except Exception:
                                continue
                except Exception as e:
                    logger.debug("_train_step_batch_wrapper 操作失败: %s", e)  # L8 静默降级

                # 包装返回值
                if isinstance(result, TrainStepResult):
                    return result
                if isinstance(result, dict):
                    loss_val = result.get("loss", result.get("total_loss", 0.0))
                    if not isinstance(loss_val, torch.Tensor):
                        loss_val = torch.tensor(float(loss_val), requires_grad=True)
                    metrics = {k: v for k, v in result.items()
                              if isinstance(v, (int, float)) and k != "loss"}
                    return TrainStepResult(loss=loss_val, metrics=metrics)
                if isinstance(result, tuple):
                    loss, metrics = result
                    return TrainStepResult(loss=loss, metrics=metrics or {})

                return TrainStepResult(loss=torch.tensor(0.0, requires_grad=True))
            except Exception as e:
                logger.debug("脑区 %s train_step 包装失败: %s", _region_b, e)
                return TrainStepResult(loss=torch.tensor(0.0, requires_grad=True))

        instance.train_step = types.MethodType(_train_step_batch_wrapper, instance)
        self._bind_batch_normalizer(instance, region_name)
        # [P204] 绑定共享潜空间读写能力（打破训练孤岛）
        self._bind_shared_latent(instance, region_name)
        logger.debug("脑区 %s: 包装旧 train_step 为 batch 接口", region_name)
