# -*- coding: utf-8 -*-
"""
BrainRegionConfigLoader 绑定方法 Mixin — P168 代码长度治理提取

从 brain_region_loader.py 提取：
  - _detect_expected_dim
  - _bind_batch_normalizer
  - _bind_shared_latent
  - _wrap_return_value
  - _bind_infer_method
"""
from __future__ import annotations

import logging
import types
from typing import Any, Dict, Optional

import torch

logger = logging.getLogger("BrainRegionLoader")


class BrainRegionBindMixin:
    """脑区绑定 Mixin：维度探测 + batch归一化 + 潜空间 + 返回值 + infer 接口绑定"""

    def _detect_expected_dim(self, instance: Any, region_name: str) -> Optional[int]:
        """探测脑区期望的输入维度（用于维度自适应）

        优先级：
          1. instance 的维度属性（input_dim/state_dim/emotion_dim/embedding_dim 等）
          2. 配置文件 params 中的维度参数
          3. 从首个 nn.Linear 层的 in_features 推断
        """
        # 1. 从 instance 属性探测
        dim_attrs = (
            "input_dim", "_input_dim", "state_dim", "_state_dim",
            "emotion_dim", "_emotion_dim",
            "embedding_dim", "_embedding_dim",
            "perception_dim", "_perception_dim",
            "feature_dim", "_feature_dim",
            "hidden_dim", "_hidden_dim",
            "visual_dim", "_visual_dim",  # [P207] 增加 visual_dim 检测
        )
        for attr in dim_attrs:
            v = getattr(instance, attr, None)
            if isinstance(v, int) and v > 0:
                return v

        # 1b. [P207] 从 instance.config 探测（如 JEPAConfig.visual_dim）
        _cfg = getattr(instance, "config", None)
        if _cfg is not None:
            for attr in dim_attrs:
                v = getattr(_cfg, attr, None)
                if isinstance(v, int) and v > 0:
                    return v

        # 2. 从配置文件探测
        cfg = self._configs.get(region_name, {})
        params = cfg.get("params", {})
        for k in dim_attrs:
            v = params.get(k)
            if isinstance(v, int) and v > 0:
                return v

        # 3. 从首个 nn.Linear 层推断输入维度
        try:
            import torch.nn as nn
            for module in instance.modules() if hasattr(instance, "modules") else []:
                if isinstance(module, nn.Linear):
                    return module.in_features
        except Exception as e:
            logger.debug("_detect_expected_dim 操作失败: %s", e)

        return None

    def _bind_batch_normalizer(self, instance: Any, region_name: str) -> None:
        """为实例绑定 _normalize_batch_dict 方法（供包装器调用）"""
        import types

        def _normalize_batch_dict(self, batch: dict,
                                  expected_dim: Optional[int] = None,
                                  region_name: str = "") -> dict:
            """P204 batch 规范化：字段别名映射 + 维度自适应

            1. 字段别名映射：补齐脑区常用字段
               - vision_batch → images / vision_input
               - state → brain_state / hidden_state / cognitive_input / latent_state
               - audio_batch → mel_spectrogram / waveform
            2. 维度自适应：当 expected_dim 已知且 batch 中张量维度不足时 pad
            """
            import torch
            import copy

            if not isinstance(batch, dict):
                return batch

            normalized = dict(batch)  # 浅拷贝，不修改原 batch

            # ════════════════════════════════════════════════════════════
            # 1. 字段别名映射（只在缺失时补齐，不覆盖已有字段）
            # ════════════════════════════════════════════════════════════
            # 视觉字段别名
            if "vision_batch" in normalized:
                vb = normalized["vision_batch"]
                normalized.setdefault("images", vb)
                normalized.setdefault("vision_input", vb)
                normalized.setdefault("image", vb)
            if "image" in normalized and "images" not in normalized:
                normalized["images"] = normalized["image"]

            # 状态字段别名（state 是最通用字段）
            if "state" in normalized:
                s = normalized["state"]
                normalized.setdefault("brain_state", s)
                normalized.setdefault("hidden_state", s)
                normalized.setdefault("cognitive_input", s)
                normalized.setdefault("latent_state", s)
                normalized.setdefault("cognitive_state", s)
                normalized.setdefault("sensory", s)
                normalized.setdefault("perception", s)
                normalized.setdefault("input", s)

            # next_state 别名
            if "next_state" in normalized:
                ns = normalized["next_state"]
                normalized.setdefault("next_brain_state", ns)
                normalized.setdefault("next_hidden_state", ns)

            # target 别名
            if "target" in normalized:
                t = normalized["target"]
                normalized.setdefault("target_state", t)
                normalized.setdefault("expected_output", t)

            # 音频字段别名
            if "audio_batch" in normalized:
                ab = normalized["audio_batch"]
                normalized.setdefault("mel_spectrogram", ab)
                normalized.setdefault("waveform", ab)
            if "mel_spectrogram" in normalized and "audio_batch" not in normalized:
                normalized["audio_batch"] = normalized["mel_spectrogram"]

            # 多模态特征派生（用于 attention_network）
            if "multimodal_features" not in normalized:
                # 拼接 vision + audio + state 派生多模态特征
                parts = []
                for k in ("vision_batch", "audio_batch", "state", "touch_batch"):
                    v = normalized.get(k)
                    if isinstance(v, torch.Tensor) and v.dim() >= 2:
                        parts.append(v.flatten(1))
                if parts:
                    try:
                        normalized["multimodal_features"] = torch.cat(parts, dim=-1)
                    except Exception as e:
                        logger.debug("_normalize_batch_dict 操作失败: %s", e)  # 维度不兼容时跳过

            # ════════════════════════════════════════════════════════════
            # 2. 维度自适应：当 expected_dim 已知时，pad/slice 状态向量字段
            #    仅对 2D (B, dim) 状态向量做 pad/slice，
            #    跳过 3D+ 张量（图像 (B,C,H,W)、音频 (B,C,T) 等）
            # ════════════════════════════════════════════════════════════
            # 限定只做维度适配的字段（状态向量类）
            _state_vector_keys = {
                "state", "brain_state", "hidden_state", "cognitive_input",
                "latent_state", "cognitive_state", "sensory", "perception",
                "input", "target", "target_state", "expected_output",
                "next_state", "next_brain_state", "next_hidden_state",
                "action", "action_values", "reward", "done",
                "memory", "memory_batch", "consolidation_input",
                "thalamus_input", "knowledge_query", "decision_input",
                "generative_input", "recursive_input",
                "premise", "hypothesis", "query", "key", "value",
                "emotion_input", "dream_content",
            }
            if expected_dim is not None and expected_dim > 0:
                for key in _state_vector_keys:
                    val = normalized.get(key)
                    if not isinstance(val, torch.Tensor):
                        continue
                    if val.dim() != 2:
                        continue  # 只处理 (B, dim) 状态向量
                    last_dim = val.size(-1)
                    if last_dim == expected_dim:
                        continue
                    if last_dim < expected_dim:
                        pad_size = expected_dim - last_dim
                        pad_tensor = torch.zeros(
                            val.size(0), pad_size,
                            dtype=val.dtype, device=val.device,
                        )
                        normalized[key] = torch.cat([val, pad_tensor], dim=-1)
                    elif last_dim > expected_dim:
                        normalized[key] = val[:, :expected_dim]

            # ════════════════════════════════════════════════════════════
            # 3. [P204] 从共享潜空间补齐 wiring.input_sources（打破训练孤岛）
            #    完全由配置驱动：遍历该脑区声明的 input_sources，
            #    如果 batch 中没有该字段，则从 SharedLatentSpace 读取上游脑区的输出。
            #    不硬编码任何 source 名，全部来自 yaml 的 wiring.input_sources。
            # ════════════════════════════════════════════════════════════
            input_sources = getattr(self, "_wiring_input_sources", None)
            if input_sources:
                try:
                    from common.L3_0_base.base.trainer.brain_region_base import (
                        SharedLatentSpace,
                    )
                    for source in input_sources:
                        if not isinstance(source, str):
                            continue
                        # 仅在 batch 缺失该字段时才从共享空间补齐
                        if source in normalized:
                            continue
                        shared_val = SharedLatentSpace.get_latent(source)
                        if isinstance(shared_val, torch.Tensor):
                            normalized[source] = shared_val
                            logger.debug(
                                "脑区 %s 从共享潜空间补齐 input_source=%s",
                                region_name, source,
                            )
                except Exception as e:
                    logger.debug("_normalize_batch_dict 操作失败: %s", e)  # L8 静默降级

            # ════════════════════════════════════════════════════════════
            # 4. [P204] 将上游 input_sources 拼接到 brain_state（打破训练孤岛）
            #    很多脑区的 train_step 只读取 brain_state，不读取 input_sources
            #    声明的具体字段。为确保上游输出能流入下游计算图，把所有
            #    input_sources 中存在的 2D tensor 拼接到 brain_state 末尾。
            #    完全由配置驱动，不硬编码字段名。
            # ════════════════════════════════════════════════════════════
            if input_sources:
                try:
                    upstream_parts = []
                    for source in input_sources:
                        if not isinstance(source, str):
                            continue
                        v = normalized.get(source)
                        if isinstance(v, torch.Tensor) and v.dim() == 2:
                            upstream_parts.append(v)
                    if upstream_parts:
                        base_state = normalized.get("brain_state")
                        if isinstance(base_state, torch.Tensor) and base_state.dim() == 2:
                            # 对齐 batch size
                            bs = base_state.size(0)
                            # 上游拼接到开头，避免下游脑区 slice 前 N 维时丢失上游信息
                            aligned = []
                            for p in upstream_parts:
                                if p.size(0) != bs:
                                    if p.size(0) > bs:
                                        p = p[:bs]
                                    else:
                                        p = p.repeat((bs + p.size(0) - 1) // p.size(0), 1)[:bs]
                                aligned.append(p)
                            aligned.append(base_state)
                            try:
                                merged = torch.cat(aligned, dim=-1)
                                normalized["brain_state"] = merged
                                # 同步更新所有 state 别名字段，确保脑区无论取哪个
                                # 别名（brain_state/cognitive_input/hidden_state 等）
                                # 都能获得包含上游信息的拼接结果
                                for alias in ("brain_state", "hidden_state",
                                              "cognitive_input", "latent_state",
                                              "cognitive_state", "sensory",
                                              "perception", "input"):
                                    if alias in normalized:
                                        normalized[alias] = merged
                                logger.debug(
                                    "脑区 %s 拼接 %d 个上游 source 到 brain_state 开头 (dim %d→%d)",
                                    region_name, len(upstream_parts),
                                    base_state.size(-1), merged.size(-1),
                                )
                            except Exception as e:
                                logger.debug("_normalize_batch_dict 操作失败: %s", e)  # 维度不兼容时跳过
                except Exception as e:
                    logger.debug("_normalize_batch_dict 操作失败: %s", e)  # L8 静默降级

            # ════════════════════════════════════════════════════════════
            # 5. [P206] 设备自动迁移 — 模型参数可能在 XPU/GPU（OpenVINO 加速），
            #    但 batch 张量在 CPU。自动将 batch 中所有张量移到模型参数
            #    所在设备，避免 "Expected all tensors to be on the same device" 错误。
            # ════════════════════════════════════════════════════════════
            try:
                _first_param = next(self.parameters())
                _target_device = _first_param.device
                if _target_device.type != "cpu":
                    for _k, _v in list(normalized.items()):
                        if isinstance(_v, torch.Tensor) and _v.device.type != _target_device.type:
                            normalized[_k] = _v.to(_target_device)
            except (StopIteration, AttributeError, RuntimeError) as e:
                logger.debug("_normalize_batch_dict 操作失败: %s", e)  # 无参数的模块或参数访问失败，跳过设备迁移

            return normalized

        instance._normalize_batch_dict = types.MethodType(
            _normalize_batch_dict, instance,
        )
        logger.debug("脑区 %s: 绑定 _normalize_batch_dict", region_name)

    def _bind_shared_latent(self, instance: Any, region_name: str) -> None:
        """[P204] 为脑区实例绑定共享潜空间读写能力（配置驱动，无硬编码）

        写入 key 来源（完全由 wiring.output_targets 配置决定）：
          - region_name（脑区自身名，作为默认 key）
          - 该脑区 yaml 中 wiring.output_targets 声明的每个 target 名
          例如 auditory 的 output_targets=[auditory_latent]，则写入时
          同时用 "auditory" 和 "auditory_latent" 作为 key。

        读取时，下游脑区根据自身 wiring.input_sources 声明的 source 名
        从 SharedLatentSpace 中查找对应 key，从而形成配置驱动的跨脑区连接。

        L8：所有操作静默降级，不影响原有训练逻辑。
        """
        import types
        import torch

        # 写入 key 集合：region_name + 所有 output_targets（配置驱动，无硬编码）
        output_targets = list(getattr(instance, "_wiring_output_targets", []) or [])
        write_keys = [region_name] + [t for t in output_targets if isinstance(t, str)]

        def read_shared_latent(self, key: str):
            """读取共享潜空间（返回原图上的 tensor，梯度可流动）"""
            from common.L3_0_base.base.trainer.brain_region_base import SharedLatentSpace
            return SharedLatentSpace.get_latent(key)

        def write_shared_latent(self, key: str, tensor):
            """写入共享潜空间（保留计算图，不 detach）"""
            from common.L3_0_base.base.trainer.brain_region_base import SharedLatentSpace
            if isinstance(tensor, torch.Tensor):
                SharedLatentSpace.set_latent(key, tensor)

        def _write_to_all_keys(self, latent: torch.Tensor) -> None:
            """将同一个 latent 写入所有配置声明的 output_target key"""
            for key in write_keys:
                write_shared_latent(self, key, latent)

        def try_write_shared_latent_from_output(self, output) -> None:
            """尝试从 train_step/forward 输出中提取 latent 并写入共享空间

            自动探测输出结构：
              - TrainStepResult: 优先取 hidden_states，其次 logits
              - Tensor (dim>=2): 直接写入；0D/1D 自动 unsqueeze 到 2D
              - tuple/list: 递归查找第一个 dim>=1 的 Tensor
              - dict: 取 loss 以外的第一个 dim>=1 的 Tensor 值
            L8：任何异常静默跳过。
            """
            import torch

            def _ensure_2d(t):
                """确保 tensor 至少 2D（0D/1D unsqueeze）"""
                if not isinstance(t, torch.Tensor):
                    return None
                while t.dim() < 2:
                    t = t.unsqueeze(0)
                return t

            try:
                latent = None
                # 1. TrainStepResult
                if hasattr(output, 'hidden_states') and output.hidden_states is not None:
                    hs = output.hidden_states
                    if isinstance(hs, torch.Tensor):
                        latent = _ensure_2d(hs)
                    elif isinstance(hs, (tuple, list)) and len(hs) > 0:
                        for item in hs:
                            if isinstance(item, torch.Tensor):
                                latent = _ensure_2d(item)
                                break
                if latent is None and hasattr(output, 'logits') and output.logits is not None:
                    lg = output.logits
                    if isinstance(lg, torch.Tensor):
                        latent = _ensure_2d(lg)
                # 2. 纯 Tensor
                if latent is None and isinstance(output, torch.Tensor):
                    latent = _ensure_2d(output)
                # 3. tuple/list
                if latent is None and isinstance(output, (tuple, list)):
                    for item in output:
                        if isinstance(item, torch.Tensor):
                            latent = _ensure_2d(item)
                            break
                # 4. dict
                if latent is None and isinstance(output, dict):
                    for k, v in output.items():
                        if k != "loss" and isinstance(v, torch.Tensor):
                            latent = _ensure_2d(v)
                            break
                if latent is not None:
                    _write_to_all_keys(self, latent)
            except Exception as e:
                logger.debug("try_write_shared_latent_from_output 操作失败: %s", e)  # L8 静默降级

        instance.read_shared_latent = types.MethodType(read_shared_latent, instance)
        instance.write_shared_latent = types.MethodType(write_shared_latent, instance)
        instance._try_write_shared_latent_from_output = types.MethodType(
            try_write_shared_latent_from_output, instance,
        )
        instance._shared_latent_write_keys = write_keys
        logger.debug(
            "脑区 %s: 绑定共享潜空间读写 (write_keys=%s)",
            region_name, write_keys,
        )

    def _wrap_return_value(self, instance: Any, region_name: str) -> None:
        """包装标准签名 train_step 的返回值（P204）

        有些脑区 train_step(batch, global_step) 签名正确，但返回值不是 TrainStepResult：
        - 返回 dict → 包装为 TrainStepResult
        - 返回 tuple(loss, metrics) → 包装为 TrainStepResult
        - 返回 tensor → 包装为 TrainStepResult

        仅当返回值不是 TrainStepResult 时才包装。
        """
        import types

        # 获取原始方法引用（类级别）
        original_method = type(instance).train_step

        def _wrapped_train_step(self, batch, global_step):
            """P204 返回值包装器 — 调用原始 train_step 并规范返回值为 TrainStepResult"""
            from common.L3_0_base.base.trainer.trainable_component import TrainStepResult
            import torch

            result = original_method(self, batch, global_step)

            # 已经是 TrainStepResult → 直接返回
            if isinstance(result, TrainStepResult):
                return result

            # dict → TrainStepResult
            if isinstance(result, dict):
                loss_val = result.get("loss", result.get("total_loss", 0.0))
                if not isinstance(loss_val, torch.Tensor):
                    loss_val = torch.tensor(float(loss_val), requires_grad=True)
                metrics = {k: v for k, v in result.items()
                          if isinstance(v, (int, float)) and k != "loss"}
                return TrainStepResult(loss=loss_val, metrics=metrics)

            # tuple(loss, metrics) → TrainStepResult
            if isinstance(result, tuple) and len(result) >= 1:
                loss = result[0]
                metrics = result[1] if len(result) >= 2 and isinstance(result[1], dict) else {}
                if not isinstance(loss, torch.Tensor):
                    loss = torch.tensor(float(loss), requires_grad=True)
                return TrainStepResult(loss=loss, metrics=metrics)

            # tensor → TrainStepResult
            if isinstance(result, torch.Tensor):
                return TrainStepResult(loss=result, metrics={})

            # 其他：零loss
            return TrainStepResult(loss=torch.tensor(0.0, requires_grad=True))

        instance.train_step = types.MethodType(_wrapped_train_step, instance)
        logger.debug("脑区 %s: 包装 train_step 返回值为 TrainStepResult", region_name)

    def _bind_infer_method(self, instance: Any, region_name: str) -> None:
        """为实例绑定统一推理接口 infer(batch)（P204）

        infer(batch) 在 torch.no_grad() 上下文中调用脑区前向，
        自动从 batch 提取适当输入，适配不同脑区的 forward/predict/encode 接口。
        """
        import types

        _region = region_name
        # 绑定时就探测好 expected_dim，避免 _infer 内部重复探测遗漏字段
        _exp_dim = self._detect_expected_dim(instance, region_name)

        def _infer(self, batch: dict):
            """P204 统一推理接口 — no_grad + 自动输入提取"""
            import torch
            import numpy as np
            import inspect

            # 规范化 batch（字段别名 + 维度自适应）
            if hasattr(self, "_normalize_batch_dict"):
                batch = self._normalize_batch_dict(batch, _exp_dim, _region)

            with torch.no_grad():
                # 策略1: 调用 forward，自动提取输入
                if hasattr(self, "forward") and callable(self.forward):
                    input_tensor = self._extract_infer_input(batch, _region)
                    # [P207] 修复：检测 forward 签名，支持多参数 forward
                    try:
                        _fwd_sig = inspect.signature(self.forward)
                        _fwd_params = list(_fwd_sig.parameters.values())
                        _required = [p for p in _fwd_params
                                     if p.default is inspect.Parameter.empty
                                     and p.kind not in (inspect.Parameter.VAR_POSITIONAL,
                                                        inspect.Parameter.VAR_KEYWORD)
                                     and p.name != "self"]
                    except (ValueError, TypeError):
                        _required = []

                    if len(_required) <= 1 and input_tensor is not None:
                        try:
                            result = self.forward(input_tensor)
                            if result is not None:
                                return result
                        except Exception as e:
                            logger.debug("_infer 操作失败: %s", e)

                    if len(_required) <= 1:
                        # forward 接受 dict 输入的情况
                        try:
                            result = self.forward(batch)
                            if result is not None:
                                return result
                        except Exception as e:
                            logger.debug("_infer 操作失败: %s", e)
                    else:
                        # [P207] 多参数 forward：按参数名从 batch 提取
                        try:
                            _fwd_kwargs = {}
                            _fallback = input_tensor if input_tensor is not None else \
                                batch.get("state") or batch.get("brain_state")
                            for p in _required:
                                pname = p.name
                                if pname in batch and isinstance(batch[pname], torch.Tensor):
                                    _v_infer = batch[pname]
                                    # [P207] 修复：action 维度校验
                                    if pname in ("action", "act", "move"):
                                        _adim_i = 16
                                        _cfg_ai = getattr(self, "config", None)
                                        if _cfg_ai is not None:
                                            _ad_i = getattr(_cfg_ai, "action_dim", None)
                                            if isinstance(_ad_i, int) and _ad_i > 0:
                                                _adim_i = _ad_i
                                        if _adim_i == 16:
                                            _sad_i = getattr(self, "action_dim", None)
                                            if isinstance(_sad_i, int) and _sad_i > 0:
                                                _adim_i = _sad_i
                                        _bs_i = _fallback.shape[0] if _fallback.dim() >= 2 else 1
                                        if _v_infer.dim() >= 2 and _v_infer.size(-1) != _adim_i:
                                            _v_infer = torch.randn(_bs_i, _adim_i)
                                        elif _v_infer.dim() == 1 and _v_infer.size(-1) != _adim_i:
                                            _v_infer = torch.randn(_bs_i, _adim_i)
                                    # [P207] 修复：visual_obs 维度校验
                                    elif pname in ("visual_obs", "observation", "obs", "input", "x"):
                                        _vdim_i = None
                                        _cfg_vi = getattr(self, "config", None)
                                        if _cfg_vi is not None:
                                            _vdim_i = getattr(_cfg_vi, "visual_dim", None)
                                        if _vdim_i is None:
                                            _vdim_i = getattr(self, "visual_dim", None)
                                        if _vdim_i is not None and isinstance(_vdim_i, int) \
                                                and _v_infer.size(-1) < _vdim_i:
                                            _v_infer = torch.nn.functional.pad(
                                                _v_infer, (0, _vdim_i - _v_infer.size(-1)))
                                    _fwd_kwargs[pname] = _v_infer
                                elif pname in ("visual_obs", "observation", "obs", "input", "x"):
                                    _vdim = getattr(self, "visual_dim", None)
                                    _cfg = getattr(self, "config", None)
                                    if _cfg is not None:
                                        _vdim = getattr(_cfg, "visual_dim", _vdim)
                                    if _vdim and _fallback.size(-1) < _vdim:
                                        _fwd_kwargs[pname] = torch.nn.functional.pad(
                                            _fallback, (0, _vdim - _fallback.size(-1)))
                                    else:
                                        _fwd_kwargs[pname] = _fallback
                                elif pname in ("action", "act", "move"):
                                    _act = batch.get("action")
                                    _adim = 16
                                    _cfg2 = getattr(self, "config", None)
                                    if _cfg2 is not None:
                                        _ad = getattr(_cfg2, "action_dim", None)
                                        if isinstance(_ad, int) and _ad > 0:
                                            _adim = _ad
                                    if _adim == 16:
                                        _sad = getattr(self, "action_dim", None)
                                        if isinstance(_sad, int) and _sad > 0:
                                            _adim = _sad
                                    _bs = _fallback.shape[0] if _fallback.dim() >= 2 else 1
                                    if not isinstance(_act, torch.Tensor) or \
                                            (_act.dim() >= 2 and _act.size(-1) != _adim) or \
                                            (_act.dim() == 1 and _act.size(-1) != _adim):
                                        _act = torch.randn(_bs, _adim)
                                    _fwd_kwargs[pname] = _act
                                elif pname in ("cognitive_state", "hidden_state", "brain_state"):
                                    _cs = batch.get(pname)
                                    if not isinstance(_cs, torch.Tensor):
                                        _cs = _fallback
                                    _fwd_kwargs[pname] = _cs
                                else:
                                    _fwd_kwargs[pname] = _fallback
                            result = self.forward(**_fwd_kwargs)
                            if result is not None:
                                return result
                        except Exception as e:
                            logger.debug("_infer 操作失败: %s", e)

                # 策略1b: 调用 forward_tensor（如 thalamus 的单张量接口）
                if hasattr(self, "forward_tensor") and callable(self.forward_tensor):
                    input_tensor = self._extract_infer_input(batch, _region)
                    if input_tensor is not None:
                        try:
                            result = self.forward_tensor(input_tensor)
                            if result is not None:
                                return result
                        except Exception as e:
                            logger.debug("_infer 操作失败: %s", e)

                # 策略1c: 调用 step（如 BaseWorldModel 子类未实现 forward 时）
                if hasattr(self, "step") and callable(self.step):
                    input_tensor = self._extract_infer_input(batch, _region)
                    if input_tensor is not None:
                        try:
                            result = self.step(input_tensor)
                            if result is not None:
                                return result
                        except Exception as e:
                            logger.debug("_infer 操作失败: %s", e)

                # 策略2: 调用 predict
                if hasattr(self, "predict") and callable(self.predict):
                    input_tensor = self._extract_infer_input(batch, _region)
                    if input_tensor is not None:
                        try:
                            return self.predict(input_tensor)
                        except Exception as e:
                            logger.debug("_infer 操作失败: %s", e)

                # 策略3: 调用 encode（numpy 接口，如 world_model）
                if hasattr(self, "encode") and callable(self.encode):
                    for key in ("observation", "image", "vision_batch", "images"):
                        val = batch.get(key)
                        if isinstance(val, torch.Tensor):
                            try:
                                np_input = val.cpu().numpy()
                                # (B, C, H, W) → 取第一张 → (C, H, W) → (H, W, C)
                                if np_input.ndim == 4:
                                    np_input = np_input[0]  # (C, H, W)
                                if np_input.ndim == 3 and np_input.shape[0] in (1, 3, 4):
                                    np_input = np.transpose(np_input, (1, 2, 0))  # (H, W, C)
                                return self.encode(np_input)
                            except Exception as e:
                                logger.debug("_infer 操作失败: %s", e)

                # 策略4: 调用 encode_numpy
                if hasattr(self, "encode_numpy") and callable(self.encode_numpy):
                    for key in ("image", "vision_batch", "images", "observation"):
                        val = batch.get(key)
                        if isinstance(val, torch.Tensor):
                            try:
                                np_input = val.cpu().numpy()
                                if np_input.ndim == 4 and np_input.shape[0] <= 4:
                                    np_input = np_input[0]
                                if np_input.ndim == 3 and np_input.shape[-1] in (1, 3, 4):
                                    np_input = np.transpose(np_input, (2, 0, 1))
                                return self.encode_numpy(np_input)
                            except Exception as e:
                                logger.debug("_infer 操作失败: %s", e)

                # 策略5: 调用 generate（生成模型/语言模型）
                if hasattr(self, "generate") and callable(self.generate):
                    # 语言模型需要 input_ids
                    input_ids = batch.get("input_ids")
                    if isinstance(input_ids, torch.Tensor):
                        try:
                            return self.generate(input_ids)
                        except Exception as e:
                            logger.debug("_infer 操作失败: %s", e)
                    # 视觉生成模型
                    try:
                        return self.generate(num_frames=4, mode="image")
                    except Exception as e:
                        logger.debug("_infer 操作失败: %s", e)

                return None

        def _extract_infer_input(self, batch: dict, region_name: str):
            """从 batch 提取推理输入张量

            按脑区类型精确映射输入字段，避免统一取 state 导致维度不匹配。
            """
            import torch

            # ════════════════════════════════════════════════════════════
            # 1. 特定脑区精确字段映射（最高优先级）
            # ════════════════════════════════════════════════════════════
            # 情绪脑区: emotion_input
            if "amygdala" in region_name or "emotion" in region_name:
                for k in ("emotion_input", "emotion_batch"):
                    v = batch.get(k)
                    if isinstance(v, torch.Tensor) and v.dim() >= 2:
                        return v

            # 梦境脑区: dream_content
            if "dream" in region_name:
                v = batch.get("dream_content")
                if isinstance(v, torch.Tensor) and v.dim() >= 2:
                    return v

            # 睡眠巩固脑区: consolidation_input
            if "sleep" in region_name:
                for k in ("consolidation_input", "memory_batch", "memory"):
                    v = batch.get(k)
                    if isinstance(v, torch.Tensor) and v.dim() >= 2:
                        return v

            # 语言脑区: input_ids (LongTensor)
            if "language" in region_name:
                v = batch.get("input_ids")
                if isinstance(v, torch.Tensor):
                    return v

            # 知识脑区: knowledge_query
            if "knowledge" in region_name:
                v = batch.get("knowledge_query")
                if isinstance(v, torch.Tensor) and v.dim() >= 2:
                    return v

            # 递归意识脑区: recursive_input
            if "recursive" in region_name:
                v = batch.get("recursive_input")
                if isinstance(v, torch.Tensor) and v.dim() >= 2:
                    return v

            # 世界模型脑区: observation
            if "world" in region_name:
                v = batch.get("observation")
                if isinstance(v, torch.Tensor):
                    return v

            # ════════════════════════════════════════════════════════════
            # 2. 按模态类型映射（次优先级）
            # ════════════════════════════════════════════════════════════
            vision_keys = ("vision_batch", "images", "image", "observation")
            audio_keys = ("audio_batch", "mel_spectrogram", "waveform")
            state_keys = ("state", "brain_state", "hidden_state", "cognitive_input",
                          "sensory", "perception", "input")

            # 音频类脑区（必须先于视觉判断）
            if "auditory" in region_name:
                for k in audio_keys:
                    v = batch.get(k)
                    if isinstance(v, torch.Tensor):
                        return v

            # 视觉/感官类脑区
            if any(k in region_name for k in ("vision", "sensory")):
                for k in vision_keys:
                    v = batch.get(k)
                    if isinstance(v, torch.Tensor):
                        return v

            # 状态类脑区（大多数）
            for k in state_keys:
                v = batch.get(k)
                if isinstance(v, torch.Tensor) and v.dim() >= 2:
                    return v

            # 通用：取第一个 2D+ tensor
            for v in batch.values():
                if isinstance(v, torch.Tensor) and v.dim() >= 2:
                    return v

            return None

        instance.infer = types.MethodType(_infer, instance)
        instance._extract_infer_input = types.MethodType(_extract_infer_input, instance)
        logger.debug("脑区 %s: 绑定统一推理接口 infer(batch)", region_name)
