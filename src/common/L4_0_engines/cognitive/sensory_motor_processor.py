# -*- coding: utf-8 -*-
"""
SensoryMotorProcessor — 感觉-运动处理器（独立类）

来源：从 src/whole_brain/assembler/_sensory_motor_mixin.py 中的 SensoryMotorMixin 提取并改造。

改造内容：
  - 由混入类(Mixin)改为独立类，不再依赖 self.xxx 隐式属性。
  - 通过构造函数参数接收 registry（组件注册表）和 auto_trainables（自动训练组件字典）。
  - `self._reg` 通过 __init__ 参数 `registry` 注入。
  - `self._auto_trainables` 通过 __init__ 参数 `auto_trainables` 注入，默认 {}。
  - 原先通过 `getattr(self, "_last_eci", 0.5)` 获取的意识指标 ECI，
    改为从 state 字典中读取：`state.get("consciousness_metrics", {}).get("eci", 0.5)`。
  - 原 hasattr(self, "_reg") 守卫简化为 self._reg is not None。
  - 原 hasattr(self, "_auto_trainables") 守卫简化为 self._auto_trainables 真值检查。
  - 不修改任何算法逻辑。

包含方法：
  - _compute_stimulus_intensity: 计算输入刺激强度
  - _compute_modality_intensities: 计算各模态独立刺激强度
  - _route_modalities: 多模态路由分发到对应编码器
  - _fuse_multimodal_subspace: 跨模态注意力对齐融合
  - _drive_motor_from_input: 通用运动驱动
  - _touch_motor_closed_loop: 触觉-运动闭环训练
"""

from __future__ import annotations

import logging
import math
from typing import Dict, Any, Optional, List

import numpy as np
import torch

_logger = logging.getLogger("dynamic_brain_assembly")


class SensoryMotorProcessor:
    """感觉-运动处理器：刺激计算、模态路由、多模态融合、运动驱动。

    独立类，通过构造函数注入 registry 和 auto_trainables 依赖。
    """

    def __init__(self, registry=None, auto_trainables=None):
        self._reg = registry
        self._auto_trainables = auto_trainables or {}

    def _compute_stimulus_intensity(self, input_data: Dict[str, Any]) -> float:
        """P2-6: 计算输入刺激强度
        
        根据输入数据的 L2 范数计算整体刺激强度，归一化到 [0, 1]
        """
        import numpy as np
        
        if not input_data:
            return 0.0
        
        total_norm = 0.0
        count = 0
        for v in input_data.values():
            if v is None:
                continue
            try:
                if isinstance(v, np.ndarray):
                    norm = float(np.linalg.norm(v))
                    total_norm += norm
                    count += 1
                else:
                    try:
                        import torch
                        if isinstance(v, torch.Tensor):
                            norm = float(v.norm().item())
                            total_norm += norm
                            count += 1
                    except Exception as e:
                        _logger.warning("_compute_stimulus_intensity 执行失败: %s", e)
            except Exception as e:
                _logger.warning("_compute_stimulus_intensity 执行失败: %s", e)
        
        if count == 0:
            return 0.0

        avg_norm = total_norm / count
        # P32-2: 复用模态独立强度（触觉已用 tanh(norm/2) 适配低维度向量）
        # 避免纯触觉输入时 avg_norm≈1.5 导致 tanh(0.015)≈0.015 的失效问题
        # 取各模态独立强度的最大值作为总刺激强度，确保任一模态强刺激都能被感知
        mod_intensities = self._compute_modality_intensities(input_data)
        if mod_intensities:
            max_mod_intensity = max(mod_intensities.values())
            avg_mod_intensity = sum(mod_intensities.values()) / len(mod_intensities)
            # 取 max 和 avg 的加权：既反映最强模态，也反映整体激活
            combined = 0.7 * max_mod_intensity + 0.3 * avg_mod_intensity
            return float(max(0.0, min(1.0, combined)))
        # fallback: 原 tanh 逻辑
        import math
        intensity = math.tanh(avg_norm / 100.0)
        return float(max(0.0, intensity))

    def _compute_modality_intensities(self, input_data: Dict[str, Any]) -> Dict[str, float]:
        """Phase 5.2: 计算每个输入模态的独立刺激强度
        
        用于双眼竞争等需要独立通道的场景。
        
        Returns:
            {modality: intensity} 字典
        """
        import numpy as np
        
        if not input_data:
            return {}
        
        modality_intensities = {}
        for mod, v in input_data.items():
            if v is None:
                modality_intensities[mod] = 0.0
                continue
            try:
                if isinstance(v, np.ndarray):
                    norm = float(np.linalg.norm(v))
                    # P32-2: 触觉模态使用独立尺度（向量维度小，norm 通常 1-3）
                    # 视觉/听觉 norm 可达几百到几千，触觉仅 1-3，统一除 100 会让触觉几乎为 0
                    import math
                    mod_lower = mod.lower()
                    if mod_lower in ("touch", "tactile"):
                        # 触觉：norm=1→0.46, norm=2→0.76, norm=3→0.91
                        modality_intensities[mod] = math.tanh(norm / 2.0)
                    else:
                        modality_intensities[mod] = math.tanh(norm / 100.0)
                else:
                    try:
                        import torch
                        if isinstance(v, torch.Tensor):
                            norm = float(v.norm().item())
                            import math
                            mod_lower = mod.lower()
                            if mod_lower in ("touch", "tactile"):
                                modality_intensities[mod] = math.tanh(norm / 2.0)
                            else:
                                modality_intensities[mod] = math.tanh(norm / 100.0)
                        else:
                            modality_intensities[mod] = 0.0
                    except Exception as e:
                        _logger.warning("_compute_modality_intensities 执行失败: %s", e)
                        modality_intensities[mod] = 0.0
            except Exception as e:
                _logger.warning("_compute_modality_intensities 执行失败: %s", e)
                modality_intensities[mod] = 0.0

        return modality_intensities

    def _route_modalities(self, input_data: Dict[str, Any], state: Dict[str, Any]):
        """Phase 6: 多模态路由 — 将各模态输入分发到对应编码器。

        将原始输入（text/vision/audio/touch）通过注册表中对应的编码器，
        生成编码后的特征向量，写入 state 供下游组件使用。

        路由规则：
          - text → language_system / wernicke 相关组件
          - vision → vision_encoder
          - audio → audio_encoder
          - touch → touch_encoder
        """
        import numpy as np
        import torch

        if not input_data:
            return

        # 模态 → 注册表组件名映射
        modality_encoder_map = {
            "text": ["language_understanding_hub", "hermes_transformer"],
            "vision": ["vision_encoder", "real_time_vision_encoder"],
            "audio": ["audio_encoder"],
            "touch": ["touch_encoder"],
        }

        for modality, encoder_names in modality_encoder_map.items():
            raw_input = input_data.get(modality)
            if raw_input is None:
                continue

            # 转为 tensor
            if isinstance(raw_input, np.ndarray):
                tensor_input = torch.from_numpy(raw_input).float()
            elif isinstance(raw_input, torch.Tensor):
                tensor_input = raw_input.float()
            else:
                continue

            # 尝试找到对应的编码器并执行前向
            for enc_name in encoder_names:
                instance = None
                # 从注册表预加载中找（[P594] verify_only 装配无预加载 → 懒加载兜底）
                if self._reg is not None:
                    instance = self._reg.get_preloaded(enc_name)
                    if instance is None:
                        instance = self._reg.create_instance(enc_name)
                # 从 _auto_trainables 中找
                if instance is None and self._auto_trainables:
                    entry = self._auto_trainables.get(f"reg_{enc_name}")
                    if entry:
                        instance = entry.get("instance")

                if instance is None:
                    continue

                try:
                    # 调用编码器 forward
                    encoded = instance(tensor_input) if hasattr(instance, "forward") else None
                    if encoded is not None:
                        if isinstance(encoded, torch.Tensor):
                            state[f"{modality}_encoded"] = encoded.detach().cpu().numpy()
                        elif isinstance(encoded, np.ndarray):
                            state[f"{modality}_encoded"] = encoded
                        # 保留 tensor 版本供训练使用
                        if isinstance(encoded, torch.Tensor):
                            state[f"{modality}_encoded_tensor"] = encoded
                except Exception as e:
                    _logger.debug("模态路由 %s → %s 失败: %s", modality, enc_name, e)

    def _fuse_multimodal_subspace(self, state: Dict[str, Any]) -> Optional[Any]:
        """Phase 7: 统一融合策略 — 将各模态编码接入 UniversalSubspace 做跨模态对齐。

        替代旧的 fuse_mean 简单平均，使用 UniversalSubspace 的 MultiheadAttention
        做真正的跨模态注意力融合。

        流程：
          1. 收集 state 中所有 {modality}_encoded_tensor
          2. 映射到 SubspaceType
          3. 调用 UniversalSubspace.fuse_multimodal 做跨模态对齐
          4. 结果写入 state["fused_subspace"]
        """
        import torch

        # 找到 UniversalSubspace 实例
        subspace = None
        if self._auto_trainables:
            entry = self._auto_trainables.get("reg_universal_subspace")
            if entry:
                subspace = entry.get("instance")
        if subspace is None and self._reg is not None:
            subspace = self._reg.get_preloaded("universal_subspace")

        if subspace is None:
            return None

        try:
            from common.L1_0_definitions.types.neural.subspace_types import SubspaceType

            # 模态名 → SubspaceType 映射
            modality_map = {
                "vision": SubspaceType.VISUAL,
                "text": SubspaceType.TEXT,
                "audio": SubspaceType.AUDIO,
                "touch": SubspaceType.TOUCH,
            }

            # 收集各模态的编码 tensor
            features = {}
            for mod_name, subspace_type in modality_map.items():
                tensor_key = f"{mod_name}_encoded_tensor"
                encoded = state.get(tensor_key)
                if encoded is not None and isinstance(encoded, torch.Tensor):
                    features[subspace_type] = encoded

            # 也加入 text（从原始输入构造）
            if SubspaceType.TEXT not in features:
                text_raw = state.get("text")
                if text_raw is not None:
                    import numpy as np
                    if isinstance(text_raw, np.ndarray):
                        features[SubspaceType.TEXT] = torch.from_numpy(text_raw).float()
                    elif isinstance(text_raw, torch.Tensor):
                        features[SubspaceType.TEXT] = text_raw.float()

            if len(features) < 2:
                return None  # 少于 2 个模态不做融合

            # 调用 UniversalSubspace 跨模态融合
            fused = subspace.fuse_multimodal(features)
            state["fused_subspace"] = fused

            return fused
        except Exception as e:
            _logger.debug("多模态子空间融合失败: %s", e)
            return None

    def _drive_motor_from_input(self, state: Dict[str, Any],
                                input_tensor: torch.Tensor,
                                source: str = "touch") -> Optional[Dict[str, Any]]:
        """P32-2 L3-4: 通用运动驱动（从任意感觉输入产生运动输出）

        支持触觉、视觉、听觉等多模态输入驱动运动皮层，
        模拟生物体的定向反射和跨模态运动反应。
        """
        import torch
        import numpy as np

        # 找到运动皮层
        motor_cortex = None
        if self._auto_trainables:
            entry = self._auto_trainables.get("reg_motor_cortex")
            if entry:
                motor_cortex = entry.get("instance")
        if motor_cortex is None and self._reg is not None:
            motor_cortex = self._reg.get_preloaded("motor_cortex")

        if motor_cortex is None:
            return None

        try:
            # 展平输入
            input_flat = input_tensor.flatten().unsqueeze(0) if input_tensor.dim() == 1 else input_tensor

            # 尝试调用运动皮层 forward
            motor_output = None
            if hasattr(motor_cortex, "forward"):
                try:
                    motor_output = motor_cortex(input_flat)
                except TypeError as e:
                    _logger.warning("_drive_motor_from_input 执行失败: %s", e)
                    try:
                        motor_output = motor_cortex(input_flat, action_dim=4)
                    except Exception as e:
                        _logger.warning("_drive_motor_from_input 执行失败: %s", e)
                        motor_output = None

            if motor_output is None:
                return None

            # 意识状态调制 motor_output（改造：从 state 读取 ECI，而非 getattr self._last_eci）
            last_eci = float(state.get("consciousness_metrics", {}).get("eci", 0.5))
            eci_gain = 1.0 + 0.5 * max(0.0, min(1.0, last_eci))
            if isinstance(motor_output, torch.Tensor):
                motor_output = motor_output * eci_gain
                if last_eci < 0.3:
                    noise = torch.randn_like(motor_output) * (0.3 - last_eci) * 0.1
                    motor_output = motor_output + noise

            # 转换为 numpy 并存入 state
            if isinstance(motor_output, torch.Tensor):
                motor_np = motor_output.detach().cpu().numpy()
            elif isinstance(motor_output, dict):
                motor_np = motor_output.get("action") or motor_output.get("output")
                if isinstance(motor_np, torch.Tensor):
                    motor_np = motor_np.detach().cpu().numpy()
            else:
                motor_np = None

            if motor_np is not None:
                state["motor_output"] = motor_np
                input_norm = float(np.linalg.norm(input_tensor.detach().cpu().numpy()))
                motor_norm = float(np.linalg.norm(motor_np)) if isinstance(motor_np, np.ndarray) else 0.0
                loop_strength = (input_norm * motor_norm) / (input_norm + motor_norm + 1e-8)

                return {
                    "loop_active": True,
                    "input_dim": int(input_tensor.shape[-1]) if input_tensor.dim() > 0 else 0,
                    "motor_output_dim": int(motor_np.shape[-1]) if isinstance(motor_np, np.ndarray) and motor_np.ndim > 0 else 0,
                    "loop_strength": float(loop_strength),
                    "motor_source": source,
                }

            return None
        except Exception as e:
            _logger.debug("运动驱动失败(%s): %s", source, e)
            return None

    def _touch_motor_closed_loop(self, state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Phase 6 P2: 触觉-运动闭环训练。

        闭环流程：
          1. 触觉编码 → touch_encoded
          2. touch_encoded → 运动皮层规划 → motor_output
          3. motor_output → 反馈调制触觉感知（模拟"动作改变触觉输入"）

        这个闭环让触觉和运动皮层形成传感-执行回路，
        模拟生物体的"感知→行动→感知"循环。

        Returns:
            {"touch_encoded_dim": int, "motor_output_dim": int,
             "loop_active": bool} 或 None
        """
        import torch
        import numpy as np

        # 检查是否有触觉编码结果
        touch_encoded = state.get("touch_encoded_tensor")
        if touch_encoded is None:
            touch_np = state.get("touch_encoded")
            if touch_np is not None:
                touch_encoded = torch.from_numpy(touch_np).float() if isinstance(touch_np, np.ndarray) else None

        if touch_encoded is None:
            # P32-2 L3-4: 跨模态运动驱动（视觉/听觉刺激 → 定向反应）
            # 即使没有触觉输入，视觉/听觉刺激也能触发动机定向反应
            stimulus_intensity = float(state.get("stimulus_intensity", 0.0))
            if stimulus_intensity < 0.01:
                return None
            # 找视觉/听觉编码结果作为运动输入
            visual_encoded = None
            audio_encoded = None
            for k in ("vision_encoded", "visual_encoded", "image_encoded"):
                v = state.get(k)
                if v is not None:
                    visual_encoded = v
                    break
            for k in ("audio_encoded", "auditory_encoded", "sound_encoded"):
                a = state.get(k)
                if a is not None:
                    audio_encoded = a
                    break
            # 如果有视觉/听觉编码，用它们驱动运动皮层（模拟定向反射）
            multimodal_input = None
            if visual_encoded is not None:
                multimodal_input = visual_encoded
            elif audio_encoded is not None:
                multimodal_input = audio_encoded
            if multimodal_input is None:
                return None
            # 转换为 tensor
            if isinstance(multimodal_input, np.ndarray):
                multimodal_input = torch.from_numpy(multimodal_input).float()
            if not isinstance(multimodal_input, torch.Tensor):
                return None
            # 用跨模态输入驱动运动
            return self._drive_motor_from_input(state, multimodal_input, "crossmodal")

        # 找到运动皮层
        motor_cortex = None
        if self._auto_trainables:
            entry = self._auto_trainables.get("reg_motor_cortex")
            if entry:
                motor_cortex = entry.get("instance")
        if motor_cortex is None and self._reg is not None:
            motor_cortex = self._reg.get_preloaded("motor_cortex")

        if motor_cortex is None:
            return None

        try:
            # 调用通用运动驱动
            result = self._drive_motor_from_input(state, touch_encoded, "touch")
            if result is None:
                return None
            # 向后兼容：添加 touch_encoded_dim 字段
            result["touch_encoded_dim"] = result.get("input_dim", 0)
            return result
        except Exception as e:
            _logger.debug("触觉-运动闭环失败: %s", e)
            return None
