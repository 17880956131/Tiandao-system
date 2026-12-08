# -*- coding: utf-8 -*-
"""[P227] MotorCortex 发音参数接入 Mixin — 让训练好的 vocal_planner 真正驱动发声

事故背景（P227 专项文档）：
  P180 在 MotorCortex 中扩展了 vocal_planner 子网络并完成训练（18,640 参数），
  声明目标是「替代硬编码的 EmotionModulator 映射」；但 vocal_control() 仅在
  train_step() 内被调用，推理/TTS 链从未消费 vocal_params，导致硬编码谱参数表
  仍在驱动发声 —— 训练成果与发声链之间存在断点。

本 Mixin 职责（单一）：
  发声时把「全局认知态矢(64维) + 情感 one-hot(8维)」送入 MotorCortex.vocal_control，
  得到 16 维发音参数，再映射为 SAPI5 声学参数（rate/volume/voice/pitch），
  作为 _get_voice_params() 的最高优先级来源。

参数顺序（对齐 motor_cortex.vocal_control 训练序，16 维 [0,1]）：
  pitch, volume, speed, vocal_tension, tongue_x, tongue_y, lip_rounding,
  lip_protrusion, airflow, breathiness, brightness, roughness, vibrato_rate,
  vibrato_depth, articulation_rate, stress

依赖：
  - 配置 configs/model/cognitive/voice_self_modulation.yaml → vocal_motor_control 块（enabled 默认 false）
  - ComponentRegistry（common.L3_0_base.base.trainer.trainable_component）取 motor_cortex
  - ConsciousnessRegistry（common.L4_1_models.hilbert.registry）取全局态矢
  - EmotionModulator（common.L4_1_models.tts.emotion_modulator）做情感分档（不重造）

硬约束（L8）：
  配置关 / 取不到实例 / 态矢不可用 / 调用异常 → 一律返回 None，
  调用方保持原有音色来源，不 crash、零回归。

挂载方式（P168 Mixin 模式，主类仅加导入与继承，不向主类文件堆积新方法）：
  class StreamingTTS(VocalMotorParamMixin)
  本 Mixin 全惰性：无 __init__，不依赖主类构造链；torch/numpy 均局部导入。

创建时间：2026-09-11（P227）
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

__all__ = ["VocalMotorParamMixin"]

_VOCAL_PARAM_ORDER = (
    "pitch", "volume", "speed", "vocal_tension", "tongue_x", "tongue_y",
    "lip_rounding", "lip_protrusion", "airflow", "breathiness", "brightness",
    "roughness", "vibrato_rate", "vibrato_depth", "articulation_rate", "stress",
)


class VocalMotorParamMixin:
    """MotorCortex 发音参数 → SAPI5 声学参数（模型侧学习驱动，最高优先级）"""

    # ── 配置（惰性读取 + 缓存）──────────────────────────────────

    def _load_voice_yaml(self) -> Dict[str, Any]:
        """读取 configs/model/cognitive/voice_self_modulation.yaml 全文（惰性缓存，L8 缺省空 dict）"""
        cached = getattr(self, "_vmc_yaml_cache", None)
        if cached is not None:
            return cached
        data: Dict[str, Any] = {}
        try:
            import yaml
            path = ""
            try:
                from common.L3_0_base.config.config_router import (
                    get_config_path as _get_cfg)
                path = _get_cfg("voice_self_modulation", required=False) or ""
            except Exception as e:  # noqa: BLE001 — L8 路由不可用时回退直取
                logger.debug("_load_voice_yaml 执行失败: %s", e)
                path = ""
            if not path:
                root = os.path.abspath(
                    os.path.join(os.path.dirname(__file__), *([".."] * 4)))
                path = os.path.join(root, "configs", "voice_self_modulation.yaml")
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("VocalMotorParam: 配置加载失败(用缺省): %s", e)
        try:
            self._vmc_yaml_cache = data
        except Exception as e:  # noqa: BLE001
            logger.warning("_load_voice_yaml 执行失败: %s", e)
        return data

    # ── 实例检索（复用既有接口，不重造）────────────────────────

    def _get_motor_cortex_instance(self) -> Optional[Any]:
        """取已注册/预加载的 MotorCortex 实例（多路径兜底，失败 None）"""
        try:
            from common.L4_0_engines.infra.component_set.component_registry import (
                ComponentRegistry)
            inst = ComponentRegistry.get_instance().get_component_instance(
                "motor_cortex")
            if inst is not None:
                return inst
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("VocalMotorParam: ComponentRegistry 取 motor_cortex 失败: %s", e)
        try:
            from whole_brain.assembler.registry import get_component_registry
            inst = get_component_registry().get_preloaded("motor_cortex")
            if inst is None:  # [P594] verify_only 装配 → 懒加载兜底
                inst = get_component_registry().create_instance("motor_cortex")
            if inst is not None:
                return inst
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("VocalMotorParam: 预加载取 motor_cortex 失败: %s", e)
        return None

    # ── 态矢 → 情感标签（复用 EmotionModulator，不重造）─────────

    def _derive_emotion_label(self, vec: Any) -> str:
        """64 维实态矢 → 情感标签（能量/熵/相干 → _map_to_emotion）"""
        import numpy as np
        from common.L4_1_models.tts.emotion_modulator import EmotionModulator
        energy = float(np.clip(np.linalg.norm(vec) / 2.0, 0.0, 1.0))
        p = np.abs(vec) + 1e-12
        p = p / p.sum()
        entropy = -float((p * np.log(p)).sum()) / max(1e-9, float(np.log(len(p))))
        entropy = float(np.clip(entropy, 0.0, 1.0))
        coherence = float(np.clip(1.0 - entropy, 0.0, 1.0))
        emotion = EmotionModulator()._map_to_emotion(energy, coherence, entropy)
        return emotion.value if hasattr(emotion, "value") else str(emotion)

    # ── 主接口：vocal_params → SAPI5 声学参数 ──────────────────

    def _derive_vocal_motor_params(self) -> Optional[Dict[str, Any]]:
        """发声时消费 MotorCortex.vocal_control，返回 SAPI5 声学参数。

        Returns: {"emotion","rate","volume","voice","pitch","vocal_params",
                  "_source","_raw"} 或 None（L8：配置关/不可用/异常）
        """
        cfg = (self._load_voice_yaml().get("vocal_motor_control", {}) or {})
        if not bool(cfg.get("enabled", False)):
            return None
        try:
            import numpy as np
            import torch
            from common.L4_1_models.hilbert.registry import ConsciousnessRegistry

            motor = self._get_motor_cortex_instance()
            if motor is None or not hasattr(motor, "vocal_control"):
                return None

            gs = ConsciousnessRegistry.get_instance().global_space
            if gs is None:
                return None
            sv = getattr(gs, "_state_vec_param", None)
            if sv is None or sv.numel() == 0:
                return None

            vec = sv.data.detach().flatten().abs().float().cpu().numpy()
            state_dim = int(getattr(motor, "state_dim", 64))
            if vec.shape[0] < state_dim:
                vec = np.pad(vec, (0, state_dim - vec.shape[0]))
            else:
                vec = vec[:state_dim]

            emo_name = self._derive_emotion_label(vec)
            idx_map = cfg.get("emotion_index") or {}
            one_hot = torch.zeros(1, 8, dtype=torch.float32)
            idx = int(idx_map.get(emo_name, 0))
            if 0 <= idx < 8:
                one_hot[0, idx] = 1.0

            device = torch.device("cpu")
            try:
                device = next(motor.parameters()).device
            except Exception as e:  # noqa: BLE001
                logger.warning("_derive_vocal_motor_params 执行失败: %s", e)
            state_t = torch.from_numpy(vec).float().unsqueeze(0).to(device)
            emo_t = one_hot.to(device)
            with torch.no_grad():
                vp = motor.vocal_control(state_t, emo_t)
            vp = vp.detach().flatten().float().cpu().numpy()
            if vp.shape[0] < len(_VOCAL_PARAM_ORDER):
                return None

            rate_gain = float(cfg.get("rate_gain", 40.0))
            volume_floor = int(cfg.get("volume_floor", 30))
            pitch_gain = float(cfg.get("pitch_gain", 1.0))
            rate = int(np.clip((float(vp[2]) - 0.5) * 2.0 * rate_gain, -10, 10))
            volume = int(np.clip(float(vp[1]) * 100.0, volume_floor, 100.0))
            pitch = float(np.clip((float(vp[0]) - 0.5) * 2.0 * pitch_gain,
                                  -0.5, 0.5))

            sapi_map = (self._load_voice_yaml().get(
                "voice_self_modulation", {}) or {}).get("sapi_voice_map", {}) or {}
            voice = sapi_map.get(emo_name)

            logger.debug(
                "VocalMotorParam: motor_cortex 发声参数 emotion=%s rate=%d vol=%d",
                emo_name, rate, volume)
            return {
                "emotion": emo_name,
                "rate": rate,
                "volume": volume,
                "voice": voice,
                "pitch": pitch,
                "vocal_params": [round(float(v), 4) for v in vp.tolist()],
                "_source": "motor_cortex",
                "_raw": dict(zip(_VOCAL_PARAM_ORDER, [round(float(v), 4) for v in vp.tolist()])),
            }
        except Exception as e:  # noqa: BLE001 — L8 优雅降级
            logger.debug("VocalMotorParam: 降级(走原音色来源): %s", str(e)[:120])
            return None
