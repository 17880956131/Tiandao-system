# -*- coding: utf-8 -*-
"""补丁 P80-R2 — 音色自调制：认知状态 → 情感 → 声学参数（模型自己调音色）

用户诉求（2026-08-10）：
  "音色音调这些该怎么调节？它这块的参数由谁来调节，模型自己调。"

回答：音色参数由模型自己调——发声时从认知状态（Hilbert 态矢）读取
能量/相干性/熵 → 复用 EmotionModulator 情感分档与谱参数（不重造）→
映射为 SAPI5 声学参数（rate 语速 / volume 音量 / voice 音色）+ 波形
音调 DSP（pitch_shift，SAPI5 无原生音调参数）→ 交 AcousticLoopback
合成。模型"情绪状态 → 说话音色"全自动，零第三方。

硬约束：L8 认知状态不可用 → None（调用方走默认音色，不 crash）/
配置驱动 enabled 默认 false 零回归 / 复用 EmotionModulator 不重造 /
可审计（映射全显式，无黑盒）。
"""
from __future__ import annotations

import logging
import os
import time
from collections import Counter
from typing import Any, Dict, Optional

import numpy as np

from common.L3_0_base.base.singleton.singleton import BaseSingleton

_logger = logging.getLogger("VoiceSelfModulation")

try:
    import yaml  # 配置驱动（L8：缺 yaml 用缺省）
except Exception as e:  # noqa: BLE001
    _logger.warning("voice_self_modulation 执行失败: %s", e)
    yaml = None

_DEFAULT_VOICE = "Microsoft Huihui Desktop"


def _resolve_config_path() -> str:
    """路由优先解析配置路径（L8：路由不可用 → 回退 configs/ 直取，零回归）"""
    try:
        from common.L3_0_base.config.config_router import get_config_path as _get_cfg
        p = _get_cfg("voice_self_modulation", required=False)
        if p:
            return p
    except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
        _logger.debug("_resolve_config_path 执行失败: %s", e)
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))
    return os.path.join(root, "configs", "voice_self_modulation.yaml")


def _load_config() -> Dict[str, Any]:
    try:
        path = _resolve_config_path()
        if os.path.exists(path) and yaml is not None:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("voice_self_modulation", {}) or {})
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("音色自调制配置加载失败(用缺省): %s", e)
    return {}


class VoiceSelfModulation(BaseSingleton):
    """模型自调音色：认知状态（能量/相干/熵）→ 情感 → 声学参数（rate/volume/voice/pitch）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = bool(cfg.get("enabled", False))
        self.sapi_voice_map: Dict[str, str] = (cfg.get("sapi_voice_map") or {}) or {}
        self.default_voice = str(cfg.get("default_voice") or _DEFAULT_VOICE)
        self.rate_gain = float(cfg.get("rate_gain", 20.0))       # (speed-1)*gain→SAPI5 rate
        self.volume_floor = int(cfg.get("volume_floor", 30))
        self.last_ctl: Optional[Dict[str, Any]] = None
        self._stats: Dict[str, int] = {
            "derive": 0, "hit": 0, "degraded": 0}
        if self.ok:
            _logger.info("音色自调制激活: %d 情感音色档", len(self.sapi_voice_map))

    # ── 主接口：认知状态 → 音色参数 ──

    def derive_voice_ctl(self, core: Any = None) -> Optional[Dict[str, Any]]:
        """从 Hilbert 全局态矢推导音色参数（模型自己调音色）。

        状态量（可审计）：
          energy    = 态矢范数（0-1 归一化）        → 情感能量
          entropy   = 态矢概率分布香农熵（0-1 归一化）→ 认知散度
          coherence = 1 − entropy                   → 认知相干性
        情感分档复用 EmotionModulator._map_to_emotion（不重造）；
        谱参数复用 _SPECTRAL_EMOTIONS → SAPI5 rate/volume/voice + pitch DSP。

        Returns: {"emotion","rate","volume","voice","pitch",...} 或 None（L8）
        """
        if not self.ok:
            return None
        self._stats["derive"] += 1
        try:
            from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
            from common.L4_1_models.tts.emotion_modulator import EmotionModulator
            gs = ConsciousnessRegistry.get_instance().global_space
            if gs is None:
                return None
            sv = getattr(gs, "_state_vec_param", None)
            if sv is None or sv.numel() == 0:
                return None
            vec = sv.data.detach().flatten().abs().float().cpu().numpy()
            energy = float(np.clip(np.linalg.norm(vec) / 2.0, 0.0, 1.0))
            p = np.abs(vec) + 1e-12
            p = p / p.sum()
            entropy = -float((p * np.log(p)).sum()) / max(1e-9, np.log(len(p)))
            entropy = float(np.clip(entropy, 0.0, 1.0))
            coherence = float(np.clip(1.0 - entropy, 0.0, 1.0))

            emod = EmotionModulator()
            emotion = emod._map_to_emotion(energy, coherence, entropy)
            # _SPECTRAL_EMOTIONS 为模块级常量（非实例属性）
            from common.L4_1_models.tts.emotion_modulator import (
                _SPECTRAL_EMOTIONS)
            params = dict(_SPECTRAL_EMOTIONS[emotion])

            voice = self.sapi_voice_map.get(emotion.value, self.default_voice)
            rate = int(np.clip((params["speed"] - 1.0) * self.rate_gain, -10, 10))
            volume = int(np.clip(100.0 * (1.0 + params["volume_boost"]),
                                 self.volume_floor, 100.0))
            pitch = float(np.clip(params["pitch_shift"], -0.5, 0.5))
            ctl: Dict[str, Any] = {
                "emotion": emotion.value,
                "rate": rate, "volume": volume, "voice": voice, "pitch": pitch,
                "speed": params["speed"],
                "volume_boost": params["volume_boost"],
                "_energy": round(energy, 4),
                "_entropy": round(entropy, 4),
                "_coherence": round(coherence, 4),
                "_ts": time.time(),
            }
            self.last_ctl = ctl
            self._stats["hit"] += 1
            return ctl
        except Exception as e:  # noqa: BLE001 — L8 优雅降级
            self._stats["degraded"] += 1
            _logger.warning("音色自调制降级(用默认音色): %s", str(e)[:120])
            return None

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "VoiceSelfModulation (P80-R2 模型自调音色)",
            "ok": self.ok,
            "active": self.ok,
            "voice_map_size": len(self.sapi_voice_map),
            "stats": dict(self._stats),
            "last": self.last_ctl,
            "detail": ("发声时从认知状态自动推导音色/语速/音量/音调"
                       if self.ok else "enabled=false 或不可用→默认音色(零回归)"),
        }


__all__ = ["VoiceSelfModulation", "_load_config"]
