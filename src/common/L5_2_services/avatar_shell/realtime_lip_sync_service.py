# -*- coding: utf-8 -*-
"""实时中文口型服务：串起 拼音适配 → 音频包络 → 线程安全状态 → VRM morph 桥。

这是端到端数字人链路断点 b 的对外驱动入口；底层规则复用既有
``DigitalHumanLipSyncMapper``，本服务只做编排与配置装配，不重写口型规则。

驱动时序（集成方）：
  1. 句子开始（``on_sentence_start`` / ``on_speak_start`` 回调内）：
     ``service.begin_sentence(text, wav_path, start_ms)``
  2. 渲染轮询（按 fps）：``morphs = service.current_morphs(now_ms)``，
     把 ``{morph_name: weight}`` 写入 VRM morph target。
  3. 句子结束 / 停止：``service.stop()`` 复位到休息态（静默 morph）。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from common.L4_1_models.cognitive.digital.human.lip.sync.envelope import (
    RmsEnvelopeExtractor,
)
from common.L4_1_models.cognitive.digital.human.lip.sync.pinyin_viseme import (
    PinyinVisemeAdapter,
)
from common.L4_1_models.cognitive.digital.human.lip.sync.runtime_state import (
    LipMotionRuntimeState,
)
from common.L5_2_services.avatar_shell.mouth_morph_bridge import (
    MouthMorphAssembler,
)

logger = logging.getLogger(__name__)

_CONFIG_NAME = "services/realtime_lip_sync"


def _load_config() -> Dict[str, Any]:
    """经 config_router 加载服务配置；缺失/异常走 L8 空配置（软失败）。"""
    try:
        from common.L2_0_tools.config.config_router import load_yaml_config

        cfg = load_yaml_config(_CONFIG_NAME, required=False)
        if isinstance(cfg, dict):
            return cfg.get("realtime_lip_sync", cfg) or {}
    except Exception as exc:  # noqa: BLE001 - L8 兜底：配置不可用不崩链路
        logger.debug("实时口型配置加载失败(用内置缺省): %s", exc)
    return {}


class RealtimeLipSyncService:
    """实时口型编排服务：对外提供句子开始 / 轮询取 morph / 停止复位。"""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self._cfg: Dict[str, Any] = dict(config or _load_config())
        self._enabled = bool(self._cfg.get("enabled", True))

        pinyin_cfg = self._cfg.get("pinyin", {}) or {}
        env_cfg = self._cfg.get("envelope", {}) or {}
        state_cfg = self._cfg.get("state", {}) or {}

        self._adapter = PinyinVisemeAdapter(
            pinyin_style=pinyin_cfg.get("style", "NORMAL"),
        )
        self._extractor = RmsEnvelopeExtractor(
            frame_ms=float(env_cfg.get("frame_ms", 20.0)),
            smoothing=int(env_cfg.get("smoothing", 3)),
            jaw_gain=float(env_cfg.get("jaw_gain", 1.6)),
            jaw_floor=float(env_cfg.get("jaw_floor", 0.05)),
            silence_threshold=float(env_cfg.get("silence_threshold", 0.02)),
        )
        self._state = LipMotionRuntimeState(
            extractor=self._extractor,
            rest_jaw=float(state_cfg.get("rest_jaw", 0.05)),
            decay_ms=float(state_cfg.get("decay_ms", 150.0)),
        )
        self._bridge = MouthMorphAssembler(self._bridge_config())

    def _bridge_config(self) -> Dict[str, Any]:
        """从服务配置抽取 morph 桥所需段（缺段走桥内置缺省）。"""
        return {
            "thresholds": self._cfg.get("thresholds", {}) or {},
            "channel_morphs": self._cfg.get("channel_morphs", {}) or {},
            "vowel_morphs": self._cfg.get("vowel_morphs", {}) or {},
            "silence_morph": self._cfg.get("silence_morph", "Fcl_MTH_Neutral"),
        }

    @property
    def enabled(self) -> bool:
        return self._enabled

    def begin_sentence(
        self,
        text: str,
        wav_path: Optional[str] = None,
        start_ms: float = 0.0,
    ) -> None:
        """句子开始：解析拼音 viseme 帧、加载音频包络并绑定播放起点。"""
        if not self._enabled:
            return
        frames = self._adapter.text_to_viseme_frames(text)
        envelope = self._extractor.load(wav_path)
        self._state.begin(frames, envelope, start_ms=float(start_ms))

    def current_channels(self, now_ms: Optional[float] = None) -> Dict[str, Any]:
        """轮询当前四通道 + 元音类（未启用或空闲返回休息态）。"""
        if not self._enabled:
            return {
                "jaw_open": 0.05,
                "lip_round": 0.0,
                "lip_width": 0.0,
                "tongue": 0.0,
                "vowel": None,
            }
        return self._state.channels_at(now_ms)

    def current_morphs(self, now_ms: Optional[float] = None) -> Dict[str, float]:
        """轮询当前 VRM morph 权重 dict（仅合法嘴部 morph）。"""
        channels = self.current_channels(now_ms)
        return self._bridge.assemble(channels, vowel=channels.get("vowel"))

    def stop(self) -> None:
        """停止并复位到休息态。"""
        self._state.stop()

    def is_active(self) -> bool:
        return self._enabled and self._state.is_active()


__all__ = ["RealtimeLipSyncService"]
