# -*- coding: utf-8 -*-
"""L5 实时数字人服务包（端到端实时闭环，断点 c 补齐）。

把已就绪的本地 LLM 思考器、实时口型服务、既有语音闭环（STT/TTS）与
VRM 渲染窗口装配成一条单一状态流：听 → 想 → 说（口型随语音）→ 渲染。

本包只做接线与装配，不新造任何模型；底层规则全部复用既有组件：
  - RealtimeLlmThinker（本地 Ollama think 回调）
  - RealtimeLipSyncService（中文口型 → VRM 嘴部 morph）
  - VoiceLoop / StreamingSTT / StreamingTTS（既有语音闭环）
  - AvatarShellWindow（PyQt5 + OpenGL 渲染 VRM）
"""

from common.L5_2_services.realtime_avatar.assembly import (
    LipSyncTTS,
    RealtimeAvatarRuntime,
    RealtimeAvatarWindow,
    RealtimeVoiceLoop,
)

__all__ = [
    "LipSyncTTS",
    "RealtimeAvatarRuntime",
    "RealtimeAvatarWindow",
    "RealtimeVoiceLoop",
]
