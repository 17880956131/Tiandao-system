# -*- coding: utf-8 -*-
"""中文实时口型：中文文本 → 拼音(a-z) → 复用既有 ``DigitalHumanLipSyncMapper`` 规则。

断点 b 补齐：既有 ``mapper.text_to_phonemes`` 只识别 a-z，中文汉字会得到近静默。
本适配层先用 pypinyin（惰性 import，缺失走 L8 软失败）把中文转成拼音音节，
再喂给既有 mapper；**禁止重写其 viseme 规则**，四通道口径与既有实现保持一致。
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

from common.L4_1_models.cognitive.digital.human.lip.sync.mapper import (
    DigitalHumanLipSyncMapper,
    VisemeFrame,
)

logger = logging.getLogger(__name__)

# 既有音素 → 元音类（供 VRM 元音 morph 选择；仅判定，不强制覆盖通道值）
_PHONEME_VOWEL: dict = {
    "aa": "A",
    "ae": "A",
    "ah": "A",
    "aw": "A",
    "ay": "A",
    "ao": "O",
    "ow": "O",
    "oy": "O",
    "o": "O",
    "eh": "E",
    "ey": "E",
    "uh": "E",
    "er": "E",
    "ur": "E",
    "ih": "I",
    "iy": "I",
    "i": "I",
    "uw": "U",
    "w": "U",
    "u": "U",
}

# 支持的 pypinyin 风格名（TONE 带调号非 a-z，不纳入）
_VALID_STYLES = ("NORMAL", "FIRST_LETTER", "INITIALS")


def vowel_for_phoneme(phoneme: str) -> Optional[str]:
    """既有音素标签映射到元音类（A/I/U/E/O），无法判定返回 None。"""
    return _PHONEME_VOWEL.get((phoneme or "").lower())


class PinyinVisemeAdapter:
    """中文 → 拼音 → 既有 viseme 规则适配层（纯规则，无重依赖）。"""

    def __init__(
        self,
        mapper: Optional[DigitalHumanLipSyncMapper] = None,
        pinyin_style: str = "NORMAL",
    ) -> None:
        self._mapper = mapper or DigitalHumanLipSyncMapper()
        self._pinyin_style = pinyin_style if pinyin_style in _VALID_STYLES else "NORMAL"
        self._pinyin_mod = None
        self.pinyin_available = self._try_import_pinyin()

    def _try_import_pinyin(self) -> bool:
        """惰性导入 pypinyin；缺失时 L8 软失败，不抛异常。"""
        try:
            import pypinyin  # type: ignore

            self._pinyin_mod = pypinyin
            return True
        except Exception as exc:  # noqa: BLE001 - L8 兜底：缺依赖降级，不崩链路
            logger.debug("pypinyin 不可用，中文按 a-z 过滤兜底: %s", exc)
            self._pinyin_mod = None
            return False

    def _style(self):
        if self._pinyin_mod is None:
            return None
        style_map = {
            "NORMAL": self._pinyin_mod.Style.NORMAL,
            "FIRST_LETTER": self._pinyin_mod.Style.FIRST_LETTER,
            "INITIALS": self._pinyin_mod.Style.INITIALS,
        }
        return style_map.get(self._pinyin_style, self._pinyin_mod.Style.NORMAL)

    def text_to_pinyin(self, text: str) -> List[str]:
        """中文文本 → 拼音音节列表（仅保留纯 a-z 音节；标点/缺依赖时降级）。"""
        if not text:
            return []
        if self.pinyin_available:
            style = self._style()
            raw = self._pinyin_mod.lazy_pinyin(text, style=style, errors="default")
            syllables = [str(s) for s in raw]
        else:
            # L8 兜底：逐字符保留 a-z，其余丢弃
            syllables = [ch for ch in text.lower() if ch.isascii() and ch.isalpha()]
        return [s for s in syllables if s and all(c.isascii() and c.isalpha() for c in s)]

    def text_to_phonemes(self, text: str) -> List[Tuple[str, float]]:
        """拼音音节拼成 a-z 串，复用既有 mapper 切音素（含时长）。"""
        syllables = self.text_to_pinyin(text)
        joined = " ".join(syllables)
        return self._mapper.text_to_phonemes(joined)

    def text_to_viseme_frames(self, text: str, start_ms: float = 0.0) -> List[VisemeFrame]:
        """复用既有 mapper 生成按时间对齐的 viseme 帧（四通道目标）。"""
        phonemes = self.text_to_phonemes(text)
        return self._mapper.phonemes_to_viseme_frames(phonemes, start_ms)

    def has_speech_viseme(self, frames: List[VisemeFrame]) -> bool:
        """判断帧序列是否包含非静默口型（用于测试/集成自检）。"""
        for frame in frames:
            if frame.jaw_open > 0.06 or frame.lip_round > 0.05:
                return True
        return False

    @property
    def mapper(self) -> DigitalHumanLipSyncMapper:
        """暴露底层既有 mapper，便于复用其统计/规则。"""
        return self._mapper


__all__ = ["PinyinVisemeAdapter", "vowel_for_phoneme"]
