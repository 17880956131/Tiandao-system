
from __future__ import annotations

from common.L3_0_base import BaseModule

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class VisemeFrame:
    index: int = 0
    timestamp_ms: float = 0.0
    duration_ms: float = 0.0
    phoneme: str = ""
    blendshapes: Dict[str, float] = field(default_factory=dict)
    jaw_open: float = 0.0
    lip_round: float = 0.0
    lip_width: float = 0.0
    tongue: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "idx": self.index, "ts": self.timestamp_ms,
            "dur": self.duration_ms, "phoneme": self.phoneme,
            "jaw": round(self.jaw_open, 3),
            "lip_round": round(self.lip_round, 3),
            "lip_width": round(self.lip_width, 3),
            "tongue": round(self.tongue, 3),
        }


_VISEME_PHONEME_MAP: Dict[str, List[str]] = {
    "viseme_sil": ["_", " "],
    "viseme_aa": ["aa", "ae", "ah", "aw", "ay"],
    "viseme_ao": ["ao", "ow", "oy"],
    "viseme_e":  ["eh", "ey", "uh"],
    "viseme_er": ["er", "ur"],
    "viseme_ih": ["ih", "iy"],
    "viseme_uw": ["uw", "w"],
    "viseme_m":  ["m", "b", "p"],
    "viseme_f":  ["f", "v"],
    "viseme_th": ["th", "dh"],
    "viseme_s":  ["s", "z", "sh", "zh", "ch", "jh"],
    "viseme_l":  ["l", "n", "r", "y"],
    "viseme_t":  ["t", "d", "k", "g"],
}

_VISEME_BLENDSHAPE_PARAMS: Dict[str, Dict[str, float]] = {
    "viseme_sil": {"jaw_open": 0.05, "lip_round": 0.0, "lip_width": 0.0, "tongue": 0.0},
    "viseme_aa": {"jaw_open": 0.85, "lip_round": 0.0, "lip_width": 0.15, "tongue": 0.3},
    "viseme_ao": {"jaw_open": 0.7, "lip_round": 0.7, "lip_width": 0.0, "tongue": 0.2},
    "viseme_e":  {"jaw_open": 0.35, "lip_round": 0.0, "lip_width": 0.4, "tongue": 0.5},
    "viseme_er": {"jaw_open": 0.3, "lip_round": 0.5, "lip_width": 0.1, "tongue": 0.6},
    "viseme_ih": {"jaw_open": 0.25, "lip_round": 0.0, "lip_width": 0.5, "tongue": 0.55},
    "viseme_uw": {"jaw_open": 0.2, "lip_round": 0.95, "lip_width": -0.1, "tongue": 0.4},
    "viseme_m":  {"jaw_open": 0.05, "lip_round": 0.0, "lip_width": -0.2, "tongue": 0.1},
    "viseme_f":  {"jaw_open": 0.15, "lip_round": 0.0, "lip_width": 0.1, "tongue": 0.15},
    "viseme_th": {"jaw_open": 0.2, "lip_round": 0.0, "lip_width": 0.25, "tongue": 0.8},
    "viseme_s":  {"jaw_open": 0.15, "lip_round": 0.0, "lip_width": 0.35, "tongue": 0.4},
    "viseme_l":  {"jaw_open": 0.2, "lip_round": 0.0, "lip_width": 0.15, "tongue": 0.7},
    "viseme_t":  {"jaw_open": 0.2, "lip_round": 0.0, "lip_width": 0.2, "tongue": 0.5},
}


class DigitalHumanLipSyncMapper(BaseModule):

    def __init__(self, fps: float = 30.0,
                   default_phoneme_duration_ms: float = 80.0,
                   smoothing_window: int = 3):
        self.fps = fps
        self.default_phoneme_duration_ms = default_phoneme_duration_ms
        self.smoothing_window = smoothing_window
        self._phoneme_to_viseme: Dict[str, str] = {}

        for viseme, phonemes in _VISEME_PHONEME_MAP.items():
            for p in phonemes:
                self._phoneme_to_viseme[p] = viseme

    def text_to_phonemes(self, text: str) -> List[Tuple[str, float]]:
        text = text.lower().strip()
        words = re.findall(r'[a-z]+|\s+|[.,!?;:]', text)
        phonemes: List[Tuple[str, float]] = []
        duration = self.default_phoneme_duration_ms

        for word in words:
            if word.isspace() or word in ".,!?;:":
                if word in ".!?":
                    phonemes.append(("_", duration * 2.5))
                elif word == ",":
                    phonemes.append(("_", duration * 1.8))
                else:
                    phonemes.append(("_", duration * 1.2))
                continue

            for ch in word:
                mapped = ch
                if ch in "bcdfghjklmnpqrstvwxyz":
                    phonemes.append((mapped, duration * 1.0))
                else:
                    vowels = {"a": "aa", "e": "eh", "i": "ih", "o": "ao", "u": "uw"}
                    mapped = vowels.get(ch, ch)
                    phonemes.append((mapped, duration * 1.4))

        return phonemes

    def phonemes_to_viseme_frames(self,
                                    phonemes: List[Tuple[str, float]],
                                    start_ms: float = 0.0) -> List[VisemeFrame]:
        frames: List[VisemeFrame] = []
        t = start_ms
        idx = 0

        for phoneme, duration in phonemes:
            viseme = self._phoneme_to_viseme.get(phoneme, "viseme_sil")
            params = dict(_VISEME_BLENDSHAPE_PARAMS.get(viseme, _VISEME_BLENDSHAPE_PARAMS["viseme_sil"]))

            frame = VisemeFrame(
                index=idx, timestamp_ms=t, duration_ms=duration,
                phoneme=phoneme, blendshapes=params,
                jaw_open=params["jaw_open"],
                lip_round=params["lip_round"],
                lip_width=params["lip_width"],
                tongue=params["tongue"],
            )
            frames.append(frame)
            t += duration
            idx += 1

        return frames

    def text_to_full_timeline(self, text: str,
                                start_ms: float = 0.0) -> Dict[str, Any]:
        phonemes = self.text_to_phonemes(text)
        frames = self.phonemes_to_viseme_frames(phonemes, start_ms)

        total_duration = sum(p[1] for p in phonemes)
        n_audio_frames = int(total_duration * self.fps / 1000.0) + 1
        timeline = np.zeros((n_audio_frames, 4), dtype=np.float32)

        for i in range(n_audio_frames):
            frame_time = i * (1000.0 / self.fps)

            best_jaw = 0.05
            best_round = 0.0
            best_width = 0.0
            best_tongue = 0.0
            found = False

            for f in frames:
                if f.timestamp_ms <= frame_time <= f.timestamp_ms + f.duration_ms:
                    best_jaw = f.jaw_open
                    best_round = f.lip_round
                    best_width = f.lip_width
                    best_tongue = f.tongue
                    found = True
                    break

            if not found:
                for f in reversed(frames):
                    if f.timestamp_ms <= frame_time:
                        t_since = frame_time - f.timestamp_ms
                        decay = max(0.0, 1.0 - t_since / 150.0)
                        best_jaw = f.jaw_open * decay + 0.05 * (1.0 - decay)
                        best_round = f.lip_round * decay
                        best_width = f.lip_width * decay
                        best_tongue = f.tongue * decay
                        break

            timeline[i, 0] = best_jaw
            timeline[i, 1] = best_round
            timeline[i, 2] = best_width
            timeline[i, 3] = best_tongue

        if self.smoothing_window > 1:
            for j in range(4):
                kernel = np.ones(self.smoothing_window) / self.smoothing_window
                smoothed = np.convolve(timeline[:, j], kernel, mode="same")
                timeline[:, j] = smoothed

        return {
            "phonemes": [(p, d) for p, d in phonemes],
            "viseme_frames": [f.to_dict() for f in frames],
            "timeline_shape": list(timeline.shape),
            "total_duration_ms": total_duration,
            "fps": self.fps,
            "timeline": timeline.tolist()[:min(20, len(timeline))],
            "blendshape_count": 4,
            "blendshape_names": ["jaw_open", "lip_round", "lip_width", "tongue"],
        }

    def get_viseme_at_time(self, frames: List[VisemeFrame],
                             time_ms: float) -> Optional[VisemeFrame]:
        for frame in frames:
            if frame.timestamp_ms <= time_ms <= frame.timestamp_ms + frame.duration_ms:
                return frame
        return None

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "fps": self.fps,
            "phoneme_duration_ms": self.default_phoneme_duration_ms,
            "viseme_classes": len(_VISEME_PHONEME_MAP),
            "phoneme_entries": len(self._phoneme_to_viseme),
            "smoothing_window": self.smoothing_window,
        }


__all__ = [
    "DigitalHumanLipSyncMapper", "VisemeFrame",
]
