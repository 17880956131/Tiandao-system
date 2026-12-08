
from __future__ import annotations

from common.L3_0_base import BaseModule
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L4_1_models.cognitive.digital.human.lip.sync.mapper import \
    DigitalHumanLipSyncMapper
from common.L3_0_base.models_cognitive.self.avatar import (
    AvatarState, SelfGeneratedAvatar,
)
from common.L4_1_models.tts.emotion_modulator import EmotionModulator

logger = logging.getLogger(__name__)


@dataclass
class MeshDeformationParams:
    jaw_open: float = 0.05
    lip_round: float = 0.0
    lip_width: float = 0.0
    tongue: float = 0.0
    brow_raise: float = 0.0
    eye_blink: float = 0.0
    cheek_raise: float = 0.0
    head_yaw: float = 0.0
    head_pitch: float = 0.0
    pupil_dilation: float = 0.3
    skin_glow: float = 0.0
    facial_complexity: float = 0.5
    color_saturation: float = 0.5
    avatar_texture_blend: float = 0.0

    def to_arface_dict(self) -> Dict[str, float]:
        return {
            "jawOpen": self.jaw_open,
            "mouthPucker": self.lip_round,
            "mouthStretch": self.lip_width,
            "tongueOut": self.tongue,
            "browInnerUp": self.brow_raise,
            "eyeBlinkLeft": self.eye_blink,
            "eyeBlinkRight": self.eye_blink,
            "cheekSquintLeft": self.cheek_raise,
            "cheekSquintRight": self.cheek_raise,
        }

    def to_duix_dict(self) -> Dict[str, float]:
        return {
            "blendshapes": self.to_arface_dict(),
            "head": {"yaw": self.head_yaw, "pitch": self.head_pitch},
            "pupil": self.pupil_dilation,
            "glow": self.skin_glow,
            "avatar_blend": self.avatar_texture_blend,
            "complexity": self.facial_complexity,
            "saturation": self.color_saturation,
        }


_MESH_DEFORM_CYCLE = 5000


class DigitalHumanPresentationAdapter(BaseModule):

    def __init__(self, self_avatar: Any = None,
                   emotion_modulator: Any = None,
                   lip_sync_mapper: Any = None,
                   duix_compatible: bool = True,
                   fps: float = 30.0):
        self._avatar = self_avatar
        self._emotion_mod = emotion_modulator
        self._lip_sync = lip_sync_mapper
        self.duix_compatible = duix_compatible
        self.fps = fps

        if self._avatar is None:
            self._avatar = SelfGeneratedAvatar(size=256)
        if self._emotion_mod is None:
            self._emotion_mod = EmotionModulator()
        if self._lip_sync is None:
            self._lip_sync = DigitalHumanLipSyncMapper(fps=fps)

        self._mesh: MeshDeformationParams = MeshDeformationParams()
        self._frame_idx: int = 0
        self._last_image: Optional[np.ndarray] = None
        self._last_tts_params: Dict[str, float] = {}
        self._viseme_frames: list = []
        self._emotion_history: list = []
        self._glow_phase: float = 0.0

    def read_and_derive(self, system=None) -> Dict[str, Any]:
        state: Optional[AvatarState] = None

        if self._avatar:
            state = self._avatar.read_consciousness(system)

        emotion = None
        image = None
        if state:
            if self._emotion_mod:
                emotion = self._emotion_mod.derive_emotion(avatar_state=state)
            image = self._avatar.generate(state) if hasattr(self._avatar, "generate") else None

        result: Dict[str, Any] = {
            "has_state": state is not None,
            "has_emotion": emotion is not None,
            "has_image": image is not None,
        }

        if state:
            result["state"] = state.to_dict()
        if emotion:
            result["emotion"] = emotion.to_dict()
        if image is not None:
            self._last_image = image
            result["image_shape"] = list(image.shape)

        return result

    def state_to_mesh_deformation(self, state=None,
                                     emotion_profile=None) -> MeshDeformationParams:
        if state is None and self._avatar:
            state = self._avatar.read_consciousness()

        if emotion_profile is None and state:
            emotion_profile = self._emotion_mod.derive_emotion(avatar_state=state)

        params = MeshDeformationParams()

        if state:
            params.skin_glow = min(1.0, state.energy * 0.8 + 0.05)
            params.facial_complexity = min(1.0, state.entropy * 1.2)
            params.color_saturation = min(1.0, state.purity * 1.1)
            params.avatar_texture_blend = min(1.0, state.coherence * 0.7 + 0.1)

        if emotion_profile:
            params.brow_raise = float(getattr(emotion_profile, "pitch_shift", 0) * 0.5 + 0.1)
            params.cheek_raise = float(getattr(emotion_profile, "brightness", 0.5) * 0.6)
            params.pupil_dilation = min(0.8, 0.3 + float(getattr(emotion_profile, "vibrato", 0)) * 0.5)
            params.head_yaw = float(getattr(emotion_profile, "roughness", 0)) * 0.1

        self._glow_phase = (self._glow_phase + 0.01) % (2.0 * np.pi)
        blink = float(np.sin(self._frame_idx * 0.05 + np.random.rand() * 0.5))
        blink = 0.1 if blink > 0.9 else 0.0
        params.eye_blink = blink

        params.skin_glow += 0.02 * np.sin(self._glow_phase)

        self._mesh = params
        return params

    def apply_lip_sync_to_mesh(self, mesh: MeshDeformationParams,
                                  viseme_frame=None) -> MeshDeformationParams:
        if viseme_frame is None and self._viseme_frames:
            frame_time = (self._frame_idx / self.fps) * 1000.0
            for vf in self._viseme_frames:
                if vf.timestamp_ms <= frame_time <= vf.timestamp_ms + vf.duration_ms:
                    viseme_frame = vf
                    break

        if viseme_frame:
            mesh.jaw_open = max(mesh.jaw_open * 0.2, viseme_frame.jaw_open)
            mesh.lip_round = max(abs(mesh.lip_round), abs(viseme_frame.lip_round)) * np.sign(viseme_frame.lip_round) if abs(viseme_frame.lip_round) > abs(mesh.lip_round) else mesh.lip_round
            mesh.lip_width = max(abs(mesh.lip_width), abs(viseme_frame.lip_width)) * np.sign(viseme_frame.lip_width) if abs(viseme_frame.lip_width) > abs(mesh.lip_width) else mesh.lip_width
            mesh.tongue = max(mesh.tongue, viseme_frame.tongue)

        return mesh

    def prepare_text_presentation(self, text: str,
                                    system=None) -> Dict[str, Any]:
        self._frame_idx = 0

        read = self.read_and_derive(system)
        state_data = read.get("state", {})

        if self._emotion_mod:
            emotion = self._emotion_mod.derive_emotion(
                system=system,
            )
            self._last_tts_params = {
                "pitch": 1.0 + emotion.pitch_shift,
                "speed": emotion.speed,
                "volume": 1.0 + emotion.volume_boost,
                "vibrato": emotion.vibrato,
                "emotion": emotion.emotion.value,
            }
        else:
            self._last_tts_params = {
                "pitch": 1.0, "speed": 1.0, "volume": 1.0,
                "vibrato": 0.0, "emotion": "neutral",
            }

        timeline = self._lip_sync.text_to_full_timeline(text)
        phonemes = self._lip_sync.text_to_phonemes(text)
        self._viseme_frames = self._lip_sync.phonemes_to_viseme_frames(phonemes)

        mesh = self.state_to_mesh_deformation()
        mesh = self.apply_lip_sync_to_mesh(mesh, self._viseme_frames[0] if self._viseme_frames else None)

        self._frame_idx += 1

        return {
            "text": text[:100],
            "total_duration_ms": timeline["total_duration_ms"],
            "phoneme_count": len(phonemes),
            "viseme_frames": len(self._viseme_frames),
            "tts_params": self._last_tts_params,
            "mesh_deformation": mesh.to_duix_dict() if self.duix_compatible else mesh.to_arface_dict(),
            "state_snapshot": state_data,
            "blendshape_names": timeline["blendshape_names"],
        }

    def step_frame(self) -> Dict[str, Any]:
        self._frame_idx += 1
        mesh = self.state_to_mesh_deformation()
        mesh = self.apply_lip_sync_to_mesh(mesh)

        return {
            "frame": self._frame_idx,
            "mesh": mesh.to_duix_dict() if self.duix_compatible else mesh.to_arface_dict(),
            "tts": self._last_tts_params,
        }

    def render_presentation_loop(self, text: str,
                                   system=None,
                                   n_frames: int = 0) -> Dict[str, Any]:
        prep = self.prepare_text_presentation(text, system)
        total_duration = prep["total_duration_ms"]
        if n_frames <= 0:
            n_frames = max(30, int(total_duration * self.fps / 1000.0) + 10)

        frames: List[Dict] = []
        mesh_snapshots: List[Dict] = []

        for i in range(n_frames):
            frame = self.step_frame()
            frames.append(frame)
            if i % 5 == 0 or i == n_frames - 1:
                mesh_snapshots.append({
                    "frame": i,
                    "jaw": round(frame["mesh"]["blendshapes"]["jawOpen"], 3),
                    "lip_round": round(frame["mesh"]["blendshapes"]["mouthPucker"], 3),
                    "glow": round(frame["mesh"]["glow"], 3),
                    "emotion": frame["tts"]["emotion"],
                })

        return {
            "text": text[:100],
            "n_frames": n_frames,
            "total_duration_ms": total_duration,
            "fps": self.fps,
            "mesh_snapshots": mesh_snapshots[:min(10, len(mesh_snapshots))],
            "mesh_snapshot_count": len(mesh_snapshots),
            "final_tts": self._last_tts_params,
        }

    def cognitive_state_to_duix_manifest(self,
                                           system=None) -> Dict[str, Any]:
        read = self.read_and_derive(system)
        state_data = read.get("state", {})
        emotion = read.get("emotion", {})

        mesh = self.state_to_mesh_deformation()

        return {
            "duix_manifest": {
                "version": "1.0",
                "compatible": self.duix_compatible,
                "timestamp": time.time(),
                "mesh_deformation": mesh.to_duix_dict(),
                "camera": {
                    "yaw": mesh.head_yaw,
                    "pitch": mesh.head_pitch,
                },
                "lighting": {
                    "glow": mesh.skin_glow,
                    "saturation": mesh.color_saturation,
                    "ambient": 0.3 + state_data.get("energy", 0.5) * 0.4,
                },
                "expression": {
                    "complexity": mesh.facial_complexity,
                    "avatar_blend": mesh.avatar_texture_blend,
                    "emotion": emotion,
                },
                "audio": {
                    "pitch": self._last_tts_params.get("pitch", 1.0),
                    "speed": self._last_tts_params.get("speed", 1.0),
                    "volume": self._last_tts_params.get("volume", 1.0),
                    "vibrato": self._last_tts_params.get("vibrato", 0.0),
                    "emotion": self._last_tts_params.get("emotion", "neutral"),
                },
                "cognitive_state": state_data,
            },
        }

    def benchmark_full_pipeline(self, texts: List[str] = None
                                   ) -> Dict[str, Any]:
        if texts is None:
            texts = [
                "Hello, I am the Tiandao system. How can I help you today?",
                "Let me analyze this scene for you. The spatial relationship is clear.",
                "I have completed the memory consolidation process.",
                "Thank you for your feedback. I will improve my reasoning.",
            ]

        results: List[Dict] = []
        total_frames = 0
        total_phonemes = 0
        total_duration = 0.0

        for text in texts:
            phonemes = self._lip_sync.text_to_phonemes(text)
            total_phonemes += len(phonemes)
            total_duration += sum(p[1] for p in phonemes)
            frames = int(sum(p[1] for p in phonemes) * self.fps / 1000.0) + 10
            total_frames += frames

        return {
            "n_texts": len(texts),
            "total_frames": total_frames,
            "total_phonemes": total_phonemes,
            "total_duration_ms": total_duration,
            "fps": self.fps,
            "emotions_available": 8,
            "blendshape_count": 4,
            "duix_compatible": self.duix_compatible,
            "avg_frames_per_text": total_frames // max(len(texts), 1),
            "avg_phonemes_per_text": total_phonemes // max(len(texts), 1),
        }

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "fps": self.fps,
            "duix_compatible": self.duix_compatible,
            "frame_idx": self._frame_idx,
            "has_avatar": self._avatar is not None,
            "has_emotion": self._emotion_mod is not None,
            "has_lip_sync": self._lip_sync is not None,
            "viseme_queue_size": len(self._viseme_frames),
            "emotion_history_size": len(self._emotion_history),
            "lip_sync_stats": self._lip_sync.get_statistics() if self._lip_sync else {},
        }


__all__ = [
    "DigitalHumanPresentationAdapter",
    "MeshDeformationParams",
]
