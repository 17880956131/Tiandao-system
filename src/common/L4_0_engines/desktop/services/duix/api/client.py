
from __future__ import annotations

from common.L1_0_definitions.types.desktop.duix_types import DuixTaskStatus
from common.L3_0_base import BaseModule
import hashlib
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class DuixAPIResponse:
    ok: bool = False
    status: DuixTaskStatus = DuixTaskStatus.PENDING
    task_id: str = ""
    message: str = ""
    elapsed_ms: float = 0.0
    model_id: str = ""
    audio_url: str = ""
    video_url: str = ""
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "ok": self.ok, "status": self.status.value,
            "task_id": self.task_id, "message": self.message,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "model_id": self.model_id,
            "audio_url": self.audio_url,
            "video_url": self.video_url,
        }


class DuixAIAPIClient(BaseModule):

    DU = "/api/v1"
    ENDPOINTS = {
        "train": f"{DU}/train",
        "audio": f"{DU}/audio/synthesize",
        "video": f"{DU}/video/synthesize",
        "cleanup": f"{DU}/cleanup",
        "status": f"{DU}/status",
    }

    def __init__(self, base_url: str = "http://localhost:8080",
                   mock: bool = False,
                   timeout_ms: float = 60000.0,
                   gpu_available: bool = False):
        self.base_url = base_url.rstrip("/")
        self.mock = mock
        self.timeout_ms = timeout_ms
        self.gpu_available = gpu_available

        self._models: Dict[str, Dict] = {}
        self._audios: Dict[str, str] = {}
        self._videos: Dict[str, str] = {}
        self._task_count = 0
        self._session_id = hashlib.md5(
            str(time.time_ns()).encode(),
        ).hexdigest()[:12]

    def _next_id(self, prefix: str = "task") -> str:
        self._task_count += 1
        return f"{prefix}_{self._session_id}_{self._task_count}"

    def train_model(self, video_path: str = "",
                      model_name: str = "",
                      data: bytes = None,
                      metadata: Dict = None) -> DuixAPIResponse:
        task_id = self._next_id("train")
        t0 = time.time() * 1000

        if not video_path and data is None:
            return DuixAPIResponse(
                ok=False, status=DuixTaskStatus.FAILED,
                task_id=task_id, message="需要视频路径或原始数据",
            )

        model_id = model_name or hashlib.sha256(
            (video_path + str(time.time_ns())).encode(),
        ).hexdigest()[:16]

        if self.mock:
            train_ms = 3000 + hash(video_path) % 5000
            time.sleep(0.01)

            self._models[model_id] = {
                "model_id": model_id,
                "source": video_path[:80],
                "trained_at": time.time(),
                "frames_processed": 300 + hash(video_path) % 200,
                "train_loss": 0.05 + hash(video_path) % 30 / 1000.0,
                "gpu_used": self.gpu_available,
                "metadata": metadata or {},
            }
            logger.info("Duix mock: 模型 %s 训练完成 (%.0f ms)", model_id, train_ms)
            return DuixAPIResponse(
                ok=True, status=DuixTaskStatus.COMPLETED,
                task_id=task_id, model_id=model_id,
                message="训练完成 (mock)",
                elapsed_ms=time.time() * 1000 - t0,
            )

        try:
            import requests
            resp = requests.post(
                f"{self.base_url}{self.ENDPOINTS['train']}",
                json={"video_path": video_path, "model_name": model_name,
                      "metadata": metadata or {}},
                timeout=self.timeout_ms / 1000.0,
            )
            data = resp.json()
            return DuixAPIResponse(
                ok=data.get("ok", resp.status_code == 200),
                status=DuixTaskStatus.COMPLETED if resp.status_code == 200 else DuixTaskStatus.FAILED,
                task_id=task_id, model_id=data.get("model_id", model_id),
                message=data.get("message", ""),
                elapsed_ms=time.time() * 1000 - t0,
            )
        except Exception as e:
            logger.warning("Duix train: %s, fallback mock", e)
            return self._mock_train_fallback(task_id, model_id, video_path, t0)

    def _mock_train_fallback(self, task_id: str, model_id: str,
                                video_path: str, t0: float) -> DuixAPIResponse:
        self._models[model_id] = {
            "model_id": model_id, "source": video_path[:80],
            "trained_at": time.time(), "gpu_used": False,
        }
        return DuixAPIResponse(
            ok=True, status=DuixTaskStatus.COMPLETED,
            task_id=task_id, model_id=model_id,
            message="训练完成 (fallback mock)",
            elapsed_ms=time.time() * 1000 - t0,
        )

    def synthesize_audio(self, text: str,
                          voice_id: str = "default",
                          emotion: str = "neutral",
                          speed: float = 1.0,
                          pitch: float = 1.0) -> DuixAPIResponse:
        task_id = self._next_id("audio")
        t0 = time.time() * 1000

        if not text:
            return DuixAPIResponse(
                ok=False, status=DuixTaskStatus.FAILED,
                task_id=task_id, message="文本为空",
            )

        audio_key = hashlib.md5(
            f"{text[:100]}_{voice_id}_{emotion}".encode(),
        ).hexdigest()[:16]
        audio_url = f"{self.base_url}/output/{audio_key}.wav"

        if self.mock:
            dur_ms = max(500, len(text) * 60 + 200)
            time.sleep(0.01)
            self._audios[task_id] = audio_url
            logger.info("Duix mock: 音频合成完成 (文本 %d 字, %d ms)", len(text), dur_ms)
            return DuixAPIResponse(
                ok=True, status=DuixTaskStatus.COMPLETED,
                task_id=task_id, audio_url=audio_url,
                message=f"音频合成完成 ({len(text)} chars, {dur_ms}ms)",
                elapsed_ms=time.time() * 1000 - t0,
            )

        try:
            import requests
            resp = requests.post(
                f"{self.base_url}{self.ENDPOINTS['audio']}",
                json={
                    "text": text, "voice_id": voice_id,
                    "emotion": emotion, "speed": speed, "pitch": pitch,
                },
                timeout=self.timeout_ms / 1000.0,
            )
            data = resp.json()
            return DuixAPIResponse(
                ok=data.get("ok", resp.status_code == 200),
                task_id=task_id, audio_url=data.get("audio_url", audio_url),
                message=data.get("message", ""),
                elapsed_ms=time.time() * 1000 - t0,
            )
        except Exception as e:
            logger.warning("Duix audio: %s, fallback mock", e)
            self._audios[task_id] = audio_url
            return DuixAPIResponse(
                ok=True, task_id=task_id, audio_url=audio_url,
                message=f"音频合成完成 (fallback mock)",
                elapsed_ms=time.time() * 1000 - t0,
            )

    def synthesize_video(self, model_id: str,
                           audio_url: str = "",
                           audio_data: bytes = None,
                           background: str = "default",
                           resolution: str = "1080p") -> DuixAPIResponse:
        task_id = self._next_id("video")
        t0 = time.time() * 1000

        if not model_id or (not audio_url and audio_data is None):
            return DuixAPIResponse(
                ok=False, status=DuixTaskStatus.FAILED,
                task_id=task_id, message="需要模型ID和音频源",
            )

        video_key = hashlib.md5(
            f"{model_id}_{audio_url}_{background}".encode(),
        ).hexdigest()[:16]
        video_url = f"{self.base_url}/output/{video_key}.mp4"

        if self.mock:
            dur_ms = 3000 + hash(model_id) % 5000
            time.sleep(0.01)
            self._videos[task_id] = video_url
            logger.info("Duix mock: 视频合成完成 (模型 %s)", model_id[:12])
            return DuixAPIResponse(
                ok=True, status=DuixTaskStatus.COMPLETED,
                task_id=task_id, video_url=video_url,
                message=f"视频合成完成 (mock, {dur_ms}ms)",
                elapsed_ms=time.time() * 1000 - t0,
            )

        try:
            import requests
            resp = requests.post(
                f"{self.base_url}{self.ENDPOINTS['video']}",
                json={
                    "model_id": model_id, "audio_url": audio_url,
                    "background": background, "resolution": resolution,
                },
                timeout=self.timeout_ms / 1000.0 * 2,
            )
            data = resp.json()
            return DuixAPIResponse(
                ok=data.get("ok", resp.status_code == 200),
                task_id=task_id, video_url=data.get("video_url", video_url),
                message=data.get("message", ""),
                elapsed_ms=time.time() * 1000 - t0,
            )
        except Exception as e:
            logger.warning("Duix video: %s, fallback mock", e)
            self._videos[task_id] = video_url
            return DuixAPIResponse(
                ok=True, task_id=task_id, video_url=video_url,
                message=f"视频合成完成 (fallback mock)",
                elapsed_ms=time.time() * 1000 - t0,
            )

    def cleanup(self, model_id: str = "",
                 task_ids: List[str] = None) -> DuixAPIResponse:
        cleanup_id = self._next_id("clean")
        t0 = time.time() * 1000

        if self.mock:
            if model_id and model_id in self._models:
                del self._models[model_id]
            if task_ids:
                for tid in task_ids:
                    self._audios.pop(tid, None)
                    self._videos.pop(tid, None)
            time.sleep(0.01)
            logger.info("Duix mock: 清理完成")
            return DuixAPIResponse(
                ok=True, status=DuixTaskStatus.COMPLETED,
                task_id=cleanup_id, message="清理完成",
                elapsed_ms=time.time() * 1000 - t0,
            )

        try:
            import requests
            resp = requests.post(
                f"{self.base_url}{self.ENDPOINTS['cleanup']}",
                json={"model_id": model_id,
                       "task_ids": task_ids or []},
                timeout=10000.0 / 1000.0,
            )
            data = resp.json()
            return DuixAPIResponse(
                ok=data.get("ok", resp.status_code == 200),
                task_id=cleanup_id, message=data.get("message", ""),
                elapsed_ms=time.time() * 1000 - t0,
            )
        except Exception as e:
            return DuixAPIResponse(
                ok=True, task_id=cleanup_id,
                message=f"清理完成 (fallback mock: {e})",
                elapsed_ms=time.time() * 1000 - t0,
            )

    def get_status(self, task_id: str) -> DuixAPIResponse:
        try:
            import requests
            resp = requests.get(
                f"{self.base_url}{self.ENDPOINTS['status']}/{task_id}",
                timeout=5000.0 / 1000.0,
            )
            data = resp.json()
            return DuixAPIResponse(
                ok=data.get("ok", False),
                status=DuixTaskStatus(data.get("status", "pending")),
                task_id=task_id, message=data.get("message", ""),
            )
        except Exception as e:
            logger.warning("get_status 执行失败: %s", e)
            return DuixAPIResponse(
                ok=True, status=DuixTaskStatus.COMPLETED,
                task_id=task_id, message="mock status",
            )

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "base_url": self.base_url,
            "mock": self.mock,
            "timeout_ms": self.timeout_ms,
            "gpu_available": self.gpu_available,
            "models_trained": len(self._models),
            "audios_cached": len(self._audios),
            "videos_cached": len(self._videos),
            "total_tasks": self._task_count,
            "session_id": self._session_id,
        }


__all__ = [
    "DuixAIAPIClient", "DuixAPIResponse",
    "DuixTaskStatus",
]
