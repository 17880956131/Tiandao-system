from __future__ import annotations

from common.L3_0_base import BaseModule
import logging
from typing import Any, Dict, Optional

import numpy as np

_logger = logging.getLogger("PipelinePreprocessor")


class PipelinePreprocessor(BaseModule):
    def __init__(self, target_size: tuple = (32, 32), latent_dim: int = 128,
                 sensory_dim: int = 256):
        self.target_size = target_size
        self.latent_dim = latent_dim
        self.sensory_dim = sensory_dim
        self._last_preprocessed: Dict[str, Any] = {}
        self._frame_counter = 0

    def preprocess(self, raw_frame: np.ndarray) -> Dict[str, Any]:
        self._frame_counter += 1
        h, w = raw_frame.shape[:2]
        import cv2

        small = cv2.resize(raw_frame, self.target_size)

        if len(small.shape) == 3:
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        else:
            gray = small

        normalized = small.astype(np.float32) / 255.0

        edges = cv2.Canny(
            (gray * 255).astype(np.uint8) if gray.dtype == np.float32 else gray,
            50, 150,
        )

        flat = normalized.flatten()[:self.sensory_dim]
        if flat.size < self.sensory_dim:
            flat = np.pad(flat, (0, self.sensory_dim - flat.size))

        result = {
            "raw_shape": (h, w),
            "resized": small,
            "gray": gray,
            "normalized": normalized,
            "edges": edges,
            "sensory_vector": flat.astype(np.float32),
            "frame_index": self._frame_counter,
            "preprocessed": True,
        }
        self._last_preprocessed = result
        return result

    @property
    def last_preprocessed(self) -> Dict[str, Any]:
        return dict(self._last_preprocessed)

    @property
    def frame_counter(self) -> int:
        return self._frame_counter


class GPUInferenceEngine(BaseModule):
    def __init__(self, max_batch: int = 8):
        self._model = None
        self._device = "cpu"
        self._max_batch = max_batch
        self._batch_buffer: list = []
        self._batch_ready = False
        self._last_batch_result: Optional[Dict[str, Any]] = None

        self._detect_device()

    def _detect_device(self):
        # [收口 2026-08-18] 原自建 cuda→mps 探测 → 注册表 perception.gpu_inference 降级链
        try:
            import torch
            from common.L2_0_tools.hardware.device_role import resolve_device_default
            self._device = resolve_device_default(None, "perception.gpu_inference")
            _logger.info("[GPUInference] 设备=%s batch=%d", self._device, self._max_batch)
        except Exception as e:
            _logger.debug("_detect_device 执行失败: %s", e)
            _logger.info("[GPUInference] 设备=cpu (torch未就绪)")

    def set_model(self, model):
        self._model = model
        try:
            import torch
            self._model.to(self._device)
        except Exception as e:
            _logger.warning("set_model 执行失败: %s", e)

    def is_ready(self) -> bool:
        return self._model is not None

    def queue_frame(self, sensory_vector: np.ndarray):
        self._batch_buffer.append(sensory_vector)
        self._batch_ready = len(self._batch_buffer) >= self._max_batch

    def infer_batch(self, force: bool = False) -> Optional[Dict[str, Any]]:
        if not self._batch_buffer:
            return None
        if not force and not self._batch_ready:
            return None

        try:
            import torch
            batch = np.stack(self._batch_buffer[-self._max_batch:])
            t = torch.tensor(batch, dtype=torch.float32, device=self._device)

            with torch.no_grad():
                latents = self._model.encode_sensory(t)

            self._last_batch_result = {
                "latents": latents.cpu().numpy(),
                "batch_size": len(batch),
                "device": self._device,
                "latent_dim": latents.shape[-1],
            }
            self._batch_buffer.clear()
            self._batch_ready = False
            return self._last_batch_result
        except Exception as e:
            _logger.debug("[GPUInference] batch失败: %s", str(e)[:80])
            return self._infer_single()

    def infer_single(self, sensory_vector: np.ndarray) -> Dict[str, Any]:
        result = self._infer_single(sensory_vector)
        self._batch_buffer.clear()
        self._batch_ready = False
        return result

    def _infer_single(self, sensory_vector: Optional[np.ndarray] = None) -> Dict[str, Any]:
        if sensory_vector is None and self._batch_buffer:
            sensory_vector = self._batch_buffer[-1]
        if sensory_vector is None:
            return {"latents": np.zeros((1, 128), dtype=np.float32), "batch_size": 0}

        try:
            import torch
            t = torch.tensor(sensory_vector, dtype=torch.float32,
                             device=self._device).unsqueeze(0)
            with torch.no_grad():
                latent = self._model.encode_sensory(t)
            return {
                "latents": latent.cpu().numpy(),
                "batch_size": 1,
                "device": self._device,
                "latent_dim": latent.shape[-1],
            }
        except Exception as e:
            _logger.warning("_infer_single 执行失败: %s", e)
            return {"latents": np.zeros((1, 128), dtype=np.float32), "batch_size": 0}

    @property
    def device(self) -> str:
        return self._device


class SemanticVerifier(BaseModule):
    def __init__(self):
        self._model = None

    def set_model(self, model):
        self._model = model

    def encode_text(self, text: str, dim: int = 128) -> np.ndarray:
        if self._model is None:
            return self._hash_encode(text, dim)

        try:
            import torch
            sensory = self._text_to_sensory(text)
            t = torch.tensor(sensory, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                latent = self._model.encode_sensory(t)
            return latent.numpy().flatten()[:dim]
        except Exception as e:
            _logger.warning("encode_text 执行失败: %s", e)
            return self._hash_encode(text, dim)

    def verify(self, concept_text: str, reference_vector: np.ndarray) -> Dict[str, Any]:
        concept_vec = self.encode_text(concept_text, len(reference_vector))
        dot = float(np.dot(concept_vec, reference_vector))
        nrm = (np.linalg.norm(concept_vec) * np.linalg.norm(reference_vector)) or 1e-12
        cos_sim = max(0.0, dot / nrm)
        return {
            "cosine_similarity": round(cos_sim, 4),
            "verified": cos_sim > 0.3,
            "concept": concept_text,
            "method": "model_semantic" if self._model else "hash_fallback",
        }

    @staticmethod
    def _hash_encode(text: str, dim: int = 128) -> np.ndarray:
        import hashlib
        feat = np.zeros(dim, dtype=np.float32)
        for word in text.split()[:64]:
            h = int(hashlib.md5(word.encode()).hexdigest()[:8], 16)
            feat[h % dim] += 1.0
        norm = np.linalg.norm(feat) or 1e-12
        return feat / norm

    @staticmethod
    def _text_to_sensory(text: str, dim: int = 256) -> np.ndarray:
        import hashlib
        words = text.split()[:128]
        vec = np.zeros(dim, dtype=np.float32)
        for i, word in enumerate(words):
            h = int(hashlib.md5(word.encode()).hexdigest()[:8], 16)
            vec[h % dim] += 1.0 / (1.0 + 0.05 * i)
        norm = np.linalg.norm(vec) or 1e-12
        return vec / norm


_preprocessor = PipelinePreprocessor()
_gpu_engine = GPUInferenceEngine()
_semantic_verifier = SemanticVerifier()


def get_preprocessor() -> PipelinePreprocessor:
    return _preprocessor


def get_gpu_engine() -> GPUInferenceEngine:
    return _gpu_engine


def get_semantic_verifier() -> SemanticVerifier:
    return _semantic_verifier
