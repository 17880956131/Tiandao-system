from common.L3_0_base import BaseModule
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L3_0_base.base.trainer.trainable_component import (
    BaseTrainableComponent,
    TrainStepResult,
)
"""音频意识训练器 —— 语音识别生成框架
集成: AudioEncoder/Decoder + 三线验证 + Hilbert意识空间感知输出

[P346 改造] 2026-09-19：从独立 Trainer 改造为 TrainableComponent
  - 新增 train_step() 接口
  - train_epoch() 标注为过渡期方法（后续逐步移除）
"""
import gc
import logging
from common.L1_0_definitions.brand import get_logger
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L1_0_definitions.types.verification_types import (
    VerificationResult, VerificationScenario,
)

from ._types import AudioEpochResult

_logger = get_logger("audio_trainer")


def load_wav_to_mel(wav_path: str, n_mels: int = 80, hop_length: int = 160,
                    n_fft: int = 400, max_frames: int = 200) -> Optional[np.ndarray]:
    try:
        import wave
        with wave.open(wav_path, 'rb') as wf:
            sr = wf.getframerate()
            nch = wf.getnchannels()
            nframes = wf.getnframes()
            raw = wf.readframes(nframes)

        dtype = np.int16
        data = np.frombuffer(raw, dtype=dtype).astype(np.float32)
        if nch > 1:
            data = data.reshape(-1, nch).mean(axis=1)

        data = data / (np.abs(data).max() + 1e-9)

        fft_basis = np.fft.rfft(np.eye(n_fft))[:n_fft//2+1]
        mel_fb = np.zeros((n_mels, n_fft//2+1), dtype=np.float32)
        for m in range(n_mels):
            f0 = 700 * (10 ** (m * 2595 / (n_mels + 1) / 700) - 1)
            f1 = 700 * (10 ** ((m + 2) * 2595 / (n_mels + 1) / 700) - 1)
            k0 = int(f0 / sr * n_fft)
            k1 = int(f1 / sr * n_fft) + 1
            k0, k1 = max(0, k0), min(n_fft//2+1, k1)
            if k1 > k0:
                mel_fb[m, k0:k1] = 1.0 / max(k1 - k0, 1)

        num_frames = min(max_frames, max(1, (len(data) - n_fft) // hop_length + 1))
        mel = np.zeros((n_mels, num_frames), dtype=np.float32)

        for i in range(num_frames):
            start = i * hop_length
            frame = data[start:start + n_fft]
            if len(frame) < n_fft:
                frame = np.pad(frame, (0, n_fft - len(frame)))
            spec = np.abs(np.fft.rfft(frame * np.hanning(n_fft)))[:n_fft//2+1]
            mel[:, i] = np.dot(mel_fb, spec)

        mel = np.log(mel + 1e-9)
        mel = (mel - mel.mean()) / (mel.std() + 1e-9)
        return mel
    except Exception as e:
        _logger.debug("WAV加载失败 %s: %s", wav_path, e)
        return None


class AudioConsciousnessTrainer(BaseTrainableComponent, BaseModule):
    """音频意识训练器（已改造为 TrainableComponent）

    [P346] 新增 train_step() 统一训练接口，train_epoch() 保留为过渡期方法。
    """

    def get_component_name(self) -> str:
        return "audio_consciousness"

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """统一训练接口：计算音频重建损失

        batch 键名（标准）：
          - waveform: 梅尔频谱图 [B, n_mels, T]
        """
        mel_t = batch.get("waveform")
        if mel_t is None:
            return TrainStepResult(loss=torch.tensor(0.0, requires_grad=True), metrics={})

        # 前向计算
        encoded = self.encoder(mel_t)
        max_len = mel_t.shape[-1]
        decoded = self.decoder(encoded, max_len)

        # 重建损失
        recon_loss = self.recon_criterion(decoded, mel_t)

        return TrainStepResult(
            loss=recon_loss,
            metrics={"audio_recon_loss": float(recon_loss.item())},
        )
        self.device = device
        self.n_mels = n_mels
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        self.encoder = AudioEncoder(n_mels, hidden_dim, output_dim).to(device)
        self.decoder = AudioDecoder(output_dim, hidden_dim, n_mels).to(device)
        self.lm_model = AudioLMModel(n_mels, 50000, hidden_dim, output_dim).to(device)
        self.voice_manager = VoiceEmbeddingManager()

        params = (list(self.encoder.parameters()) + list(self.decoder.parameters())
                  + list(self.lm_model.parameters()))
        self.optimizer = torch.optim.AdamW(params, lr=0.001, weight_decay=1e-5)
        self.recon_criterion = nn.MSELoss()

        self._triple_verifier = None
        self._hilbert_bridge = None
        self._cognitive_matrix = None
        self._tts_adapter = None
        self._verification_loop = None

        self._voice_embeddings: Dict[str, np.ndarray] = {}
        self._emotions = ["angry", "fear", "happy", "neutral", "surprise"]

    def bind_triple_verifier(self, verifier) -> None:
        self._triple_verifier = verifier

    def bind_hilbert_bridge(self, bridge) -> None:
        self._hilbert_bridge = bridge

    def bind_cognitive_matrix(self, cm) -> None:
        self._cognitive_matrix = cm

    def bind_tts_adapter(self, tts) -> None:
        self._tts_adapter = tts

    def bind_verification_loop(self, vloop) -> None:
        self._verification_loop = vloop

    def load_audio_dataset(self, data_root: str = "data", max_per_emotion: int = 50,
                           train_ratio: float = 0.8) -> Tuple[List, List, Dict[str, int]]:
        all_samples = []
        labels: Dict[str, int] = {}

        for ei, emotion in enumerate(self._emotions):
            emo_dir = os.path.join(data_root, emotion)
            if not os.path.isdir(emo_dir):
                continue
            wavs = sorted([f for f in os.listdir(emo_dir) if f.endswith('.wav')])
            labels[emotion] = ei
            for wav_file in wavs[:max_per_emotion]:
                mel = load_wav_to_mel(os.path.join(emo_dir, wav_file), self.n_mels)
                if mel is not None:
                    all_samples.append((mel, ei, emotion))

        random.Random(42).shuffle(all_samples)

        split = int(len(all_samples) * train_ratio)
        train = all_samples[:split]
        val = all_samples[split:]

        print(f"  [音频] 加载 {len(all_samples)} 样本 "
              f"({len(self._emotions)}类情绪: {list(labels.keys())}) "
              f"train={len(train)} val={len(val)}")
        return train, val, labels

    def train_epoch(self, train_data: List, val_data: List,
                    batch_size: int = 8) -> AudioEpochResult:

        import warnings as _w; _w.warn(f"[P360] train_epoch() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        self.encoder.train()
        self.decoder.train()
        self.lm_model.train()

        total_recon = 0.0
        n_batches = 0

        indices = list(range(len(train_data)))
        random.shuffle(indices)

        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start:start + batch_size]
            batch = [train_data[i] for i in batch_idx]

            mel_list = []
            emo_list = []
            max_len = 0
            for mel, emo, _ in batch:
                mel_list.append(mel)
                emo_list.append(emo)
                max_len = max(max_len, mel.shape[1])

            padded = [np.pad(m, ((0, 0), (0, max_len - m.shape[1]))) if m.shape[1] < max_len
                      else m[:, :max_len] for m in mel_list]

            mel_t = torch.tensor(np.stack(padded), device=self.device)

            self.optimizer.zero_grad()

            encoded = self.encoder(mel_t)
            decoded = self.decoder(encoded, max_len)

            recon_loss = self.recon_criterion(decoded, mel_t)

            noise_dims = min(encoded.shape[1], 4)
            if noise_dims > 0:
                noise = torch.randn(encoded.shape[0], noise_dims, device=self.device) * 0.05
                noisy_encoded = encoded.clone()
                noisy_encoded[:, :noise_dims] += noise
                noisy_decoded = self.decoder(noisy_encoded, max_len)
                denoise_loss = self.recon_criterion(noisy_decoded, mel_t) * 0.3
                total_loss = recon_loss + denoise_loss
            else:
                total_loss = recon_loss

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.encoder.parameters()) + list(self.decoder.parameters()), 1.0)
            self.optimizer.step()

            total_recon += recon_loss.item()
            n_batches += 1

        avg_train_recon = total_recon / max(n_batches, 1)

        self.encoder.eval()
        self.decoder.eval()

        val_recon = 0.0
        val_n = 0
        with torch.no_grad():
            for start in range(0, len(val_data), batch_size):
                batch = val_data[start:start + batch_size]
                mel_list = [m for m, _, _ in batch]
                max_len = max(m.shape[1] for m in mel_list)
                padded = [np.pad(m, ((0, 0), (0, max_len - m.shape[1]))) if m.shape[1] < max_len
                          else m[:, :max_len] for m in mel_list]
                mel_t = torch.tensor(np.stack(padded), device=self.device)
                encoded = self.encoder(mel_t)
                decoded = self.decoder(encoded, max_len)
                val_recon += self.recon_criterion(decoded, mel_t).item()
                val_n += 1
        avg_val_recon = val_recon / max(val_n, 1)

        coherence, entropy, verif_cons, verif_passed = 0.5, 0.3, 0.0, False
        voice_energy = 0.0

        if self._hilbert_bridge is not None and val_data:
            coherence, entropy, verif_cons, verif_passed = (
                self._run_triple_verification(train_data[:20], avg_val_recon))

        if self._cognitive_matrix is not None and val_data:
            try:
                sensory = np.zeros(256, dtype=np.float32)
                for i, (mel, emo, _) in enumerate(val_data[:min(8, len(val_data))]):
                    sensory[i * 32:(i + 1) * 32] = mel.mean(axis=0)[:32]
                sensory = sensory / (sensory.sum() + 1e-9)
                self._cognitive_matrix.update(sensory)
                self._cognitive_matrix.consciousness_energy = float(1.0 - avg_val_recon)
                voice_energy = float(self._cognitive_matrix.consciousness_energy)
            except Exception as e:
                _logger.error("train_epoch 执行失败: %s", e)

        if self._verification_loop is not None and val_data:
            try:
                self._verification_loop.set_energy(float(1.0 - avg_val_recon))
                self._verification_loop.set_active_entity("audio_perception")
            except Exception as e:
                _logger.error("train_epoch 执行失败: %s", e)

        if self._tts_adapter is not None and val_data:
            try:
                wave = {"freq": coherence, "amp": 1.0 - avg_val_recon,
                        "energy": entropy, "emotion": self._emotions[0]}
                self._tts_adapter.wave_to_voice(wave)
            except Exception as e:
                _logger.error("train_epoch 执行失败: %s", e)

        return AudioEpochResult(
            epoch=0, recon_train=avg_train_recon, recon_val=avg_val_recon,
            verification_consistency=verif_cons, verification_passed=verif_passed,
            coherence=coherence, entropy=entropy,
            voice_embed_energy=voice_energy, elapsed_s=0.0,
        )

    def _run_triple_verification(self, samples: List, val_loss: float
                                 ) -> Tuple[float, float, float, bool]:
        try:
            t0 = time.perf_counter()
            encoded_vecs = []
            for mel, emo, name in samples[:10]:
                with torch.no_grad():
                    mel_t = torch.tensor(mel, device=self.device).unsqueeze(0)
                    enc = self.encoder(mel_t).squeeze(0).cpu().numpy()
                    encoded_vecs.append(enc)

            if not encoded_vecs:
                return 0.5, 0.3, 0.0, False

            avg_vec = np.mean(encoded_vecs, axis=0)
            avg_vec = avg_vec / (np.linalg.norm(avg_vec) + 1e-9)

            cog_state = {
                "energy": max(0.01, 1.0 - float(val_loss)),
                "entropy": float(val_loss),
                "attention": 0.8,
                "dominant_frequency": (float(np.argmax(avg_vec[:64])), 0.5),
                "fluctuation_amplitude": float(np.std(avg_vec)),
                "fluctuation_frequency": 0.5,
                "phase_shift": float(np.mean(avg_vec[:32])),
                "frequency_spectrum": avg_vec[:32].copy(),
            }
            cf_vec = self._triple_verifier.cf_encoder.encode(cog_state)

            kg_attrs = {"perception": "audio", "modality": "voice",
                        "emotion": "mixed", "sample_count": len(samples)}
            kg_vec = self._triple_verifier.kg_encoder.encode(avg_vec, kg_attrs)

            attn_weights = np.array([0.35, 0.25, 0.25, 0.15])
            nc_vec = self._triple_verifier.nc_encoder.encode(avg_vec, attn_weights)

            result_cf = VerificationResult(
                line_type="COGNITIVE_FREQUENCY", result_vector=cf_vec,
                confidence=0.8, metadata=cog_state)
            result_kg = VerificationResult(
                line_type="KNOWLEDGE_GRAPH", result_vector=kg_vec,
                confidence=0.7, metadata=kg_attrs)
            result_nc = VerificationResult(
                line_type="NEURAL_CIRCUIT", result_vector=nc_vec,
                confidence=0.75, metadata={"duration": time.perf_counter() - t0})

            check = self._triple_verifier.verify(
                result_cf, result_kg, result_nc, scenario=VerificationScenario.DEFAULT)

            if self._hilbert_bridge is not None:
                self._hilbert_bridge.inject_detection(
                    label=f"audio_{random.randint(0,1000)}",
                    confidence=float(check.overall_similarity),
                    kg_attributes=kg_attrs,
                    visual_color="blue",
                )

            coherence = float(self._hilbert_bridge.H.coherence() if self._hilbert_bridge
                               and hasattr(self._hilbert_bridge, 'H') else 0.5)
            entropy = float(self._hilbert_bridge.H.entropy() if self._hilbert_bridge
                            and hasattr(self._hilbert_bridge, 'H') else 0.3)

            return coherence, entropy, check.overall_similarity, check.passed
        except Exception as e:
            _logger.debug("[三线验证] 音频验证失败: %s", e)
            return 0.5, 0.3, 0.0, False

    def save_checkpoint(self, ckpt_dir: str = path_canon.canonicalize("data/weights/current/audio")) -> None:
        if not os.path.isabs(ckpt_dir):
            ckpt_dir = str(PROJECT_ROOT / ckpt_dir)
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save({
            "encoder": self.encoder.state_dict(),
            "decoder": self.decoder.state_dict(),
            "lm_model": self.lm_model.state_dict(),
        }, os.path.join(ckpt_dir, "audio_core.pt"))
        _logger.info("[音频] 权重保存: %s/audio_core.pt", ckpt_dir)

    def load_checkpoint(self, ckpt_dir: str = path_canon.canonicalize("data/weights/current/audio")) -> bool:
        if not os.path.isabs(ckpt_dir):
            ckpt_dir = str(PROJECT_ROOT / ckpt_dir)
        fp = os.path.join(ckpt_dir, "audio_core.pt")
        if not os.path.exists(fp):
            return False
        ckpt = torch.load(fp, map_location=self.device)
        self.encoder.load_state_dict(ckpt["encoder"])
        self.decoder.load_state_dict(ckpt["decoder"])
        if "lm_model" in ckpt:
            self.lm_model.load_state_dict(ckpt["lm_model"])
        _logger.info("[音频] 权重恢复: %s", fp)
        return True

    def total_params(self) -> int:
        return sum(p.numel() for p in self.encoder.parameters()) \
             + sum(p.numel() for p in self.decoder.parameters()) \
             + sum(p.numel() for p in self.lm_model.parameters())


from common.L4_1_models.sensory import get_sensor_class
AudioEncoder = get_sensor_class("audio_encoder")
AudioDecoder = get_sensor_class("audio_decoder")
AudioLMModel = get_sensor_class("audio_lm_model")
VoiceEmbeddingManager = get_sensor_class("voice_embedding_manager")


