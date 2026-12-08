# -*- coding: utf-8 -*-
"""
音频模型实现
实现类似PersonaPlex的音频编解码器和语言模型

[P117 补丁B1] AudioEncoder新增SER（语音情感识别）头：
  - emotion_head: 6类情感分类
  - tone_head: 4类语气分类
  - prosody_head: 韵律统计
原有forward()接口不变，零回归。
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Dict, List


from common.L3_0_base import BaseModule, DecoderContractMixin
from common.L4_1_models.sensory.variants.audio_encoder_trainable_mixin import AudioEncoderTrainableMixin


class _CompatGroupNorm(nn.GroupNorm):
    """[P879-5] GroupNorm 兼容层：替代 BatchNorm1d，消除 batch=1 时 BN 批均值归零、
    经 AdaptiveAvgPool1d 池化后特征趋零的结构性死锁。

    - 归一化按"单样本内部通道组"进行，与 batch 大小无关，batch=1 同样稳定；
    - 注册旧 BN 的 running_mean/running_var/num_batches_tracked 仅作 checkpoint
      键承载（不参与归一化），保证部署端 strict=True load_state_dict 不丢键；
    - 补 num_features 别名（GroupNorm 原生只有 num_channels），兼容旧调用方读取。
    """

    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5):
        super().__init__(num_groups, num_channels, eps=eps, affine=True)
        self.num_features = num_channels
        self.register_buffer("running_mean", torch.zeros(num_channels))
        self.register_buffer("running_var", torch.ones(num_channels))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))


class AudioEncoder(nn.Module, AudioEncoderTrainableMixin):
    """音频编码器

    [P117] 新增SER头：情感+语气+韵律识别。
    原有forward()接口不变，零回归。
    """

    # [P117] SER类别定义
    EMOTION_LABELS = ["neutral", "happy", "sad", "angry", "surprised", "fearful"]
    TONE_LABELS = ["statement", "question", "imperative", "exclamation"]

    def __init__(self, input_dim: int = 80, hidden_dim: int = 512, output_dim: int = 256,
                 sample_rate: int = 16000, enable_ser: bool = True,
                 enable_decoder: bool = False, decoder_config: Optional[Dict] = None,
                 mel_time_steps: int = 100):
        super().__init__()
        self.input_dim = input_dim
        self.sample_rate = sample_rate
        self._mel_filterbank = None  # 懒加载mel滤波器组
        self.enable_ser = enable_ser
        # [P155 2026-09-01] 音频重构解码器参数（延迟到conv_layers定义后初始化）
        self.enable_decoder = enable_decoder
        self.mel_time_steps = mel_time_steps
        self._decoder_config_input = decoder_config

        self.conv_layers = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            _CompatGroupNorm(8, hidden_dim),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            _CompatGroupNorm(8, hidden_dim),
            nn.Conv1d(hidden_dim, output_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            _CompatGroupNorm(8, output_dim)
        )

        self.pooling = nn.AdaptiveAvgPool1d(1)
        
        # [P155 2026-09-01] 音频重构解码器（配置驱动）
        # 必须在conv_layers定义后初始化，因为_build_decoder需要访问conv_layers
        self.decoder_config = self._decoder_config_input or self._get_default_decoder_config()
        self.decoder = None
        if self.enable_decoder:
            self._build_decoder()

        # [P117] SER头（情感+语气+韵律）
        if self.enable_ser:
            ser_hidden = 128
            self.emotion_head = nn.Sequential(
                nn.Linear(output_dim, ser_hidden),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(ser_hidden, len(self.EMOTION_LABELS)),
            )
            self.tone_head = nn.Sequential(
                nn.Linear(output_dim, ser_hidden),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(ser_hidden, len(self.TONE_LABELS)),
            )
            # 韵律统计头：6维（pitch_mean/pitch_std/energy_mean/energy_std/rate_mean/rate_std）
            self.prosody_head = nn.Sequential(
                nn.Linear(output_dim, ser_hidden),
                nn.ReLU(),
                nn.Linear(ser_hidden, 6),
            )
        else:
            self.emotion_head = None
            self.tone_head = None
            self.prosody_head = None

    def grow_output_dim(self, new_output_dim: int) -> dict:
        """[P213-R4] SIOF 增长：扩展编码输出维度。

        安全策略：只增不减；旧维度权重逐元素保留，新维度零初始化。
        重建 conv 末层 + BatchNorm + SER 头输入层；decoder 若启用则一并重建。
        """
        cur_dim = getattr(self, "output_dim", None)
        if cur_dim is None:
            cur_dim = self.conv_layers[8].num_features  # 末层BN通道=编码输出维度
        if new_output_dim <= cur_dim:
            return {"status": "noop", "old": cur_dim, "new": cur_dim}
        import torch.nn as nn
        old = cur_dim
        device = self.conv_layers[0].weight.device
        # 1) 重建 conv_layers 末段: Conv1d(hidden→new) + ReLU + BN(new)
        hidden = self.conv_layers[2].num_features  # 第2个BN的通道=hidden_dim
        new_conv = nn.Conv1d(hidden, new_output_dim, kernel_size=3, padding=1).to(device)
        old_conv = self.conv_layers[6]  # 第3个Conv1d
        old_bn = self.conv_layers[8]    # 第3个BN
        with torch.no_grad():
            new_conv.weight[:old] = old_conv.weight.data
            new_conv.bias[:old] = old_conv.bias.data
            nn.init.zeros_(new_conv.weight[old:])
            nn.init.zeros_(new_conv.bias[old:])
        # [P879-5] 末层归一化已由 BatchNorm1d 改为 _CompatGroupNorm（保持组归一化）
        new_bn = _CompatGroupNorm(8, new_output_dim).to(device)
        with torch.no_grad():
            new_bn.weight[:old] = old_bn.weight.data
            new_bn.bias[:old] = old_bn.bias.data
            new_bn.running_mean[:old] = old_bn.running_mean.data
            new_bn.running_var[:old] = old_bn.running_var.data
            new_bn.num_batches_tracked = old_bn.num_batches_tracked
        self.conv_layers[6] = new_conv
        self.conv_layers[8] = new_bn
        # 2) SER 头输入层重建（emotion/tone/prosody 的 Linear[0]）
        if self.enable_ser:
            for head_name in ('emotion_head', 'tone_head', 'prosody_head'):
                head = getattr(self, head_name, None)
                if head is None:
                    continue
                first = head[0]
                new_first = nn.Linear(new_output_dim, first.out_features).to(device)
                with torch.no_grad():
                    new_first.weight[:, :old] = first.weight.data
                    new_first.bias = first.bias
                    nn.init.zeros_(new_first.weight[:, old:])
                head[0] = new_first
        # 3) decoder 重建（若启用）
        if self.enable_decoder and self.decoder is not None:
            self.decoder = None
            self._build_decoder()
        self.output_dim = new_output_dim
        self._param_version = getattr(self, '_param_version', 0) + 1
        return {"status": "grown", "old": old, "new": new_output_dim}

    def get_param_version(self) -> int:
        """[P213-R1] 参数版本号：结构增长后自增，供装配方重建优化器。"""
        return int(getattr(self, "_param_version", 0))

    # ══════════════════════════════════════════════════════════════
    # [P155 2026-09-01] 音频重构解码器相关方法
    # ══════════════════════════════════════════════════════════════

    def _get_default_decoder_config(self) -> Dict:
        """获取默认解码器配置"""
        mel_output_dim = self.input_dim * self.mel_time_steps  # 80*100 = 8000
        return {
            "hidden_dims": [512, 1024],
            "output_dim": mel_output_dim,
            "activation": "relu",
            "output_activation": "sigmoid",
            "dropout": 0.0,
        }

    def _build_decoder(self):
        """构建音频重构解码器（从特征向量重构mel频谱图）"""
        cfg = self.decoder_config
        layers = []
        prev_dim = self.conv_layers[-1].num_features if hasattr(self.conv_layers[-1], "num_features") else 256

        for hidden_dim in cfg.get("hidden_dims", [512, 1024]):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if cfg.get("activation", "relu") == "relu":
                layers.append(nn.ReLU())
            elif cfg.get("activation") == "gelu":
                layers.append(nn.GELU())
            if cfg.get("dropout", 0) > 0:
                layers.append(nn.Dropout(cfg["dropout"]))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, cfg["output_dim"]))
        if cfg.get("output_activation", "sigmoid") == "sigmoid":
            layers.append(nn.Sigmoid())
        elif cfg.get("output_activation") == "tanh":
            layers.append(nn.Tanh())

        self.decoder = nn.Sequential(*layers)

    def encode_flat(self, mel_flat: torch.Tensor) -> torch.Tensor:
        """从展平的mel频谱图编码特征向量

        Args:
            mel_flat: (batch, 80*100) 展平的mel频谱图

        Returns:
            (batch, output_dim) 编码特征向量
        """
        batch_size = mel_flat.size(0)
        # Reshape到 (batch, 80, 100)
        mel = mel_flat.reshape(batch_size, self.input_dim, self.mel_time_steps)
        # 编码
        features = self.forward(mel)  # (batch, output_dim)
        return features

    def reconstruct_flat(self, mel_flat: torch.Tensor) -> torch.Tensor:
        """从展平的mel频谱图重建（编码→解码）

        Args:
            mel_flat: (batch, 80*100) 展平的mel频谱图

        Returns:
            (batch, 80*100) 重建的mel频谱图
        """
        if self.decoder is None:
            raise RuntimeError("解码器未启用，请设置enable_decoder=True")
        features = self.encode_flat(mel_flat)  # (batch, output_dim)
        recon = self.decoder(features)  # (batch, 80*100)
        return recon

    def reconstruct(self, mel: torch.Tensor) -> torch.Tensor:
        """从mel频谱图重建（编码→解码）

        Args:
            mel: (batch, 80, 100) mel频谱图

        Returns:
            (batch, 80, 100) 重建的mel频谱图
        """
        if self.decoder is None:
            raise RuntimeError("解码器未启用，请设置enable_decoder=True")
        batch_size = mel.size(0)
        # 展平
        mel_flat = mel.reshape(batch_size, -1)  # (batch, 80*100)
        # 重建
        recon_flat = self.reconstruct_flat(mel_flat)  # (batch, 80*100)
        # Reshape回 (batch, 80, 100)
        recon = recon_flat.reshape(batch_size, self.input_dim, self.mel_time_steps)
        return recon

    def train_sensory_step(self, mel: Optional[torch.Tensor] = None,
                            mel_flat: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """听觉区域自监督训练步骤（音频重构）

        Args:
            mel: (batch, 80, 100) mel频谱图（可选）
            mel_flat: (batch, 80*100) 展平的mel频谱图（可选）

        Returns:
            {"loss": 重构损失, "recon_loss": 重构损失, "metrics": {...}}
        """
        if self.decoder is None:
            return {"loss": torch.tensor(0.0), "error": "解码器未启用"}

        # 处理输入
        if mel_flat is not None:
            batch_size = mel_flat.size(0)
            mel_input = mel_flat
        elif mel is not None:
            batch_size = mel.size(0)
            mel_input = mel.reshape(batch_size, -1)  # 展平
        else:
            return {"loss": torch.tensor(0.0), "error": "未提供输入"}

        # 归一化到[0,1]
        mel_min = mel_input.min()
        mel_max = mel_input.max()
        if mel_max > mel_min:
            mel_norm = (mel_input - mel_min) / (mel_max - mel_min)
        else:
            mel_norm = torch.zeros_like(mel_input)

        # 编码→解码→重构
        recon = self.reconstruct_flat(mel_norm)  # (batch, 80*100)

        # 计算重构损失
        recon_loss = ((recon - mel_norm) ** 2).mean()

        return {
            "loss": recon_loss,
            "recon_loss": recon_loss,
            "metrics": {
                "recon_mse": recon_loss.item(),
                "input_mean": mel_norm.mean().item(),
                "recon_mean": recon.mean().item(),
            }
        }

    def _create_mel_filterbank(self, n_fft: int = 512, n_mels: int = 80):
        """创建简单的mel滤波器组（不依赖librosa/torchaudio）"""
        sr = self.sample_rate
        # mel频率刻度
        def hz_to_mel(hz):
            return 2595.0 * np.log10(1.0 + hz / 700.0)
        def mel_to_hz(mel):
            return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

        low_mel = hz_to_mel(0)
        high_mel = hz_to_mel(sr // 2)
        mel_points = np.linspace(low_mel, high_mel, n_mels + 2)
        hz_points = mel_to_hz(mel_points)
        bin_points = np.floor((n_fft // 2 + 1) * hz_points / (sr // 2)).astype(int)

        filterbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
        for i in range(n_mels):
            for j in range(bin_points[i], bin_points[i + 1]):
                if bin_points[i + 1] > bin_points[i]:
                    filterbank[i, j] = (j - bin_points[i]) / (bin_points[i + 1] - bin_points[i])
            for j in range(bin_points[i + 1], bin_points[i + 2]):
                if bin_points[i + 2] > bin_points[i + 1]:
                    filterbank[i, j] = (bin_points[i + 2] - j) / (bin_points[i + 2] - bin_points[i + 1])
        return torch.from_numpy(filterbank)

    def _waveform_to_mel(self, waveform: np.ndarray) -> torch.Tensor:
        """原始波形 → mel频谱图 (80, T)"""
        if isinstance(waveform, torch.Tensor):
            waveform = waveform.detach().cpu().numpy()
        waveform = waveform.flatten().astype(np.float32)

        # 归一化
        if np.abs(waveform).max() > 1.0:
            waveform = waveform / 32768.0 if waveform.max() > 1.5 else waveform / (np.abs(waveform).max() + 1e-8)

        n_fft = 512
        hop_length = 160  # 10ms @ 16kHz
        n_mels = self.input_dim

        # STFT
        if len(waveform) < n_fft:
            waveform = np.pad(waveform, (0, n_fft - len(waveform)))

        window = np.hanning(n_fft).astype(np.float32)
        n_frames = 1 + (len(waveform) - n_fft) // hop_length
        if n_frames < 1:
            n_frames = 1
        spec = np.zeros((n_fft // 2 + 1, n_frames), dtype=np.float32)
        for i in range(n_frames):
            start = i * hop_length
            frame = waveform[start:start + n_fft] * window
            fft = np.fft.rfft(frame)
            spec[:, i] = np.abs(fft)

        # 应用mel滤波器组
        if self._mel_filterbank is None:
            self._mel_filterbank = self._create_mel_filterbank(n_fft, n_mels)
        mel = torch.mm(self._mel_filterbank, torch.from_numpy(spec))
        # log-mel
        mel = torch.log1p(mel)
        return mel  # (n_mels, n_frames)

    def encode(self, audio_data) -> Dict:
        """全脑pipeline接口：接收原始音频波形，返回编码特征

        Args:
            audio_data: np.ndarray 原始波形(float32 [-1,1]) 或 torch.Tensor

        Returns:
            {"audio_features": List[float], "energy": float, ...}
        """
        try:
            import torch
            mel = self._waveform_to_mel(audio_data)
            # 自适应长度到100帧
            target_len = 100
            if mel.size(1) < target_len:
                mel = torch.nn.functional.pad(mel, (0, target_len - mel.size(1)))
            else:
                mel = mel[:, :target_len]
            mel = mel.unsqueeze(0)  # (1, 80, 100)

            self.eval()
            with torch.no_grad():
                features = self.forward(mel)  # (1, output_dim)
            feat_np = features[0].cpu().numpy()

            energy = float(np.sqrt(np.mean(np.asarray(audio_data).flatten() ** 2))) if hasattr(audio_data, '__len__') else 0.0
            result = {
                'audio_features': feat_np.tolist(),
                'energy': energy,
                'feature_dim': self.conv_layers[-1].num_features if hasattr(self.conv_layers[-1], 'num_features') else 256,
            }
            # [P117] 如果SER启用，附加情感/语气识别结果
            if self.enable_ser and self.emotion_head is not None:
                with torch.no_grad():
                    ser = self.forward_with_ser(mel)
                result['emotion'] = ser['emotion_label']
                result['emotion_probs'] = ser['emotion_probs'].tolist()
                result['tone'] = ser['tone_label']
                result['tone_probs'] = ser['tone_probs'].tolist()
                result['prosody'] = ser['prosody'].tolist()
            return result
        except Exception as e:
            return {
                'audio_features': np.zeros(256, dtype=np.float32).tolist(),
                'energy': 0.0,
                'error': str(e)[:80],
            }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, channels, length)
        """
        x = self.conv_layers(x)
        x = self.pooling(x)
        return x.squeeze(-1)

    def forward_temporal(self, x: torch.Tensor) -> torch.Tensor:
        """[P117-P5] 前向传播保留时间维度（池化前）

        用于听觉注意力门控：需要时频特征来预测mask。

        Args:
            x: (batch, channels, length) mel频谱

        Returns:
            (batch, output_dim, T') 时频特征（未池化）
        """
        return self.conv_layers(x)

    # ══════════════════════════════════════════════════════════════
    # [P117] SER相关方法
    # ══════════════════════════════════════════════════════════════

    def forward_with_ser(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """前向传播同时返回编码特征和SER结果

        Args:
            x: (batch, 80, T) mel频谱

        Returns:
            {
                'features': (B, output_dim),
                'emotion_logits': (B, 6),
                'emotion_probs': (B, 6),
                'emotion_label': List[str],
                'tone_logits': (B, 4),
                'tone_probs': (B, 4),
                'tone_label': List[str],
                'prosody': (B, 6),
            }
        """
        features = self.forward(x)  # (B, output_dim)
        result = {'features': features}

        if self.enable_ser and self.emotion_head is not None:
            emotion_logits = self.emotion_head(features)
            emotion_probs = torch.softmax(emotion_logits, dim=-1)
            emotion_idx = emotion_probs.argmax(dim=-1).cpu().numpy()
            result['emotion_logits'] = emotion_logits
            result['emotion_probs'] = emotion_probs
            result['emotion_label'] = [self.EMOTION_LABELS[i] for i in emotion_idx]

            tone_logits = self.tone_head(features)
            tone_probs = torch.softmax(tone_logits, dim=-1)
            tone_idx = tone_probs.argmax(dim=-1).cpu().numpy()
            result['tone_logits'] = tone_logits
            result['tone_probs'] = tone_probs
            result['tone_label'] = [self.TONE_LABELS[i] for i in tone_idx]

            result['prosody'] = self.prosody_head(features)
        else:
            B = features.size(0)
            result['emotion_logits'] = torch.zeros(B, 6, device=features.device)
            result['emotion_probs'] = torch.zeros(B, 6, device=features.device)
            result['emotion_label'] = ['neutral'] * B
            result['tone_logits'] = torch.zeros(B, 4, device=features.device)
            result['tone_probs'] = torch.zeros(B, 4, device=features.device)
            result['tone_label'] = ['statement'] * B
            result['prosody'] = torch.zeros(B, 6, device=features.device)

        return result

    def predict_emotion(self, waveform: np.ndarray) -> Dict:
        """从原始波形预测情感/语气（推理接口）

        Args:
            waveform: np.ndarray 原始音频波形

        Returns:
            {'emotion': str, 'emotion_probs': dict, 'tone': str, 'tone_probs': dict, 'prosody': dict}
        """
        mel = self._waveform_to_mel(waveform)
        target_len = 100
        if mel.size(1) < target_len:
            mel = torch.nn.functional.pad(mel, (0, target_len - mel.size(1)))
        else:
            mel = mel[:, :target_len]
        mel = mel.unsqueeze(0)  # (1, 80, 100)

        self.eval()
        with torch.no_grad():
            ser = self.forward_with_ser(mel)

        return {
            'emotion': ser['emotion_label'][0],
            'emotion_probs': {
                label: float(ser['emotion_probs'][0, i])
                for i, label in enumerate(self.EMOTION_LABELS)
            },
            'tone': ser['tone_label'][0],
            'tone_probs': {
                label: float(ser['tone_probs'][0, i])
                for i, label in enumerate(self.TONE_LABELS)
            },
            'prosody': {
                'pitch_mean': float(ser['prosody'][0, 0]),
                'pitch_std': float(ser['prosody'][0, 1]),
                'energy_mean': float(ser['prosody'][0, 2]),
                'energy_std': float(ser['prosody'][0, 3]),
                'rate_mean': float(ser['prosody'][0, 4]),
                'rate_std': float(ser['prosody'][0, 5]),
            },
        }

    # ------------------------------------------------------------------
    # 全脑训练接口: 用正确的音频输入形状 (B, 80, 100) 做 Conv1d 前向
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # [P155 2026-09-01] 旧的train_sensory_step已被新方法替代（支持解码器重构）
    # 新方法定义在上方，支持mel和mel_flat两种输入
    # ------------------------------------------------------------------

class AudioDecoder(nn.Module, DecoderContractMixin):
    """音频解码器"""

    def __init__(self, input_dim: int = 256, hidden_dim: int = 512, output_dim: int = 80):
        super().__init__()
        self._init_decoder_contract("audio", "audio")

        self.expand = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim)
        )

        self.deconv_layers = nn.Sequential(
            nn.ConvTranspose1d(hidden_dim, hidden_dim,
                               kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.ConvTranspose1d(hidden_dim, hidden_dim,
                               kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.ConvTranspose1d(hidden_dim, output_dim,
                               kernel_size=3, padding=1)
        )

    def forward(self, x: torch.Tensor, output_length: int = 8000,
                target: torch.Tensor = None):
        """
        x: (batch, feature_dim)
        [2026-08-22 修复] 兼容 MultiModalDecoder 统一调用：
        返回 (wave, loss)，target 提供时计算 MSE（训练），缺省 None（推理）。
        """
        x = self.expand(x)
        x = x.unsqueeze(-1)  # (batch, hidden_dim, 1)

        # 上采样到目标长度
        x = torch.nn.functional.interpolate(
            x, size=output_length, mode='linear')

        x = self.deconv_layers(x)  # (B, output_dim, L)
        loss = None
        if target is not None:
            t = target
            if t.dim() == 2:
                t = t.unsqueeze(1)  # (B, L) → (B, 1, L)
            min_l = min(x.shape[-1], t.shape[-1])
            loss = torch.nn.functional.mse_loss(x[..., :min_l], t[..., :min_l])
        return x, loss


class VoiceEmbeddingManager(BaseModule):
    """声音嵌入管理器"""

    def __init__(self):
        self.voice_embeddings: Dict[str, torch.Tensor] = {}

    def load_voice_embedding(self, voice_id: str, embedding: torch.Tensor):
        """加载声音嵌入"""
        self.voice_embeddings[voice_id] = embedding

    def get_voice_embedding(self, voice_id: str) -> Optional[torch.Tensor]:
        """获取声音嵌入"""
        return self.voice_embeddings.get(voice_id)

    def list_available_voices(self) -> List[str]:
        """列出可用的声音"""
        return list(self.voice_embeddings.keys())


class TextConditioner(nn.Module):
    """文本条件编码器"""

    def __init__(self, vocab_size: int = 50000, embed_dim: int = 256, hidden_dim: int = 512):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim,
                            batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, 256)

    def forward(self, text_tokens: torch.Tensor) -> torch.Tensor:
        """
        text_tokens: (batch, seq_len)
        """
        embeddings = self.embedding(text_tokens)  # (batch, seq_len, embed_dim)
        _, (hidden, _) = self.lstm(embeddings)  # (2, batch, hidden_dim)

        # 拼接双向LSTM的隐藏状态
        # (batch, hidden_dim * 2)
        hidden = torch.cat([hidden[0], hidden[1]], dim=1)

        return self.fc(hidden)  # (batch, 256)


class AudioLMModel(nn.Module):
    """音频语言模型"""

    def __init__(self,
                 audio_input_dim: int = 80,
                 text_vocab_size: int = 50000,
                 hidden_dim: int = 512,
                 output_dim: int = 256):
        super().__init__()

        self.encoder = AudioEncoder(audio_input_dim, hidden_dim, output_dim)
        self.text_conditioner = TextConditioner(
            text_vocab_size, 256, hidden_dim)
        self.decoder = AudioDecoder(output_dim, hidden_dim, audio_input_dim)

        # 声音嵌入融合
        self.voice_fusion = nn.Linear(output_dim + 256, output_dim)

    def forward(self,
                audio_input: torch.Tensor,
                text_tokens: Optional[torch.Tensor] = None,
                voice_embedding: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        audio_input: (batch, channels, length)
        text_tokens: (batch, seq_len)
        voice_embedding: (batch, 256)
        """
        # 编码音频输入
        audio_features = self.encoder(audio_input)  # (batch, output_dim)

        # 如果提供了文本条件,进行条件融合
        if text_tokens is not None:
            text_features = self.text_conditioner(text_tokens)  # (batch, 256),
            audio_features = audio_features + text_features

        # 如果提供了声音嵌入,进行声音融合
        if voice_embedding is not None:
            combined = torch.cat([audio_features, voice_embedding], dim=1),
            audio_features = self.voice_fusion(combined)

        # 解码生成音频
        output_length = audio_input.size(-1),
        output = self.decoder(audio_features, output_length)

        return output


class StreamingAudioGenerator(BaseModule):
    """流式音频生成器"""

    def __init__(self, model: AudioLMModel, device: str = "cuda"):
        self.model = model.to(device)
        self.device = device
        self.model.eval()

        # 流式状态
        self.hidden_state = None
        self.context_window = []
        self.max_context_length = 10

    def reset_streaming(self):
        """重置流式状态"""
        self.hidden_state = None
        self.context_window.clear()

    def step(self, audio_frame: torch.Tensor,
             text_tokens: Optional[torch.Tensor] = None,
             voice_embedding: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        处理单帧音频,生成下一帧输出
        """
        # 将输入移到设备上
        audio_frame = audio_frame.to(self.device)
        if text_tokens is not None:
            text_tokens = text_tokens.to(self.device)
        if voice_embedding is not None:
            voice_embedding = voice_embedding.to(self.device)

        # 更新上下文窗口
        self.context_window.append(audio_frame)
        if len(self.context_window) > self.max_context_length:
            self.context_window.pop(0)

        # 拼接上下文
        context_input = torch.cat(self.context_window, dim=-1)

        # 生成输出
        with torch.no_grad():
            output = self.model(
                context_input,
                text_tokens=text_tokens,
                voice_embedding=voice_embedding
            )

        # 返回最后一帧
        return output[..., -audio_frame.size(-1):]


def create_audio_lm_model(audio_input_dim: int = 80,
                          text_vocab_size: int = 50000,
                          hidden_dim: int = 512,
                          output_dim: int = 256) -> AudioLMModel:
    """创建音频语言模型"""
    return AudioLMModel(audio_input_dim, text_vocab, hidden_dim, output_dim)


def create_streaming_generator(model: AudioLMModel, device: str = "cuda") -> StreamingAudioGenerator:
    """创建流式音频生成器"""
    return StreamingAudioGenerator(model, device)
