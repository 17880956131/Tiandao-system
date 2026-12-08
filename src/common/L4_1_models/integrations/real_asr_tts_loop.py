# -*- coding: utf-8 -*-
"""真实ASR-TTS闭环语义扩散

基于faster_whisper(ASR) + pyttsx3(TTS)的真实语音闭环。
在模拟版基础上替换为真实语音合成与识别。

流程：
  语言中枢生成文本
    → pyttsx3 TTS 合成语音 (保存为wav)
    → soundfile 读取音频
    → faster_whisper ASR 识别
    → 语义对比 (生成 vs 识别)
    → 误差回馈语言中枢 (语义扩散)
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import time
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)

# TTS持久化缓存目录（跨会话有效，避免重复合成阻塞）
_TTS_CACHE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))),
    "data", "tts_cache"
)


class RealTTS:
    """真实TTS：pyttsx3 (离线，Windows SAPI5)

    [2026-08-29 优化] 添加持久化缓存：按文本内容hash命名，相同文本不重复合成。
    解决训练循环中TTS阻塞问题（runAndWait()是同步阻塞调用）。
    """

    def __init__(self, rate: int = 150, volume: float = 1.0,
                 cache_dir=None):
        self.rate = rate
        self.volume = volume
        self._engine = None
        self._available = False
        self._cache_dir = cache_dir or _TTS_CACHE_DIR
        self._cache_hits = 0
        self._cache_misses = 0
        os.makedirs(self._cache_dir, exist_ok=True)
        self._init_engine()

    def _init_engine(self):
        try:
            import pyttsx3
            self._engine = pyttsx3.init()
            self._engine.setProperty('rate', self.rate)
            self._engine.setProperty('volume', self.volume)
            # 尝试设置中文语音
            voices = self._engine.getProperty('voices')
            for v in voices:
                if 'chinese' in v.id.lower() or 'zh' in v.id.lower() or 'huihui' in v.name.lower():
                    self._engine.setProperty('voice', v.id)
                    logger.info("TTS使用中文语音: %s", v.name)
                    break
            self._available = True
            logger.info("pyttsx3 TTS初始化成功")
        except Exception as e:
            logger.warning("pyttsx3初始化失败: %s", e)
            self._available = False

    def synthesize(self, text: str, output_path=None):
        """合成语音到wav文件（带持久化缓存）

        [2026-08-29 优化] 默认使用PowerShell SAPI独立进程合成（稳定，不卡死），
        pyttsx3作为备选后端。相同文本直接返回缓存文件，避免重复合成。
        缓存文件名 = 文本hash + 语速，跨会话有效。

        Returns:
            wav文件路径，失败返回None
        """
        if not self._available or not text:
            return None
        text_hash = hashlib.md5(f"{text}|{self.rate}".encode('utf-8')).hexdigest()[:16]
        # 查持久化缓存
        if output_path is None:
            cached_path = os.path.join(self._cache_dir, f"{text_hash}.wav")
            if os.path.exists(cached_path) and os.path.getsize(cached_path) > 0:
                self._cache_hits += 1
                return cached_path
        try:
            if output_path is None:
                output_path = os.path.join(self._cache_dir, f"{text_hash}.wav")

            # [2026-08-29] 默认用PowerShell SAPI独立进程合成（稳定，不卡死）
            wav_path = self._synthesize_sapi_subprocess(text, output_path)
            if wav_path and os.path.exists(wav_path) and os.path.getsize(wav_path) > 0:
                self._cache_misses += 1
                return wav_path

            # 备选：pyttsx3（可能卡死，仅作兜底）
            logger.warning("SAPI独立进程合成失败，尝试pyttsx3兜底")
            self._engine.save_to_file(text, output_path)
            self._engine.runAndWait()
            if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                self._cache_misses += 1
                return output_path
            return None
        except Exception as e:
            logger.warning("TTS合成失败: %s", e)
            return None

    def _synthesize_sapi_subprocess(self, text: str, output_path: str):
        """用PowerShell System.Speech独立进程合成wav（稳定，不卡死）

        每次都是新进程，避免pyttsx3同一引擎多次调用runAndWait()卡死的问题。
        """
        import subprocess
        rate_offset = max(-10, min(10, self.rate - 150))
        volume = max(0, min(100, int(self.volume * 100)))
        ps_script = f"""
        Add-Type -AssemblyName System.Speech
        $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
        $synth.Rate = {rate_offset}
        $synth.Volume = {volume}
        $voices = $synth.GetInstalledVoices()
        foreach ($v in $voices) {{
            $info = $v.VoiceInfo
            if ($info.Culture.Name -like "zh*" -or $info.Name -like "*Chinese*" -or $info.Name -like "*Huihui*") {{
                $synth.SelectVoice($info.Name)
                break
            }}
        }}
        $synth.SetOutputToWaveFile("{output_path}")
        $synth.Speak("{text}")
        $synth.Dispose()
        """
        try:
            result = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_script],
                capture_output=True, text=True, timeout=30,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)  # [P879] 弹窗治理：SAPI 合成 powershell 不闪黑窗
            )
            if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                return output_path
            logger.warning("SAPI子进程合成失败: %s", result.stderr[:200])
            return None
        except Exception as e:
            logger.warning("SAPI子进程异常: %s", e)
            return None

    def cache_stats(self):
        """获取缓存统计"""
        try:
            cache_files = [f for f in os.listdir(self._cache_dir) if f.endswith('.wav')]
        except Exception as e:
            logger.warning("cache_stats 执行失败: %s", e)
            cache_files = []
        return {
            'cache_size': len(cache_files),
            'cache_hits': self._cache_hits,
            'cache_misses': self._cache_misses,
            'cache_dir': self._cache_dir,
        }

    def speak(self, text: str) -> bool:
        """直接朗读（不保存文件）"""
        if not self._available:
            return False
        try:
            self._engine.say(text)
            self._engine.runAndWait()
            return True
        except Exception as e:
            logger.warning("TTS朗读失败: %s", e)
            return False

    @property
    def available(self) -> bool:
        return self._available


class RealASR:
    """真实ASR：faster_whisper"""

    def __init__(self, model_size: str = "tiny", device: str = "cpu",
                 compute_type: str = "int8"):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = None
        self._available = False
        self._init_model()

    def _init_model(self):
        # 优先使用项目已有的local_stt_bridge（含本地模型路径检测+离线模式+Ollama兜底）
        try:
            from common.L4_0_engines.cognitive import local_stt_bridge as stt
            self._stt_bridge = stt
            if stt.whisper_available():
                self._available = True
                logger.info("ASR使用项目local_stt_bridge（whisper可用）")
                return
            else:
                logger.warning("local_stt_bridge whisper不可用，尝试直接加载faster_whisper")
        except Exception as e:
            logger.warning("local_stt_bridge导入失败: %s", e)
            self._stt_bridge = None

        # 兜底：直接加载faster_whisper
        try:
            from faster_whisper import WhisperModel
            logger.info("加载faster_whisper模型: %s (device=%s, compute=%s)",
                        self.model_size, self.device, self.compute_type)
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
            self._available = True
            logger.info("faster_whisper ASR初始化成功")
        except Exception as e:
            logger.warning("faster_whisper初始化失败: %s", e)
            self._available = False

    def transcribe(self, audio_path: str, language: str = "zh") -> Dict[str, Any]:
        """识别音频文件

        Returns:
            {"text": 识别文本, "segments": [...], "language": 语言, "duration": 时长}
        """
        if not self._available:
            return {"text": "", "error": "ASR不可用", "segments": []}

        # 优先使用项目local_stt_bridge
        if self._stt_bridge is not None:
            try:
                import soundfile as sf
                audio_array, sr = sf.read(audio_path)
                text = self._stt_bridge.whisper_transcribe(audio_array, sr)
                if text:
                    return {"text": text, "language": language, "segments": [], "source": "local_stt_bridge"}
            except Exception as e:
                logger.debug("local_stt_bridge转写失败: %s", e)

        # 兜底：直接用faster_whisper
        if self._model is not None:
            try:
                segments, info = self._model.transcribe(
                    audio_path,
                    language=language,
                    beam_size=1,
                    vad_filter=True,
                )
                text = "".join(seg.text for seg in segments).strip()
                return {
                    "text": text,
                    "language": info.language,
                    "duration": info.duration,
                    "segments": [{"start": s.start, "end": s.end, "text": s.text} for s in segments],
                }
            except Exception as e:
                logger.warning("ASR识别失败: %s", e)
                return {"text": "", "error": str(e), "segments": []}

        return {"text": "", "error": "无可用ASR后端", "segments": []}

    def transcribe_array(self, audio_array: np.ndarray, sample_rate: int = 16000,
                         language: str = "zh") -> Dict[str, Any]:
        """直接识别numpy音频数组"""
        if not self._available:
            return {"text": "", "error": "ASR不可用"}
        try:
            # 保存临时文件
            import soundfile as sf
            tmp_path = os.path.join(tempfile.gettempdir(), f"asr_{int(time.time()*1000)}.wav")
            sf.write(tmp_path, audio_array, sample_rate)
            result = self.transcribe(tmp_path, language)
            os.remove(tmp_path)
            return result
        except Exception as e:
            return {"text": "", "error": str(e)}

    @property
    def available(self) -> bool:
        return self._available


class RealASRTTSLoop:
    """真实ASR-TTS闭环：语义扩散

    生成文本→TTS合成→ASR识别→语义对比→误差回馈
    """

    def __init__(self, tts: Optional[RealTTS] = None, asr: Optional[RealASR] = None):
        self.tts = tts or RealTTS()
        self.asr = asr or RealASR(model_size="tiny")
        self.loop_count = 0
        self.diffusion_history = []

    def semantic_similarity(self, text1: str, text2: str) -> float:
        """语义相似度（字符级Jaccard + 编辑距离归一化）"""
        if not text1 or not text2:
            return 0.0
        set1 = set(text1)
        set2 = set(text2)
        intersection = set1 & set2
        union = set1 | set2
        jaccard = len(intersection) / max(len(union), 1)

        # 编辑距离
        def edit_distance(a, b):
            m, n = len(a), len(b)
            dp = [[0] * (n + 1) for _ in range(m + 1)]
            for i in range(m + 1):
                dp[i][0] = i
            for j in range(n + 1):
                dp[0][j] = j
            for i in range(1, m + 1):
                for j in range(1, n + 1):
                    if a[i-1] == b[j-1]:
                        dp[i][j] = dp[i-1][j-1]
                    else:
                        dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
            return dp[m][n]

        ed = edit_distance(text1, text2)
        max_len = max(len(text1), len(text2), 1)
        edit_sim = 1.0 - ed / max_len

        return float(0.5 * jaccard + 0.5 * edit_sim)

    def run_loop(self, text: str, n_loops: int = 2,
                 language: str = "zh") -> Dict[str, Any]:
        """运行ASR-TTS闭环

        Args:
            text: 初始文本
            n_loops: 循环次数
            language: 语言

        Returns:
            闭环结果
        """
        current_text = text
        loops = []

        for i in range(n_loops):
            self.loop_count += 1
            t0 = time.time()

            # 1. TTS合成
            wav_path = self.tts.synthesize(current_text)
            tts_time = time.time() - t0

            if wav_path is None:
                loops.append({
                    "loop": i + 1,
                    "input": current_text,
                    "tts": "失败",
                    "asr": "",
                    "similarity": 0.0,
                    "error": "TTS不可用",
                })
                break

            # 2. ASR识别
            t1 = time.time()
            asr_result = self.asr.transcribe(wav_path, language)
            asr_time = time.time() - t1
            recognized = asr_result.get("text", "")

            # 清理临时文件
            try:
                os.remove(wav_path)
            except Exception as e:
                logger.warning("run_loop 执行失败: %s", e)

            # 3. 语义对比
            sim = self.semantic_similarity(current_text, recognized)
            diffusion_loss = 1.0 - sim

            loop_info = {
                "loop": i + 1,
                "input": current_text,
                "tts_time": round(tts_time, 2),
                "asr_time": round(asr_time, 2),
                "recognized": recognized,
                "similarity": round(sim, 4),
                "diffusion_loss": round(diffusion_loss, 4),
                "asr_language": asr_result.get("language", ""),
            }
            loops.append(loop_info)
            self.diffusion_history.append(loop_info)

            # 回馈：用识别结果作为下一轮输入（自我修正）
            if sim > 0.3 and recognized:
                current_text = recognized  # 高相似度时用识别结果
            # 低相似度时保持原文本

        avg_sim = np.mean([l["similarity"] for l in loops]) if loops else 0.0
        avg_loss = np.mean([l["diffusion_loss"] for l in loops]) if loops else 1.0

        return {
            "original_text": text,
            "final_text": current_text,
            "n_loops": n_loops,
            "loops": loops,
            "avg_similarity": float(avg_sim),
            "avg_diffusion_loss": float(avg_loss),
            "tts_available": self.tts.available,
            "asr_available": self.asr.available,
            "total_loops": self.loop_count,
        }

    def get_status(self) -> Dict[str, Any]:
        return {
            "tts_available": self.tts.available,
            "asr_available": self.asr.available,
            "total_loops": self.loop_count,
            "history_len": len(self.diffusion_history),
            "avg_recent_similarity": (
                float(np.mean([d["similarity"] for d in self.diffusion_history[-5:]]))
                if self.diffusion_history else 0.0
            ),
        }


__all__ = ["RealTTS", "RealASR", "RealASRTTSLoop"]
