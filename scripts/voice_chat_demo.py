# -*- coding: utf-8 -*-
"""真实语音对话 Demo：麦克风 → 打断检测 → whisper 转写 → 全脑语言模型 → TTS 播放

机制链路（P419 跑通）：
    sounddevice 麦克风录音流
      → SpeechInterruptDetector 实时打断/半句检测（interrupt=未完停顿，AI不抢话）
      → sentence_end（说完）→ faster-whisper ASR 转写
      → FourHeadLanguageModel.generate（全脑语言模型，Qwen权重灌入）
      → RealTTS 合成 → sounddevice 播放

用法：
    python tmp/voice_chat_demo.py

按 Enter 开始一轮；说完停顿约1.2秒自动停止；Ctrl+C 退出。
"""
import os, sys, time
sys.path.insert(0, "src")
sys.path.insert(0, ".")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import numpy as np
import torch
from transformers import AutoTokenizer

from common.L4_0_engines.language.four_head_model import FourHeadLanguageModel
from common.L2_0_tools.modeling.weights.weight_mapping_loader import _load_gguf_weights, WeightMappingLoader
from common.L4_1_models.integrations.voice_conversation_loop import VoiceConversationLoop
from common.L4_1_models.integrations.speech_interrupt_detector import SpeechInterruptDetector

SR = 16000
WHISPER_DIR = "data/models/whisper/small"
GGUF_PATH = "data/models/gguf/qwen/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
TOK_DIR = "data/models/qwen/tokenizer"


class MicrophoneASR:
    """真实 ASR：faster-whisper-small（本地离线）"""
    def __init__(self):
        self.available = False
        try:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(WHISPER_DIR, device="cpu", compute_type="int8")
            self.available = True
            print("  ASR: faster-whisper-small ✅")
        except Exception as e:
            print(f"  ASR 加载失败: {e}")

    def transcribe(self, audio_path, language="zh"):
        if not self.available:
            return {"text": "", "error": "ASR不可用"}
        import soundfile as sf
        audio, sr = sf.read(audio_path)
        segments, _ = self._model.transcribe(audio, beam_size=1, language=language)
        return {"text": "".join(s.text for s in segments).strip(), "language": language}


class SpeakerTTS:
    """真实 TTS：RealTTS（SAPI）合成 + sounddevice 播放"""
    def __init__(self):
        from common.L4_1_models.integrations.real_asr_tts_loop import RealTTS
        self.tts = RealTTS()
        self.available = self.tts.available
        print(f"  TTS: SAPI {'✅' if self.available else '❌'}")

    def synthesize(self, text, output_path=None):
        return self.tts.synthesize(text, output_path)

    def play(self, wav_path):
        import soundfile as sf
        import sounddevice as sd
        data, sr = sf.read(wav_path, dtype="float32")
        if len(data.shape) == 1:
            data = data[:, None]
        sd.play(data, sr)
        sd.wait()


def record_until_silence(max_s=12.0, silence_s=1.2, energy_th=0.008):
    """麦克风录音到静音（或最长 max_s）"""
    import sounddevice as sd
    frames = []
    silent = 0.0
    print(f"🎤 请说话（停顿{silence_s}s自动停止，最长{max_s:.0f}s）...")
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32") as stream:
        t0 = time.time()
        while time.time() - t0 < max_s:
            chunk, _ = stream.read(int(SR * 0.1))  # 100ms
            frames.append(chunk[:, 0].copy())
            rms = float(np.sqrt(np.mean(np.square(chunk))))
            if rms < energy_th:
                silent += 0.1
                if silent >= silence_s:
                    break
            else:
                silent = 0.0
    audio = np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)
    return audio, time.time() - t0


def main():
    print("=" * 60)
    print("全脑语音对话 Demo（真实麦克风 → whisper → 全脑 → TTS）")
    print("=" * 60)

    # 1. 全脑语言模型
    print("[1] 加载全脑语言模型（Qwen权重灌入）...")
    t0 = time.time()
    sd_ = _load_gguf_weights(GGUF_PATH, device="cpu")
    model = FourHeadLanguageModel(
        vocab_size=151936, d_model=896, n_layers=24, n_heads=14,
        num_kv_heads=2, d_ff=4864, max_seq_len=2048, dropout=0.0,
    )
    mapper = WeightMappingLoader("configs/common/weight_migration/qwen_standard_mapping.yaml", target_dim=896)
    new_sd, _ = mapper.load_weights(sd_, model, device="cpu")
    model.load_state_dict(new_sd)
    model.eval()
    tok = AutoTokenizer.from_pretrained(TOK_DIR, local_files_only=True)
    print(f"    模型就绪 {time.time()-t0:.1f}s")

    # 2. responder = 全脑语言模型（Qwen chat template：<|im_start|> 手动分段编码）
    #    [P419 T6] vocab 含 <|im_start|>(151644)/<|im_end|>(151645) 但未注册为
    #    special token（special_tokens_map 只列 eos），BPE 会拆开——手动插 id，
    #    不改 vocab（避免越界 151936 embedding）。
    IM_START, IM_END = 151644, 151645
    SYS_PROMPT = "你是全脑模型助手，请简洁、直接地回答用户。"

    def brain_respond(user_text):
        parts = [IM_START]
        parts += tok.encode("system\n" + SYS_PROMPT, add_special_tokens=False) + [IM_END]
        parts += [IM_START]
        parts += tok.encode("user\n" + user_text, add_special_tokens=False) + [IM_END]
        # assistant 段必须带角色名文本（只放 <|im_start|> 模型不知道该谁回答）
        parts += [IM_START] + tok.encode("assistant\n", add_special_tokens=False)
        ids = torch.tensor([parts], dtype=torch.long)
        out = model.generate(
            ids, max_new_tokens=40, temperature=0.7, top_k=40,
            eos_token_id=IM_END, pad_token_id=151643,
            repetition_penalty=1.1,
        )
        reply = tok.decode(out[0][len(ids[0]):], skip_special_tokens=True)
        if reply.startswith("assistant"):
            reply = reply[len("assistant"):].strip()
        return reply

    # 3. 对话闭环（真实 ASR + 真实 TTS）
    asr = MicrophoneASR()
    tts = SpeakerTTS()
    loop = VoiceConversationLoop(
        asr=asr,
        tts=tts,
        responder=brain_respond,
    )
    print("[2] 对话闭环就绪。按 Enter 开始说话，Ctrl+C 退出。\n")

    # 4. 对话主循环
    round_no = 0
    while True:
        input("▶ 按 Enter 开始...")
        audio, dur = record_until_silence()
        if len(audio) < SR * 0.3:
            print("  （没听到声音，跳过）\n")
            continue
        round_no += 1
        before = len(loop.turns)

        # 逐块喂入（实时打断检测）
        step = 0.1
        events = []
        n = int(len(audio) / (SR * step))
        for i in range(n):
            chunk = audio[int(i*SR*step):int((i+1)*SR*step)]
            ev = loop.feed(chunk, i * step)
            if ev is not None:
                events.append(ev.type)

        # 结尾喂静音触发 sentence_end（说完判定）
        sil = np.zeros(int(SR * 0.6), dtype=np.float32)
        for i in range(int(len(sil) / (SR * step))):
            loop.feed(sil[int(i*SR*step):int((i+1)*SR*step)], n * step + i * step)

        print(f"\n── 第{round_no}轮 ──")
        print(f"  打断检测事件: {events}")
        print(f"  interrupt（AI未抢话）: {len(loop.interrupts)} 次")
        for t in loop.turns[before:]:
            print(f"  👤 你说: {t['user_text']}")
            print(f"  🧠 全脑回复: {t['reply']}")
            if t.get("tts_wav"):
                print("  🔊 播放...")
                tts.play(t["tts_wav"])
        if len(loop.turns) == before:
            print("  （未识别到完整语句，未触发回复）")
        print()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n退出。")
