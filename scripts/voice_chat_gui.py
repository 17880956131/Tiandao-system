# -*- coding: utf-8 -*-
"""全脑语音交互测试台（P419 GUI 接入）

麦克风 → 静音检测 → faster-whisper 转写 → 全脑语言模型（Qwen chat 模板）
→ 文本/语音回复。文本旁路可单独测试 chat 模板。

运行：python scripts/voice_chat_gui.py

组件复用（与 voice_chat_demo.py 同源）：
    FourHeadLanguageModel + Qwen GGUF 权重灌入
    MicrophoneASR（faster-whisper-small，本地离线）
    SpeakerTTS（RealTTS / SAPI）
"""
import os
import sys
import time
import queue
import threading
import datetime

sys.path.insert(0, "src")
sys.path.insert(0, ".")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import tkinter as tk
from tkinter import scrolledtext
import numpy as np
import torch

SR = 16000
GGUF_PATH = "data/models/gguf/qwen/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
TOK_DIR = "data/models/qwen/tokenizer"
WHISPER_DIR = "data/models/whisper/small"
IM_START, IM_END = 151644, 151645
SYS_PROMPT = "你是全脑模型助手，请简洁、直接地回答用户。"


import logging
_logger = logging.getLogger(__name__)
def load_brain():
    """加载全脑语言模型 + Qwen tokenizer（CPU，约 20s）"""
    from common.L4_0_engines.language.four_head_model import FourHeadLanguageModel
    from common.L2_0_tools.modeling.weights.weight_mapping_loader import (
        _load_gguf_weights, WeightMappingLoader)
    sd_ = _load_gguf_weights(GGUF_PATH, device="cpu")
    model = FourHeadLanguageModel(
        vocab_size=151936, d_model=896, n_layers=24, n_heads=14,
        num_kv_heads=2, d_ff=4864, max_seq_len=2048, dropout=0.0,
    )
    mapper = WeightMappingLoader(
        "configs/common/weight_migration/qwen_standard_mapping.yaml", target_dim=896)
    new_sd, _ = mapper.load_weights(sd_, model, device="cpu")
    model.load_state_dict(new_sd)
    model.eval()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK_DIR, local_files_only=True)
    return model, tok


class VoiceChatGUI:
    def __init__(self, root):
        self.root = root
        self.queue = queue.Queue()
        self.model = None
        self.tok = None
        self.asr = None
        self.tts = None
        self.busy = False

        root.title("全脑语音交互测试台 · P419")
        root.geometry("760x600")
        root.minsize(680, 520)

        # ── 顶部：状态灯 ──
        top = tk.Frame(root, padx=10, pady=8)
        top.pack(fill="x")
        tk.Label(top, text="全脑语音交互测试台（麦克风 → whisper → 全脑 → TTS）",
                 font=("Microsoft YaHei", 11, "bold")).pack(anchor="w")
        stat = tk.Frame(top)
        stat.pack(anchor="w", pady=(6, 0))
        self.light_brain = self._make_light(stat, "全脑模型", 0)
        self.light_asr = self._make_light(stat, "ASR(whisper)", 1)
        self.light_tts = self._make_light(stat, "TTS(SAPI)", 2)

        # ── 中部：链路日志 ──
        mid = tk.Frame(root, padx=10, pady=4)
        mid.pack(fill="both", expand=True)
        self.log_box = scrolledtext.ScrolledText(
            mid, height=18, state="disabled", font=("Consolas", 10),
            bg="#0e1117", fg="#d6e2f0", insertbackground="#d6e2f0")
        self.log_box.pack(fill="both", expand=True)

        # ── 底部：文本旁路 + 语音按钮 ──
        bottom = tk.Frame(root, padx=10, pady=8)
        bottom.pack(fill="x")
        tk.Label(bottom, text="文本测试（chat 模板旁路）：",
                 font=("Microsoft YaHei", 9)).pack(anchor="w")
        row = tk.Frame(bottom)
        row.pack(fill="x", pady=(4, 0))
        self.entry = tk.Entry(row, font=("Microsoft YaHei", 10))
        self.entry.pack(side="left", fill="x", expand=True, ipady=4)
        self.entry.bind("<Return>", lambda e: self.on_send_text())
        self.btn_send = tk.Button(row, text="发送", width=8,
                                  command=self.on_send_text, state="disabled")
        self.btn_send.pack(side="left", padx=(6, 0))
        self.btn_voice = tk.Button(
            bottom, text="🎤 语音对话（按 Enter 录音，停顿1.2s自动结束）",
            font=("Microsoft YaHei", 10), command=self.on_voice, state="disabled",
            bg="#2d6a4f", fg="white", pady=6)
        self.btn_voice.pack(fill="x", pady=(8, 0))

        # 后台加载模型
        threading.Thread(target=self._load_all, daemon=True).start()
        self.root.after(100, self._poll_queue)
        self._log("测试台启动，正在加载模型（约 20~25s）...")

    # ── UI 工具 ──
    def _make_light(self, parent, name, col):
        f = tk.Frame(parent)
        f.grid(row=0, column=col, padx=(0, 14))
        dot = tk.Label(f, text="●", fg="#666", font=("Consolas", 12))
        dot.pack(side="left")
        tk.Label(f, text=name, font=("Microsoft YaHei", 9)).pack(side="left", padx=(3, 0))
        return dot

    def _log(self, msg):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        self.queue.put(f"[{ts}] {msg}")

    def _poll_queue(self):
        try:
            while True:
                msg = self.queue.get_nowait()
                self.log_box.configure(state="normal")
                self.log_box.insert("end", msg + "\n")
                self.log_box.see("end")
                self.log_box.configure(state="disabled")
        except queue.Empty as e:
            _logger.debug("_poll_queue 操作失败: %s", e)
        self.root.after(100, self._poll_queue)

    def _set_light(self, name, ok):
        mapping = {"全脑模型": self.light_brain, "ASR": self.light_asr, "TTS": self.light_tts}
        mapping[name].configure(fg="#2ecc71" if ok else "#e74c3c")

    # ── 加载 ──
    def _load_all(self):
        try:
            self._log("加载全脑语言模型（Qwen 权重灌入）...")
            self.model, self.tok = load_brain()
            self._set_light("全脑模型", True)
            self._log("全脑模型就绪 ✅")

            self._log("加载 ASR（faster-whisper-small）...")
            from faster_whisper import WhisperModel
            self.asr = WhisperModel(WHISPER_DIR, device="cpu", compute_type="int8")
            self._set_light("ASR", True)
            self._log("ASR 就绪 ✅")

            self._log("初始化 TTS（RealTTS / SAPI）...")
            from common.L4_1_models.integrations.real_asr_tts_loop import RealTTS
            self.tts = RealTTS()
            self._set_light("TTS", self.tts.available)
            self._log("TTS 就绪 ✅" if self.tts.available else "TTS 不可用 ❌")

            self.btn_send.configure(state="normal")
            self.btn_voice.configure(state="normal")
            self._log("全部就绪，可以开始测试：文本输入 或 点语音对话按钮。")
        except Exception as e:
            self._log(f"加载失败: {e}")

    # ── 对话逻辑（chat 模板，与 voice_chat_demo 同源）──
    def _respond(self, user_text):
        tok = self.tok
        parts = [IM_START]
        parts += tok.encode("system\n" + SYS_PROMPT, add_special_tokens=False) + [IM_END]
        parts += [IM_START]
        parts += tok.encode("user\n" + user_text, add_special_tokens=False) + [IM_END]
        parts += [IM_START] + tok.encode("assistant\n", add_special_tokens=False)
        ids = torch.tensor([parts], dtype=torch.long)
        with torch.no_grad():
            out = self.model.generate(
                ids, max_new_tokens=40, temperature=0.7, top_k=40,
                eos_token_id=IM_END, pad_token_id=151643,
                repetition_penalty=1.1,
            )
        reply = tok.decode(out[0][len(ids[0]):], skip_special_tokens=True)
        if reply.startswith("assistant"):
            reply = reply[len("assistant"):].strip()
        return reply

    def _record_until_silence(self, max_s=12.0, silence_s=1.2, energy_th=0.008):
        import sounddevice as sd
        frames = []
        silent = 0.0
        with sd.InputStream(samplerate=SR, channels=1, dtype="float32") as stream:
            t0 = time.time()
            while time.time() - t0 < max_s:
                chunk, _ = stream.read(int(SR * 0.1))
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

    # ── 事件 ──
    def on_send_text(self):
        if self.busy or self.model is None:
            return
        text = self.entry.get().strip()
        if not text:
            return
        self.entry.delete(0, "end")
        self.busy = True
        self.btn_send.configure(state="disabled")
        threading.Thread(target=self._text_round, args=(text,), daemon=True).start()

    def _text_round(self, text):
        try:
            self._log(f"👤 你（文本）: {text}")
            t0 = time.time()
            reply = self._respond(text)
            self._log(f"🧠 全脑（{time.time()-t0:.2f}s）: {reply}")
        except Exception as e:
            self._log(f"文本对话出错: {e}")
        finally:
            self.busy = False
            self.root.after(0, lambda: self.btn_send.configure(state="normal"))

    def on_voice(self):
        if self.busy or self.model is None:
            return
        self.busy = True
        self.btn_voice.configure(state="disabled")
        threading.Thread(target=self._voice_round, daemon=True).start()

    def _voice_round(self):
        try:
            self._log("🎤 请说话（停顿1.2s自动结束）...")
            audio, dur = self._record_until_silence()
            if len(audio) < SR * 0.3:
                self._log("（没听到声音，跳过）")
                return
            self._log(f"录音 {dur:.1f}s → ASR 转写...")
            t0 = time.time()
            segments, _ = self.asr.transcribe(audio, beam_size=1, language="zh")
            user_text = "".join(s.text for s in segments).strip()
            self._log(f"🗣 转写（{time.time()-t0:.2f}s）: {user_text}")
            if not user_text:
                self._log("（未识别到语句，跳过）")
                return
            t0 = time.time()
            reply = self._respond(user_text)
            self._log(f"🧠 全脑（{time.time()-t0:.2f}s）: {reply}")
            if self.tts.available:
                wav = self.tts.synthesize(reply)
                if wav:
                    self._log("🔊 播放回复语音...")
                    import soundfile as sf
                    import sounddevice as sd
                    data, sr = sf.read(wav, dtype="float32")
                    if len(data.shape) == 1:
                        data = data[:, None]
                    sd.play(data, sr)
                    sd.wait()
                    self._log("✅ 播放完成")
        except Exception as e:
            import traceback
            tb = traceback.format_exc().strip().splitlines()[-3:]
            self._log(f"语音对话出错: {e} | {' '.join(tb)}")
        finally:
            self.busy = False
            self.root.after(0, lambda: self.btn_voice.configure(state="normal"))


def main():
    root = tk.Tk()
    VoiceChatGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
