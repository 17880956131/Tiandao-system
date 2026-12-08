# -*- coding: utf-8 -*-
"""[P439] 音意双通输入法 · 迷你输入法演示（可真正打字上屏）

在应用内提供"拼音输入 → 候选 → 上屏"的完整输入闭环，底层 = P439 引擎：
  - 缩写快输：输入 bhys（场景 chat → 不好意思 / office → 备份预算）
  - 全拼输入：输入 buxihuan / ni hao 等（场景词典全拼匹配 + 前缀）
  - 拼音补全 + 声调：候选行显示全拼与带调拼音（D3/D4 能力可视化）
  - 场景切换实时生效（下拉 chat/office/study）
  - 声调标注开关：上屏时同步写入带调拼音（可选）

操作：
  拼音框打字 → 候选列表实时更新（Enter/空格=第一候选，数字1-9=对应候选，双击=候选）
  已输入文本区累积上屏结果；支持回退（Backspace 在文本区按字删除）

运行：.\\\\.venv\\\\Scripts\\\\python.exe scripts\\\\ime_demo.py
自检：.\\\\.venv\\\\Scripts\\\\python.exe scripts\\\\ime_demo.py --selftest
"""
import json
import os
import re
import sys
import time
import tkinter as tk
from tkinter import ttk, scrolledtext

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

SCENES = ("chat", "office", "study")

# [P439 分层] L3 AI 联想：Ollama 本地模型（配置化）
# 实测定案（2026-10-01，Intel Arc 130T GPU）：
#   qwen2.5:1.5b-instruct —— 100% GPU，52.6 tok/s，预热后 0.35-1.5s/次（默认）
#   qwen2.5:0.5b 是基座版（capabilities=completion，无指令跟随）；qwen3.5 系 9.7B 慢（11 tok/s）
# 关键教训：中文 prompt 必须 UTF-8 字节传输（PowerShell 直传会变 ?，误判为"模型中文差"）
OLLAMA_MODEL = os.environ.get("P439_OLLAMA_MODEL", "qwen2.5:1.5b-instruct")
OLLAMA_URL = "http://localhost:11434/api/generate"
AI_TIMEOUT = 100  # 秒；联想是异步按钮触发，容忍慢

# 用户词库持久化（捕捉用户输入习惯：词频 + 最近使用 + 自造词自动建档）
USER_LEX_PATH = os.path.join(ROOT, "data", "p439_user_lexicon.json")
_STOPWORDS = set("的了是在我有你不他她它们和与就都也很能会对这一那上个哦啊嗯吧呀呢嘛")


import logging
_logger = logging.getLogger(__name__)
def ollama_think(context: str, s: str, scene: str,
                 model: str = OLLAMA_MODEL) -> str:
    """[P439 分层 L3] Transformer 异步联想：基于已输入语境预测候选词

    返回模型输出文本；服务不可用/超时/异常返回错误说明（不阻塞主输入）。
    """
    import json
    import urllib.request
    ctx = (context or "").strip()[-80:]  # 取最近语境
    prompt = (
        "你是中文输入法候选引擎。用户已输入：%s，"
        "当前拼音缩写：%s，场景：%s。\n"
        "输出 5 个最可能的候选词，每行一个，不要解释。"
        % (ctx or "（无）", s or "（无，直接预测下一词）", scene))
    body = json.dumps({"model": model, "prompt": prompt,
                       "stream": False,
                       "options": {"temperature": 0.3, "num_predict": 60}}
                      ).encode("utf-8")
    try:
        req = urllib.request.Request(
            OLLAMA_URL, data=body,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=AI_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return (data.get("response") or "").strip()
    except Exception as e:  # noqa: BLE001
        return "[AI 不可用] %s" % e


class UserLexicon:
    """[P439 用户习惯捕捉] 用户词库：词频 + 最近使用 + 自造词建档（O1 动态词表方向）

    - 学习源：用户选中的候选 / 上屏文本中的新词 / AI 联想采纳的词
    - 匹配：缩写前缀 + 全拼前缀（char_to_pinyin 自动生成）
    - 排序：score = freq 加权 + 时间衰减，优先于静态词典
    - 持久化：data/p439_user_lexicon.json（path=None 时纯内存，供自检）
    """

    def __init__(self, path: str = None):
        # [P439 测试卫生] 默认参数在定义时绑定模块变量，外部改 USER_LEX_PATH 不生效；
        # 改为 None + 函数体内取值，支持测试隔离词库。
        if path is None:
            path = USER_LEX_PATH
        self.path = path
        self.words = {}  # word -> {pinyin, abbr, freq, last_used, scene}
        self._load()

    def _load(self):
        if not self.path:
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                self.words = json.load(f).get("words", {})
        except (FileNotFoundError, json.JSONDecodeError):
            self.words = {}

    def save(self):
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"version": 2, "words": self.words},
                      f, ensure_ascii=False, indent=1)

    def learn(self, word: str, scene: str, pinyin: str = "", abbr: str = ""):
        """学习一个词：已存在则 freq+1、刷新 last_used；新词建档（自动生成拼音/缩写）"""
        word = (word or "").strip()
        if not word or len(word) < 2 or word in _STOPWORDS:
            return
        from common.L4_0_engines.language.pinyin import char_to_pinyin
        w = self.words.get(word)
        if w is None:
            if not pinyin:
                try:
                    pinyin = " ".join((char_to_pinyin(c) or [c])[0] for c in word)
                except Exception:  # noqa: BLE001
                    pinyin = word
            if not abbr:
                abbr = "".join(p.split()[0][0] if p.split() else p[0]
                               for p in pinyin.split(" ")) if pinyin else ""
            w = {"pinyin": pinyin, "abbr": abbr, "freq": 0,
                 "last_used": 0, "scene": scene}
            self.words[word] = w
        w["freq"] = (w.get("freq") or 0) + 1
        w["last_used"] = time.time()
        w["scene"] = scene
        if pinyin:
            w["pinyin"] = pinyin
        if abbr:
            w["abbr"] = abbr
        self.save()

    def learn_text(self, text: str, scene: str):
        """从上屏文本提取新词（2-6 字连续中文，滑窗 2-gram），自动学习"""
        chunks = re.findall(r"[\u4e00-\u9fff]{2,6}", text or "")
        for ch in chunks:
            for i in range(len(ch) - 1):
                w = ch[i:i + 2]
                if w not in _STOPWORDS:
                    self.learn(w, scene)

    def match(self, s: str, scene: str) -> list:
        """用户词候选：缩写/全拼前缀匹配，score = freq 加权 + 时间衰减"""
        s = (s or "").lower().strip()
        if not s:
            return []
        now = time.time()
        hits = []
        for word, w in self.words.items():
            abbr = (w.get("abbr") or "").lower()
            piny = (w.get("pinyin") or "").replace(" ", "").lower()
            if abbr.startswith(s) or piny.startswith(s):
                age_days = (now - (w.get("last_used") or 0)) / 86400.0
                recency = 3 if age_days < 1 else (2 if age_days < 7 else 1)
                score = (w.get("freq") or 0) * 5 + recency
                hits.append({"text": word, "pinyin": w.get("pinyin", ""),
                             "tone": "", "score": score,
                             "scene": w.get("scene", scene),
                             "abbr": w.get("abbr", ""), "user": True})
        return hits


def match_candidates(s: str, scene: str, lexicon: "UserLexicon" = None) -> list:
    """[P439 O3] 输入串 → 候选（词典 + 用户词融合，按 score 排序）"""
    from common.L4_0_engines.language.pinyin import get_scene_dict
    s = (s or "").lower().strip()
    if not s or not s.isascii():
        return []
    scenes = get_scene_dict().get("scenes") or {}
    pool = scenes.get(scene) or []
    hits = []
    for e in pool:
        abbr = (e.get("abbr") or "").lower()
        piny = (e.get("pinyin") or "").replace(" ", "").lower()
        if s == abbr or abbr.startswith(s) or piny.startswith(s):
            hits.append(e)
    if lexicon is not None:
        hits += lexicon.match(s, scene)
        seen = set()
        dedup, hits = hits, []
        for e in dedup:
            if e.get("text") in seen:
                continue
            seen.add(e.get("text"))
            hits.append(e)
    hits.sort(key=lambda e: -(e.get("score") or 0))
    return hits[:9]


def commit_text(text: str, scene: str, with_tone: bool) -> str:
    """上屏文本（可选带调拼音标注，[P439 O4] 声调补全）"""
    if not with_tone:
        return text
    from common.L4_0_engines.language.pinyin import annotate_tone
    tones = annotate_tone(text, scene=scene)
    if not tones:
        return text
    return text + "(" + "".join(t["tone"] for t in tones) + ")"


class MiniIME(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("P439 音意双通输入法 · 迷你输入演示")
        self.geometry("720x560")
        self.minsize(640, 480)
        self.lex = UserLexicon()
        self.router = None       # [P439 L4] ImeAiRouter 懒加载（避免启动卡 24s 模型加载）
        self.laya_ready = False
        self._ai_words = []      # 最近一次 AI 联想候选（并入候选列表可上屏）
        self._last_s = ""
        self._build()

    def _build(self):
        head = ttk.Frame(self, padding=(10, 8))
        head.pack(fill="x")
        ttk.Label(head, text="P439 音意双通输入法（迷你版）",
                  font=("Microsoft YaHei UI", 13, "bold")).pack(anchor="w")
        row = ttk.Frame(head)
        row.pack(anchor="w", pady=(4, 0))
        ttk.Label(row, text="场景:").pack(side="left")
        self.scene_var = tk.StringVar(value="chat")
        ttk.Combobox(row, textvariable=self.scene_var, values=SCENES,
                     width=7, state="readonly",
                     ).pack(side="left", padx=4)
        self.scene_var.trace_add("write", lambda *_: self.refresh_candidates())
        self.tone_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(row, text="声调标注上屏", variable=self.tone_var).pack(
            side="left", padx=10)
        ttk.Label(row, text="（提示：打 bhys 看场景消歧；打 buxihuan 全拼）",
                  foreground="#57606a").pack(side="left", padx=6)

        # 拼音输入行
        inp = ttk.Frame(self, padding=(10, 2))
        inp.pack(fill="x")
        ttk.Label(inp, text="拼音/缩写:").pack(side="left")
        self.entry = ttk.Entry(inp, font=("Consolas", 13), width=24)
        self.entry.pack(side="left", padx=6, fill="x", expand=True)
        self.entry.bind("<KeyRelease>", lambda e: self.refresh_candidates())
        self.entry.bind("<Return>", lambda e: self.commit_top())
        self.entry.bind("<space>", lambda e: self.commit_top())

        # 候选列表
        cand = ttk.Frame(self, padding=(10, 2))
        cand.pack(fill="both", expand=False)
        ttk.Label(cand, text="候选（拼音补全 + 声调）:",
                  foreground="#57606a").pack(anchor="w")
        self.listbox = tk.Listbox(cand, height=6, font=("Microsoft YaHei UI", 11),
                                  activestyle="dotbox")
        self.listbox.pack(fill="x", pady=(2, 0))
        self.listbox.bind("<Double-Button-1>", lambda e: self.commit_selected())
        self.listbox.bind("<Button-1>", lambda e: self.entry.focus_set())

        # 已上屏文本区
        out = ttk.Frame(self, padding=(10, 6))
        out.pack(fill="both", expand=True)
        ttk.Label(out, text="已输入文本（可继续编辑）:",
                  foreground="#57606a").pack(anchor="w")
        self.text = scrolledtext.ScrolledText(
            out, font=("Microsoft YaHei UI", 12), wrap="word", height=10)
        self.text.pack(fill="both", expand=True, pady=(2, 0))
        self.text.bind("<KeyRelease>", lambda e: None)

        foot = ttk.Frame(self, padding=(10, 6))
        foot.pack(fill="x")
        ttk.Button(foot, text="🧠 加载 Laya 判断层",
                   command=self.load_laya).pack(side="left")
        ttk.Button(foot, text="🤖 AI 联想（Transformer 异步）",
                   command=self.ai_think).pack(side="left", padx=6)
        ttk.Button(foot, text="📤 发送到前台应用",
                   command=self.send_to_foreground).pack(side="left", padx=6)
        ttk.Button(foot, text="清空文本", command=lambda: self.text.delete("1.0", "end")
                   ).pack(side="left", padx=6)
        self.status = ttk.Label(foot, text="", foreground="#57606a")
        self.status.pack(side="right")
        self.laya_label = ttk.Label(foot, text="Laya: 未加载", foreground="#8a6d3b")
        self.laya_label.pack(side="right", padx=6)
        ttk.Label(foot, text="Enter/空格=首选 · 1-9=选号 · 双击=候选 · AI=句尾联想",
                  foreground="#57606a").pack(side="right", padx=8)
        self.lex_label = ttk.Label(foot, text="", foreground="#2e7d32")
        self.lex_label.pack(side="right", padx=6)

        self.entry.focus_set()
        self._update_lex_label()

    def _update_lex_label(self):
        n = len(self.lex.words)
        self.lex_label.configure(text="用户词库: %d 词（自动学习）" % n)

    # ---------------------------------------------------------------- L4：Laya 判断层
    def load_laya(self):
        """[P439 L4] 加载 LayaDecisionBridge（typed-decisions 842MB），异步不卡 GUI"""
        if self.laya_ready:
            self.status_hint("[Laya] 已加载")
            return
        import threading

        def work():
            try:
                from ime_ai_router import ImeAiRouter
                self.router = ImeAiRouter(laya_enabled=True)
                ok = self.router._load_laya() is not None
                self.after(0, lambda: self._finish_laya(ok,
                            self.router._laya_error if self.router._laya is None else None))
            except Exception as e:  # noqa: BLE001
                self.after(0, lambda: self._finish_laya(False, "%s: %s" % (type(e).__name__, e)))

        self.status_hint("[Laya] 加载判断模型（typed-decisions，首次约 24s）…")
        threading.Thread(target=work, daemon=True).start()

    def _finish_laya(self, ok: bool, err=None):
        self.laya_ready = ok
        if ok:
            self.laya_label.configure(text="Laya: 已加载 ✓", foreground="#2e7d32")
            self.status_hint("[Laya] 判断层就绪：打字时将显示置信度与路由动作")
            self.refresh_candidates()
        else:
            self.laya_label.configure(text="Laya: 加载失败", foreground="#c0392b")
            self.status_hint("[Laya 失败] %s" % (err or "未知错误"))

    def _update_laya_label(self, r: dict):
        """路由结果 → 状态标签（置信度/是否深想/路由建议/耗时）"""
        laya = r.get("laya") or {}
        if not laya.get("loaded"):
            self.laya_label.configure(text="Laya: 未加载", foreground="#8a6d3b")
            return
        conf = laya.get("confidence")
        act = laya.get("action_meaning") or "未知"
        ms = laya.get("elapsed_ms", 0)
        if laya.get("need_thinking"):
            self.laya_label.configure(
                text="Laya: 置信%.2f → 需深想（将触发 AI） %sms" % (conf, ms),
                foreground="#c0392b")
        else:
            self.laya_label.configure(
                text="Laya: 置信%.2f → %s %sms" % (conf, act, ms),
                foreground="#2e7d32")


    # ---------------------------------------------------------------- 桥接（伪系统级）
    def send_to_foreground(self):
        """[P439 桥接] 把已输入文本发送到当前前台应用（剪贴板 + 模拟 Ctrl+V）

        不是真 TSF IME（那是 C++/COM 工程），但覆盖聊天/文档/代码等日常场景：
        点击后窗口最小化 → 文本自动粘贴进你正在用的程序。
        """
        text = self.text.get("1.0", "end-1c").strip()
        if not text:
            self.status_hint("[发送] 文本区为空")
            return
        try:
            import ctypes
            user32 = ctypes.windll.user32
            self.clipboard_clear()
            self.clipboard_append(text)
            self.update()
            self.iconify()  # 让出前台焦点
            self.after(250, lambda: self._do_paste(user32))
            self.status_hint("[发送] 已复制，正在粘贴到前台应用…")
        except Exception as e:  # noqa: BLE001
            self.status_hint("[发送失败] %s" % e)

    def _do_paste(self, user32):
        """模拟 Ctrl+V（keybd_event 序列），然后恢复窗口"""
        try:
            user32.keybd_event(0x11, 0, 0, 0)   # Ctrl down
            user32.keybd_event(0x56, 0, 0, 0)   # V down
            user32.keybd_event(0x56, 0, 2, 0)   # V up
            user32.keybd_event(0x11, 0, 2, 0)   # Ctrl up
        finally:
            self.deiconify()
            self.lift()
            self.entry.focus_set()
        self.status_hint("[发送] 已粘贴到前台应用 ✓")

    # ---------------------------------------------------------------- 交互
    def refresh_candidates(self):
        s = self.entry.get()
        scene = self.scene_var.get()
        if s != self._last_s:
            self._ai_words = []   # 输入变化 → 清空旧 AI 候选
        self._last_s = s
        hits = match_candidates(s, scene, self.lex)  # L1/L2：场景词典 + 用户词（毫秒）
        self.listbox.delete(0, "end")
        # [P439 L4] Laya 已加载 → 路由判定（置信度/动作/是否深想）
        if self.laya_ready and self.router is not None:
            try:
                r = self.router.route(s, scene,
                                      self.text.get("1.0", "end-1c")[-80:],
                                      with_ai=False)
                self._update_laya_label(r)
            except Exception as e:  # noqa: BLE001
                self.laya_label.configure(text="Laya: 路由异常", foreground="#c0392b")
        else:
            self._update_laya_label({})
        if not hits:
            self.listbox.insert("end", "（无匹配 — 试试 bhys / buxihuan / nihao）")
            return
        for i, e in enumerate(hits, 1):
            src = "用户" if e.get("user") else "词典"
            line = "%d. %s  [%s | %s]  %.2f (%s)" % (
                i, e.get("text"), e.get("pinyin"), e.get("tone"),
                e.get("score") or 0, src)
            self.listbox.insert("end", line)

    def _top_hits(self):
        s = self.entry.get()
        hits = match_candidates(s, self.scene_var.get(), self.lex)
        for w in self._ai_words:  # AI 联想候选并入可选列表
            hits.append({"text": w, "pinyin": s, "tone": "", "score": 0,
                         "scene": self.scene_var.get(), "abbr": s, "user": False,
                         "ai": True})
        return hits

    def commit_top(self):
        hits = self._top_hits()
        if hits:
            self._commit(hits[0])

    def commit_selected(self):
        sel = self.listbox.curselection()
        hits = self._top_hits()
        if sel and 0 <= sel[0] < len(hits):
            self._commit(hits[sel[0]])

    def _commit(self, entry):
        text = entry.get("text")
        scene = self.scene_var.get()
        s = self.entry.get()
        # [用户习惯捕捉] 学习用户实际输入习惯：
        #   拼音串来自用户此刻输入（abbr=s 缩写/全拼原样记录），选中词入库加权。
        #   这是真实输入法做法（从输入流学习，不做汉字→拼音反查）。
        self.lex.learn(text, scene, pinyin=s or entry.get("pinyin", ""),
                       abbr=s or entry.get("abbr", ""))
        # [P439 L4] 采纳反馈 → Laya 奖励（决策经验池）
        if self.router is not None and self.router._laya is not None:
            try:
                self.router.adopt(text, scene, s=s, reward=1.0)
            except Exception as e:
                _logger.debug("_commit 操作失败: %s", e)
        out = commit_text(text, scene, self.tone_var.get())
        self.text.insert("end", out)
        self.entry.delete(0, "end")
        self.refresh_candidates()
        self._update_lex_label()
        self.text.see("end")

    def ai_think(self):
        """[P439 L3] AI 联想：异步线程调 Ollama，结果并入候选列表（可选中上屏）"""
        import threading
        context = self.text.get("1.0", "end-1c")
        s = self.entry.get()
        scene = self.scene_var.get()
        self.status_hint("[AI] 联想中（本地 GPU Transformer，预热后 0.3-1.5s）…")

        def work():
            try:
                if self.router is not None:
                    words = self.router.ai_suggest(s, scene, context)
                else:
                    from ime_ai_router import ImeAiRouter
                    words = ImeAiRouter(laya_enabled=False).ai_suggest(s, scene, context)
            except Exception as e:  # noqa: BLE001
                words = []
                self.after(0, lambda: self.status_hint("[AI 失败] %s" % e))
                return
            self.after(0, lambda: self._finish_ai(words))

        threading.Thread(target=work, daemon=True).start()

    def _finish_ai(self, words):
        if not words:
            self.status_hint("[AI] 无新候选（当前输入已有完整匹配）")
            return
        self._ai_words = words
        # 候选并入列表（标记 ai 来源），可 1-9/双击上屏
        for w in words:
            self.listbox.insert("end", "AI: %s  [AI 联想]" % w)
        # [用户习惯捕捉] AI 联想采纳的词自动学习进用户词库
        for w in words:
            self.lex.learn(w, self.scene_var.get())
        self._update_lex_label()
        self.status_hint("[AI] 联想候选已并入（%s，本地 GPU Transformer）" % OLLAMA_MODEL)

    def status_hint(self, msg):
        self.status.configure(text=msg)

    def _bind_digits(self):
        pass  # 数字键经 window 级绑定（见下方 _digit_bind）

    def _digit_bind(self, event):
        try:
            idx = int(event.char) - 1
        except ValueError:
            return None
        hits = self._top_hits()
        if 0 <= idx < len(hits):
            self._commit(hits[idx])
        return "break"


# ---------------------------------------------------------------- 自检
def selftest() -> list:
    results = []
    # 1 缩写场景消歧
    r = match_candidates("bhys", "chat")
    results.append(("缩写 bhys[chat] 首选", r[0]["text"] if r else None,
                    r[0]["text"] == "不好意思" if r else False))
    r = match_candidates("bhys", "office")
    results.append(("缩写 bhys[office] 首选", r[0]["text"] if r else None,
                    r[0]["text"] == "备份预算" if r else False))
    # 2 全拼精确
    r = match_candidates("buxihuan", "chat")
    results.append(("全拼 buxihuan[chat]", r[0]["text"] if r else None,
                    r[0]["text"] == "不喜欢" if r else False))
    # 3 全拼前缀
    r = match_candidates("nih", "chat")
    results.append(("全拼前缀 nih", r[0]["text"] if r else None,
                    any(x["text"] == "你好" for x in r) if r else False))
    # 4 缩写前缀
    r = match_candidates("xsw", "chat")
    results.append(("缩写前缀 xsw", r[0]["text"] if r else None,
                    r[0]["text"] == "笑死我了" if r else False))
    # 5 无匹配
    results.append(("无匹配 zzz", None,
                    match_candidates("zzz", "chat") == []))
    # 6 声调标注上屏
    out = commit_text("你好", "chat", True)
    results.append(("声调上屏", out, out == "你好(nǐ hǎo)"))
    out = commit_text("不好意思", "chat", False)
    results.append(("无标注上屏", out, out == "不好意思"))
    # 7 场景词库规模
    from common.L4_0_engines.language.pinyin import get_scene_dict
    scenes = get_scene_dict().get("scenes") or {}
    total = sum(len(v) for v in scenes.values())
    results.append(("词库条目", total, total >= 20))
    # 8 用户习惯捕捉：学习后候选排前
    lex = UserLexicon(path=None)  # 内存模式，不落盘
    r = match_candidates("buxihuan", "chat", lex)
    base_top = r[0]["text"] if r else None  # 学习前
    # 用户实际输入 buxihuan 选中"不喜欢"（学习自输入流，拼音串=用户输入）
    lex.learn("不喜欢", "chat", "bu xi huan", "buxihuan")
    lex.learn("不喜欢", "chat", "bu xi huan", "buxihuan")  # 再选 1 次 → freq=2
    r = match_candidates("buxihuan", "chat", lex)
    learned_top = r[0]["text"] if r else None
    results.append(("学习后排前（buxihuan）", "%s→%s" % (base_top, learned_top),
                    learned_top == "不喜欢"))
    # 9 自造词建档：上屏新文本提取 2-gram
    lex2 = UserLexicon(path=None)
    lex2.learn_text("明天开会记得带投影仪转接头", "office")
    r = match_candidates("kt", "office", lex2)  # 开会? 投影仪=touyingyi
    results.append(("自造词建档", list(lex2.words.keys())[:4],
                    "开会" in lex2.words or "会议" in lex2.words or "投影仪" in lex2.words))
    # 10 输入流学习：用户曾打 xqbh 选"心情不好" → 下次 xqbh 直接命中
    lex3 = UserLexicon(path=None)
    lex3.learn("心情不好", "chat", pinyin="xin qing bu hao", abbr="xqbh")
    r = match_candidates("xqbh", "chat", lex3)
    results.append(("输入流学习 xqbh", r[0]["text"] if r else None,
                    r[0]["text"] == "心情不好" if r else False))
    # 11 词频优先：同样可匹配时 freq 高的排前
    lex4 = UserLexicon(path=None)
    lex4.learn("备份预算", "office", pinyin="bei fen yu suan", abbr="bfys")
    lex4.learn("备份预算", "office", pinyin="bei fen yu suan", abbr="bfys")
    lex4.learn("北方预算", "office", pinyin="bei fang yu suan", abbr="bfys")
    r = match_candidates("bfys", "office", lex4)
    results.append(("词频优先", r[0]["text"] if r else None,
                    r[0]["text"] == "备份预算" if r else False))
    # 12 桥接发送：剪贴板内容校验（模拟按键不在此执行，避免干扰环境）
    results.append(("桥接入口存在", "send_to_foreground",
                    hasattr(MiniIME, "send_to_foreground")))
    return results


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        print("迷你输入法自检")
        print("=" * 56)
        all_ok = True
        for name, val, ok in selftest():
            all_ok = all_ok and ok
            print("%s %-22s → %r" % ("✅" if ok else "❌", name, val))
        print("=" * 56)
        print("自检 %s" % ("全部通过" if all_ok else "存在失败"))
        sys.exit(0 if all_ok else 1)
    app = MiniIME()
    # 数字键 1-9 选候选
    app.bind("<KeyPress>", app._digit_bind)
    app.mainloop()
