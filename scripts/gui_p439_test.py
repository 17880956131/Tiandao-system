# -*- coding: utf-8 -*-
"""[P439] 音意双通输入法 · 功能测试验证台（GUI）

把 P439 已落地的六条能力做成图形化测试界面，逐项验证并展示结果（另附引擎链路量化效果页）：
  A. O6 权重动态探针   —— 真实权重加载链路的探针校验（Qwen GGUF 三段指纹）
  B. O3/O4 场景拼音    —— 缩写场景消歧 / 多音字定音 / 带调标注（可交互输入）
  C. STT 字音规范化    —— 音频引擎 normalize_stt_text（场景消歧 + 多音字）
  D. O1 OOV 生成器     —— 液态突触推理期词向量生成
  E. 脑区协调矩阵消费  —— 认知意识矩阵 encode 消费 P439 编码器
  F. O1 双路分流       —— 热词直查 → OOV 液态生成（词嵌入路径）
  G. 引擎链路量化效果  —— 真实数据（探针哈希/场景调制 L2/OOV 邻域余弦/双路数值/STT 输出）

运行方式：
  交互界面：  .\\.venv\\Scripts\\python.exe scripts\\gui_p439_test.py
  自检测试：  .\\.venv\\Scripts\\python.exe scripts\\gui_p439_test.py --selftest
              （headless 顺序跑 A-F 核心逻辑，输出 PASS/FAIL，供自动化验证）
"""
import os
import sys
import threading
import tkinter as tk
from tkinter import ttk, scrolledtext

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)  # 兼容 src.common.* 导入

OK = "✅"; FAIL = "❌"; INFO = "➤"
GREEN = "#1a7f37"; RED = "#b42318"; GRAY = "#57606a"


# ---------------------------------------------------------------- 核心测试逻辑
def test_o6_probe() -> dict:
    """A. O6 权重动态探针（真实加载链路行为）"""
    from common.L2_0_tools.modeling.weights.unified_weight_loader import (
        UnifiedWeightLoader)
    loader = UnifiedWeightLoader()
    real = os.path.join(
        ROOT, "data/models/gguf/qwen/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf")
    if not os.path.exists(real):
        return {"name": "A. O6 权重动态探针", "status": FAIL,
                "detail": "Qwen GGUF 不存在（跳过；探针仅对登记模型生效）",
                "skip": True}
    r = loader.verify_weight_probe(real)
    checked = r.get("checked") if isinstance(r.get("checked"), list) else []
    ok = r.get("status") == "ok"
    return {"name": "A. O6 权重动态探针", "status": OK if ok else FAIL,
            "detail": "文件: %s\n探针: %s | 校验段: %d | 原因: %s\n加载钩子放行: %s"
                      % (os.path.basename(real), r.get("status"), len(checked),
                         r.get("reason"), loader._verify_or_skip(real))}


def test_pinyin(abbr: str = "bhys", scene: str = "chat") -> dict:
    """B. O3/O4 场景拼音（可交互参数）"""
    from common.L4_0_engines.language.pinyin import (
        abbreviate_to_full, annotate_tone, resolve_polyphone)
    cand = abbreviate_to_full(abbr, scene=scene)
    cand_txt = "; ".join("%s(%.2f)" % (c[0], c[1]) for c in cand[:3])
    tone = annotate_tone("这个方案很行，文件还得交", scene=scene)
    poly = resolve_polyphone("行", scene=scene)
    return {"name": "B. 场景拼音[%s]" % scene,
            "status": OK if cand else FAIL,
            "detail": "缩写 '%s' → %s\n多音字'行'[%s] → %s\n带调标注(逐字) → %s"
                      % (abbr, cand_txt, scene,
                         poly[0]["tone"] if poly else "无",
                         " ".join("'%s'%s" % (t["char"], t["tone"])
                                  for t in tone[:4]))}


def test_stt(text: str = "这个方案很行，文件还得交", scene: str = "office") -> dict:
    """C. STT 字音规范化（音频引擎旁路）"""
    import types
    from common.L4_0_engines.audio.audio_types import AudioEngineConfig
    from common.L4_0_engines.audio.unified_audio_engine import UnifiedAudioEngine
    cfg = AudioEngineConfig()
    cfg.stt_scene = scene
    stub = types.SimpleNamespace(config=cfg)
    result = UnifiedAudioEngine.normalize_stt_text(stub, text)
    if result is None:
        return {"name": "C. STT 规范化", "status": FAIL,
                "detail": "normalize_stt_text 返回 None"}
    poly = [(p["char"], p["readings"][0]["tone"])
            for p in result["polyphone"][:4]]
    return {"name": "C. STT 规范化[%s]" % scene,
            "status": OK,
            "detail": "文本: %s\n场景: %s | 多音字: %s\n(开关 stt_pinyin_normalize 默认 False=零侵入)"
                      % (result["text"], result["scene"], poly)}


def test_oov() -> dict:
    """D. O1 OOV 生成器（液态突触推理期词向量生成）"""
    import torch
    from common.L4_1_models.liquid.oov_generator import LiquidOovGenerator
    gen = LiquidOovGenerator(embed_dim=128)
    seed, ctx = torch.randn(128), torch.randn(128)
    v = gen.generate(seed, ctx)
    if v is None:
        return {"name": "D. O1 OOV 生成", "status": FAIL,
                "detail": "生成器未启用（model_liquid_oov enabled=false）"}
    rel = (v - seed).norm().item() / seed.norm().item()
    rep = torch.allclose(v, gen.generate(seed, ctx), atol=1e-6)
    return {"name": "D. O1 OOV 生成", "status": OK if rep else FAIL,
            "detail": "启用: %s | 维度: %s | 语境调制相对幅度: %.4f\n复现性: %s"
                      % (gen.enabled, tuple(v.shape), rel, rep)}


def test_matrix() -> dict:
    """E. 脑区协调 —— 认知意识矩阵消费 P439 编码器"""
    import torch
    from common.L4_1_models.matrix.core import CognitiveMatrixCore
    from common.L4_0_engines.language.pinyin import PinyinSceneEncoder
    from common.L4_1_models.liquid.oov_generator import LiquidOovGenerator
    core = CognitiveMatrixCore()
    core.register_encoder("pinyin", PinyinSceneEncoder(embed_dim=128), "language")
    core.register_encoder("text", PinyinSceneEncoder(embed_dim=128), "language")
    core.register_encoder("oov_liquid", LiquidOovGenerator(embed_dim=128), "language")
    text = "这个方案很行，文件还得交"
    vo = core.encode(text, encoder_name="pinyin", scene="office")
    vc = core.encode(text, encoder_name="pinyin", scene="chat")
    voov = core.encode(torch.randn(128), encoder_name="oov_liquid")
    nz_o = bool(vo.abs().sum() > 0); sens = bool((vo - vc).abs().sum() > 0)
    nz_v = bool(voov.abs().sum() > 0)
    ok = nz_o and sens and nz_v
    return {"name": "E. 脑区协调矩阵消费", "status": OK if ok else FAIL,
            "detail": "encode('pinyin',office) 非零: %s | 场景敏感(office≠chat): %s\n"
                      "encode('oov_liquid') 非零: %s\n装配: cognitive_matrix_assembly.yaml → language_system/BR6"
                      % (nz_o, sens, nz_v)}


def test_dual_route() -> dict:
    """F. O1 双路分流 —— 热词直查 → OOV 液态生成（词嵌入路径）"""
    import numpy as np
    from common.L4_0_engines.infra.unified.vocabulary.manager import (
        UnifiedVocabularyManager)
    m = UnifiedVocabularyManager(max_vocab=200, embed_dim=128, liquid_oov=True)
    m.dynamic_extend("深度学习", np.ones(128, dtype=np.float32) * 0.5)
    hit = m.get_embedding("深度学习")
    v1 = m._infer_embedding("量子纠缠场")
    v2 = m._infer_embedding("量子纠缠场")
    unk = m.get_embedding(m.encode("<UNK>"))
    m0 = UnifiedVocabularyManager(max_vocab=200, embed_dim=128)
    m0._infer_embedding("量子纠缠场")
    hit_ok = hit is not None and abs(float(hit[0]) - 0.5) < 1e-5
    gen_ok = (v1 is not None and v1.shape == (128,)
              and bool(np.abs(v1).sum() > 0) and bool(np.abs(v1 - unk).sum() > 0))
    rep_ok = bool(np.abs(v1 - v2).sum() == 0)
    zero_ok = m0._liquid_oov_gen is None
    ok = hit_ok and gen_ok and rep_ok and zero_ok
    return {"name": "F. O1 双路分流", "status": OK if ok else FAIL,
            "detail": "① 热词直查命中: %s (首分量 %.3f)\n② OOV 液态生成: 维度 %s | 非零 %s | 与UNK区分 %s\n"
                      "③ 可复现: %s\n④ 默认关零回归: %s"
                      % (hit_ok, float(hit[0]) if hit is not None else 0,
                         tuple(v1.shape) if v1 is not None else None,
                         bool(np.abs(v1).sum() > 0) if v1 is not None else None,
                         bool(np.abs(v1 - unk).sum() > 0) if v1 is not None else None,
                         rep_ok, zero_ok)}


def test_engine_effects() -> dict:
    """G. 引擎链路量化效果 —— 借助引擎/全脑模型消费后的真实数据

    不是组件"通过/不通过"，而是链路下游能看到的实际数值：
      G1 探针真实数据   —— Qwen 文件大小 / 三段 sha256 / 加载钩子放行
      G2 场景调制进矩阵 —— 同句 office vs chat 特征 L2 距离（量化"场景敏感"）
      G3 OOV 语义邻域   —— 生成向量与邻域均值余弦 vs 随机向量余弦（证明非随机）
      G4 双路数值       —— 直查精确值 / 生成与 UNK 的 L2 距离
      G5 STT 引擎方法   —— normalize_stt_text 多音字定音输出
    """
    import hashlib
    import numpy as np
    import torch
    lines = []; ok = True

    # G1 真实探针数据（UnifiedWeightLoader 加载引擎 + weight_integrity.yaml 配置）
    from common.L2_0_tools.modeling.weights.unified_weight_loader import (
        UnifiedWeightLoader)
    loader = UnifiedWeightLoader()
    real = os.path.join(ROOT, "data/models/gguf/qwen/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf")
    if os.path.exists(real):
        size = os.path.getsize(real)
        probe = loader.verify_weight_probe(real)
        import yaml
        with open(os.path.join(ROOT, "configs/model/weight_integrity.yaml"),
                  encoding="utf-8") as f:
            wi = yaml.safe_load(f)
        entries = (wi.get("weight_integrity") or {}).get("probes") or []
        entry = next((e for e in entries
                      if "qwen" in (e.get("path") or "").lower()), None)
        segs = (entry or {}).get("segments") or []
        seg_info = ["%s:%s" % (s.get("name", "?"), str(s.get("sha256", "?"))[:12])
                    for s in segs]
        lines.append("G1 真实探针: %s | 大小 %.2f GB | 校验 %s(%s)"
                     % (os.path.basename(real), size / 1024**3,
                        probe.get("status"), probe.get("reason")))
        lines.append("   探针段: %d 段 [%s] | 加载钩子放行: %s"
                     % (len(seg_info), " | ".join(seg_info),
                        loader._verify_or_skip(real)))
    else:
        lines.append("G1 真实探针: Qwen GGUF 不存在（跳过）")

    # G2 场景调制进矩阵（认知意识矩阵消费链路）
    from common.L4_1_models.matrix.core import CognitiveMatrixCore
    from common.L4_0_engines.language.pinyin import PinyinSceneEncoder
    from common.L4_1_models.liquid.oov_generator import LiquidOovGenerator
    core = CognitiveMatrixCore()
    core.register_encoder("pinyin", PinyinSceneEncoder(embed_dim=128), "language")
    core.register_encoder("text", PinyinSceneEncoder(embed_dim=128), "language")
    core.register_encoder("oov_liquid", LiquidOovGenerator(embed_dim=128), "language")
    text = "这个方案很行，文件还得交"
    v_o = core.encode(text, encoder_name="pinyin", scene="office").float()
    v_c = core.encode(text, encoder_name="pinyin", scene="chat").float()
    v_t = core.encode("今天天气不错", encoder_name="pinyin", scene="office").float()
    l2_scene = (v_o - v_c).norm().item()
    l2_sem = (v_o - v_t).norm().item()
    lines.append("G2 场景调制进矩阵: 同句 office↔chat 特征 L2 = %.4f | 异句 L2 = %.4f"
                 % (l2_scene, l2_sem))
    lines.append("   特征前 4 维 [office]: %s"
                 % np.round(v_o.numpy()[:4], 4).tolist())
    ok = ok and l2_scene > 0

    # G3 OOV 语义邻域验证（液态生成 ≠ 随机填充）
    from common.L4_0_engines.infra.unified.vocabulary.manager import (
        UnifiedVocabularyManager)
    m = UnifiedVocabularyManager(max_vocab=200, embed_dim=128, liquid_oov=True)
    m.dynamic_extend("机器", np.full(128, 0.30, dtype=np.float32))
    m.dynamic_extend("学习", np.full(128, 0.60, dtype=np.float32))
    gen_v = torch.as_tensor(m._infer_embedding("机器学习"), dtype=torch.float32)
    neighbor = torch.full((128,), 0.45)
    rand_v = torch.randn(128)
    cos_gen = torch.nn.functional.cosine_similarity(gen_v, neighbor, dim=0).item()
    cos_rand = torch.nn.functional.cosine_similarity(rand_v, neighbor, dim=0).item()
    lines.append("G3 OOV 语义邻域: 生成向量 vs 邻域均值[机器+学习] 余弦 = %.4f"
                 % cos_gen)
    lines.append("   对照: 纯随机向量 vs 同邻域 余弦 = %.4f（生成落在邻域、随机不落）"
                 % cos_rand)
    ok = ok and cos_gen > cos_rand + 0.2

    # G4 双路数值（词嵌入路径）
    hit = m.get_embedding("机器")
    unk = m.get_embedding(m.encode("<UNK>"))
    l2_gen_unk = (gen_v - torch.as_tensor(unk)).norm().item()
    lines.append("G4 双路数值: 热词直查首分量 = %.3f | OOV生成与UNK L2距离 = %.4f"
                 % (float(hit[0]), l2_gen_unk))
    ok = ok and l2_gen_unk > 0.01

    # G5 STT 引擎方法（unified_audio_engine）
    import types
    from common.L4_0_engines.audio.audio_types import AudioEngineConfig
    from common.L4_0_engines.audio.unified_audio_engine import UnifiedAudioEngine
    cfg = AudioEngineConfig(); cfg.stt_scene = "office"
    res = UnifiedAudioEngine.normalize_stt_text(
        types.SimpleNamespace(config=cfg), "这个方案很行，文件还得交")
    if res:
        poly = ["%s→%s" % (p["char"], p["readings"][0]["tone"])
                for p in res["polyphone"]]
        lines.append("G5 STT 引擎方法: 文本=%s | 多音字=%s"
                     % (res["text"], poly))
    return {"name": "G. 引擎链路量化效果", "status": OK if ok else FAIL,
            "detail": "\n".join(lines)}


ALL_TESTS = [
    ("A", test_o6_probe), ("B", lambda: test_pinyin()),
    ("C", lambda: test_stt()), ("D", test_oov),
    ("E", test_matrix), ("F", test_dual_route),
    ("G", test_engine_effects),
]


def run_all() -> list:
    """顺序跑 A-F，返回结果列表（供 --selftest 与 GUI 一键全测共用）"""
    results = []
    for tag, fn in ALL_TESTS:
        try:
            results.append(fn())
        except Exception as e:  # noqa: BLE001
            results.append({"name": "%s" % tag, "status": FAIL,
                            "detail": "异常: %s" % e})
    return results


# ---------------------------------------------------------------- GUI
class P439TestGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("P439 音意双通输入法 · 功能测试验证台")
        self.geometry("1000x760")
        self.minsize(900, 640)

        self._build_header()
        self._build_tabs()
        self._build_footer()

    def _build_header(self):
        head = ttk.Frame(self, padding=(12, 10))
        head.pack(fill="x")
        ttk.Label(head, text="P439 音意双通输入法 · 功能测试验证台",
                  font=("Microsoft YaHei UI", 14, "bold")).pack(anchor="w")
        ttk.Label(head, text="A-F 六项已落地能力 · 图形化逐项测试（底层 = 真实项目代码链路）",
                  foreground=GRAY).pack(anchor="w", pady=(2, 0))
        self.summary = ttk.Label(head, text="未运行", font=("Consolas", 10, "bold"))
        self.summary.pack(anchor="w", pady=(6, 0))

    def _make_page(self, notebook, title, desc):
        page = ttk.Frame(notebook, padding=10)
        notebook.add(page, text=title)
        ttk.Label(page, text=desc, foreground=GRAY,
                  wraplength=860).pack(anchor="w", pady=(0, 6))
        return page

    def _build_tabs(self):
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=12, pady=6)

        # A 探针
        p = self._make_page(nb, "A 权重探针",
                            "O6 动态探针：验证模型权重完整性（Qwen GGUF 三段指纹，加载钩子自动执行）")
        ttk.Button(p, text="运行探针验证",
                   command=lambda: self._run_in_thread(p, test_o6_probe)).pack(anchor="w")
        self._add_output(p)

        # B 场景拼音
        p = self._make_page(nb, "B 场景拼音",
                            "O3/O4 场景条件化消歧：同一缩写不同场景不同解；多音字按场景定音；带调标注")
        row = ttk.Frame(p); row.pack(anchor="w", pady=4)
        ttk.Label(row, text="缩写:").pack(side="left")
        self.abbr_var = tk.StringVar(value="bhys")
        ttk.Entry(row, textvariable=self.abbr_var, width=10).pack(side="left", padx=4)
        ttk.Label(row, text="场景:").pack(side="left")
        self.scene_var = tk.StringVar(value="chat")
        ttk.Combobox(row, textvariable=self.scene_var, values=("chat", "office", "study"),
                     width=8, state="readonly").pack(side="left", padx=4)
        ttk.Button(row, text="消歧测试",
                   command=lambda: self._run_in_thread(
                       p, lambda: test_pinyin(self.abbr_var.get(), self.scene_var.get()))
                   ).pack(side="left", padx=6)
        self._add_output(p)

        # C STT
        p = self._make_page(nb, "C STT 规范化",
                            "路径1 音频引擎字音规范化：输入转写文本 → 多音字定音 + 场景敏感消歧")
        row = ttk.Frame(p); row.pack(anchor="w", pady=4)
        ttk.Label(row, text="转写文本:").pack(side="left")
        self.stt_text = tk.StringVar(value="这个方案很行，文件还得交")
        ttk.Entry(row, textvariable=self.stt_text, width=30).pack(side="left", padx=4)
        ttk.Label(row, text="场景:").pack(side="left")
        self.stt_scene = tk.StringVar(value="office")
        ttk.Combobox(row, textvariable=self.stt_scene, values=("chat", "office", "study"),
                     width=8, state="readonly").pack(side="left", padx=4)
        ttk.Button(row, text="规范化测试",
                   command=lambda: self._run_in_thread(
                       p, lambda: test_stt(self.stt_text.get(), self.stt_scene.get()))
                   ).pack(side="left", padx=6)
        self._add_output(p)

        # D OOV
        p = self._make_page(nb, "D OOV 生成",
                            "O1 液态突触推理期词向量生成：维度 / 语境调制幅度 / 复现性")
        ttk.Button(p, text="运行生成测试",
                   command=lambda: self._run_in_thread(p, test_oov)).pack(anchor="w")
        self._add_output(p)

        # E 矩阵
        p = self._make_page(nb, "E 矩阵消费",
                            "脑区协调：认知意识矩阵 encode 消费 PinyinSceneEncoder / LiquidOovGenerator")
        ttk.Button(p, text="运行矩阵消费测试",
                   command=lambda: self._run_in_thread(p, test_matrix)).pack(anchor="w")
        self._add_output(p)

        # F 双路
        p = self._make_page(nb, "F 双路分流",
                            "O1 最后一公里：热词直查 → OOV 液态生成（词嵌入查询路径，默认关零回归）")
        ttk.Button(p, text="运行双路分流测试",
                   command=lambda: self._run_in_thread(p, test_dual_route)).pack(anchor="w")
        self._add_output(p)

        # G 引擎效果
        p = self._make_page(nb, "G 引擎效果",
                            "引擎链路量化产出（真实数据）：探针哈希/文件大小、场景调制进矩阵的 L2 距离、"
                            "OOV 生成向量语义邻域余弦、双路数值、STT 引擎方法输出")
        ttk.Button(p, text="运行引擎链路效果测试",
                   command=lambda: self._run_in_thread(p, test_engine_effects)).pack(anchor="w")
        self._add_output(p)

    def _add_output(self, page):
        out = scrolledtext.ScrolledText(page, height=12, font=("Consolas", 10),
                                        state="disabled", wrap="word")
        out.pack(fill="both", expand=True, pady=(8, 0))

    def _build_footer(self):
        foot = ttk.Frame(self, padding=(12, 8))
        foot.pack(fill="x")
        ttk.Button(foot, text="▶ 一键全部测试 (A-F)", command=self.run_all_gui).pack(side="left")
        ttk.Button(foot, text="退出", command=self.destroy).pack(side="right")

    # ------------------------------------------------------------ 交互逻辑
    def _output_text(self, widget, text, color=None):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        if color:
            widget.tag_add("c", "1.0", "end")
            widget.tag_configure("c", foreground=color)
        widget.configure(state="disabled")

    def _run_in_thread(self, page, fn):
        """后台线程跑测试，避免 UI 卡死（探针读大文件慢）"""
        out = self._find_output(page)
        self._output_text(out, "运行中…", GRAY)
        def work():
            try:
                r = fn()
                self.after(0, lambda: self._show_result(out, r))
            except Exception as e:  # noqa: BLE001
                self.after(0, lambda: self._output_text(
                    out, "异常: %s" % e, RED))
        threading.Thread(target=work, daemon=True).start()

    def _find_output(self, page):
        """递归找 ScrolledText：ScrolledText 本体挂在内部 frame 上，
        页面直接 child 是它的 Frame（tkinter 实现细节）"""
        for child in page.winfo_children():
            if isinstance(child, scrolledtext.ScrolledText):
                return child
            found = self._find_output(child)
            if found is not None:
                return found
        return None

    def _show_result(self, out, r):
        self._output_text(out, "%s %s\n%s" % (r["status"], r["name"], r["detail"]),
                          GREEN if r["status"] == OK else RED)

    def run_all_gui(self):
        def work():
            results = run_all()
            n_ok = sum(1 for r in results if r["status"] == OK)
            def update():
                self.summary.configure(
                    text="总计 %d / %d 通过" % (n_ok, len(results)),
                    foreground=GREEN if n_ok == len(results) else RED)
            self.after(0, update)
            # 每页输出
            pages = []
            nb = None
            for child in self.winfo_children():
                if isinstance(child, ttk.Notebook):
                    nb = child
            for tag in "ABCDEFG":
                page = nb.nametowidget(nb.tabs()[int(tag) - 1])
                pages.append((page, self._find_output(page)))
            for (page, out), r in zip(pages, results):
                self.after(0, lambda o=out, rr=r: self._show_result(o, rr))
        threading.Thread(target=work, daemon=True).start()


# ---------------------------------------------------------------- 入口
if __name__ == "__main__":
    if "--selftest" in sys.argv:
        print("P439 功能测试验证台 · 自检测试（headless）\n" + "=" * 62)
        results = run_all()
        for r in results:
            print("%s %s" % (r["status"], r["name"]))
            for line in r["detail"].splitlines():
                print("      " + line)
            print()
        n_ok = sum(1 for r in results if r["status"] == OK)
        print("=" * 62)
        print("总计 %d / %d 通过" % (n_ok, len(results)))
        sys.exit(0 if n_ok == len(results) else 1)
    app = P439TestGUI()
    app.mainloop()
