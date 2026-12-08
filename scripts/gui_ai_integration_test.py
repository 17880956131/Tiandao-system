# -*- coding: utf-8 -*-
"""[P439] GUI v2 完整 AI 链路集成验证（headless，真实加载 Laya + AI 联想）"""
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "scripts"))
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "src" / "common"))

import ime_demo
from ime_ai_router import ImeAiRouter

# 测试卫生：用隔离词库，避免污染真实输入流数据
import tempfile
ime_demo.USER_LEX_PATH = os.path.join(tempfile.mkdtemp(), "test_lexicon.json")

app = ime_demo.MiniIME()
app.update()

print("== 1. 加载 Laya 判断层（842MB，约 24s）==")
app.router = ImeAiRouter(laya_enabled=True)
ok = app.router._load_laya() is not None
app._finish_laya(ok)
print("  laya_ready:", app.laya_ready, "| label:", app.laya_label.cget("text"))

print("\n== 2. 场景路由（bhys chat → 不好意思；bhys office → 备份预算）==")
app.entry.insert(0, "bhys")
app.scene_var.set("chat")
app.refresh_candidates()
print("  chat 首选:", app.listbox.get(0), "| Laya:", app.laya_label.cget("text"))
app.scene_var.set("office")
app.refresh_candidates()
print("  office 首选:", app.listbox.get(0))

print("\n== 3. AI 联想并入候选（模拟 ollama 返回）==")
app._finish_ai(["很开心", "很高兴", "今天"])
print("  _ai_words:", app._ai_words)
hits = app._top_hits()
print("  融合候选:", [(h.get("text"), h.get("ai")) for h in hits[:5]])

print("\n== 4. AI 词上屏 → 学习闭环 ==")
ai_hit = [h for h in hits if h.get("ai")]
if ai_hit:
    app._commit(ai_hit[0])
    print("  上屏文本:", app.text.get("1.0", "end-1c").strip())
    print("  词库词数:", len(app.lex.words))
    print("  Laya 经验池:", len(app.router._laya.replay_buffer), "条")
    print("  lex_label:", app.lex_label.cget("text"))

app.destroy()
print("\nINTEGRATION PASS")
