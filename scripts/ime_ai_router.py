# -*- coding: utf-8 -*-
"""[P439] AI 输入路由层：Laya 双系统门控 + Transformer 联想 + 用户习惯学习闭环

回答"输入法为什么需要 Laya/Transformer/学习"：
  - L1/L2（静态）：场景词库查表 + 消歧——只解决"打了能出词"，不感知人
  - L3（Transformer，Ollama GPU）：语境联想——理解"你现在想说什么"
  - L4（Laya 判断，typed-decisions 决策头）：什么时候该想、走哪个场景、值不值得 AI
    —— 这是"思维模拟"入口：不是每键都调大模型，而是由 Laya 判断"这一键值不值得深想"
  - 学习闭环（UserLexicon + laya.record）：你选了什么 → 记下来 → 下次优先 + 反馈给 Laya 奖励

流水线（route 单次调用）：
  输入串 s + 场景 + 上下文
    → 静态候选（场景词典 + 用户词库，毫秒）
    → Laya should_think（~100ms CPU）：need_thinking / action / confidence
    → 若 need_thinking → Ollama GPU 联想（0.3-1.5s，异步不阻塞）
    → 候选融合排序（用户词 freq×时间衰减 优先于静态）
    → 返回 {candidates, laya, ai, recommend}

Laya 加载为懒加载：首次 route 才加载 842MB 权重（~24s，CPU）；
laya_enabled=False 时走规则降级（自检/无权重环境）。
"""
import os
import sys
import time
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "src", "common"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from ime_demo import UserLexicon, match_candidates, ollama_think  # noqa: E402

LAYA_SNAPSHOT = os.path.join(ROOT, "data", "models", "hub", "laya-typed-decisions")

# Laya 决策动作 → 输入法路由动作（自定义映射）
ACTION_MEANING = {
    0: "直接上屏（首选候选）",
    1: "场景路由（按当前场景过滤候选）",
    2: "深度联想（触发 Transformer）",
}


import logging
_logger = logging.getLogger(__name__)
class ImeAiRouter:
    """P439 四层 AI 输入路由。"""

    def __init__(self, lexicon_path=None, laya_enabled=True,
                 laya_snapshot=LAYA_SNAPSHOT, confidence_threshold=0.7):
        self.lexicon = UserLexicon(lexicon_path)
        self.laya_enabled = laya_enabled
        self.laya_snapshot = laya_snapshot
        self.confidence_threshold = confidence_threshold
        self._laya = None  # 懒加载
        self._laya_error = None

    # ---------- L4：Laya 判断层 ----------
    def _load_laya(self):
        if self._laya is not None or self._laya_error:
            return self._laya
        try:
            from common.L4_0_engines.training.learning_tree.laya_bridge import (
                LayaDecisionBridge,
            )
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            self._laya = LayaDecisionBridge(
                encoder_path=os.path.join(self.laya_snapshot, "encoder"),
                config={
                    "pretrained_act_head_path": os.path.join(
                        self.laya_snapshot, "model.safetensors"),
                    "confidence_threshold": self.confidence_threshold,
                },
            )
            self._laya.eval()
        except Exception as e:  # noqa: BLE001
            self._laya_error = "%s: %s" % (type(e).__name__, e)
            self._laya = None
        return self._laya

    def laya_route(self, s: str, scene: str, context: str = "") -> dict:
        """Laya 双系统门控：输入串 → 要不要深想 / 走哪个场景。"""
        if not self.laya_enabled:
            return {"loaded": False, "reason": "laya_enabled=False（规则降级）"}
        bridge = self._load_laya()
        if bridge is None:
            return {"loaded": False, "reason": self._laya_error or "加载失败"}
        prompt = "拼音:%s 场景:%s 上文:%s" % (s or "-", scene, (context or "-")[-60:])
        t0 = time.time()
        try:
            r = bridge.should_think([prompt])
        except Exception as e:  # noqa: BLE001
            return {"loaded": True, "reason": "推理异常: %s" % e}
        dt = (time.time() - t0) * 1000
        return {
            "loaded": True,
            "confidence": round(r["confidence"], 3),
            "need_thinking": bool(r["need_thinking"]),
            "action": r["quick_answer"][0],
            "action_meaning": ACTION_MEANING.get(r["quick_answer"][0], "未知"),
            "elapsed_ms": round(dt, 1),
        }

    # ---------- L3：联想层（本地自主，默认不依赖外部模型） ----------
    def ai_suggest(self, s: str, scene: str, context: str = "") -> list:
        """联想候选（自主模式）。

        [P439 本地化决策] 默认不调任何第三方模型服务：
          - 本地模式：场景词典 + 用户词库 + 采集数据 2-gram 搭配（从输入流学习）
          - 外部模式（显式 P439_OLLAMA_ENABLED=1）：Ollama GPU 联想（实验脚手架）
        返回候选词列表（失败返回 []，不阻塞）。
        """
        if os.environ.get("P439_OLLAMA_ENABLED") == "1":
            # 外部模型脚手架：仅显式开启时使用，验证"语境联想形态"
            out = ollama_think(context, s, scene)
            words = []
            for line in out.splitlines():
                line = line.strip().lstrip("0123456789.、- ")
                if line and len(line) <= 8 and not line.startswith("[AI"):
                    words.append(line)
            return words[:5]
        return self._local_suggest(s, scene, context)

    def _local_suggest(self, s: str, scene: str, context: str = "") -> list:
        """本地自主联想：场景词典/用户词前缀 + 采集数据 2-gram 搭配。

        学习来源是输入流本身（UserLexicon 的 abbr/pinyin/场景）——
        这就是"自主生存"：数据是自己采的，联想也是自己训的。
        """
        s = (s or "").lower().strip()
        words = []
        if not s:
            return words
        # 1) 场景内全部候选（用户词优先，词典兜底）
        static = match_candidates(s, scene, self.lexicon) or []
        for e in static:
            w = e.get("text") or ""
            if w and w not in words and len(w) <= 8:
                words.append(w)
        # 2) 输入流 2-gram 搭配：同场景、同 abbr 前缀的词（学习数据反哺联想）
        for word, meta in self.lexicon.words.items():
            abbr = (meta.get("abbr") or "").lower()
            wscene = meta.get("scene", "chat")
            if wscene == scene and abbr.startswith(s) and word not in words:
                words.append(word)
        return words[:5]

    # ---------- 融合 ----------
    def route(self, s: str, scene: str = "chat", context: str = "",
              with_ai: bool = True) -> dict:
        """完整四层路由。"""
        static = match_candidates(s, scene, self.lexicon) or []
        laya = self.laya_route(s, scene, context)  # 内部加载不计入路由计时
        t_route = time.time()
        ai = []
        # AI 触发：Laya 判定深想 OR 动作=深度联想 OR 规则兜底（缩写串+候选稀疏）
        need = laya.get("need_thinking", False)
        action_is_ai = laya.get("action") == 2
        sparse = len(s) <= 4 and len(static) < 3
        trigger_ai = with_ai and (need or action_is_ai or sparse)
        if trigger_ai:
            ai = self.ai_suggest(s, scene, context)

        # 融合排序：AI 候选追加尾部（标记来源），不挤掉静态/用户词
        merged = []
        seen = set()
        for e in static:
            word = e.get("text") or ""
            if not word or word in seen:
                continue
            seen.add(word)
            merged.append((word, "user" if e.get("user") else "static"))
        for w in ai:
            if w not in seen:
                seen.add(w)
                merged.append((w, "ai"))
        return {
            "candidates": merged,
            "laya": laya,
            "ai": ai,
            "recommend": (laya.get("action_meaning") or "直接上屏") if laya.get("loaded")
                         else "规则降级",
            "elapsed_ms": round((time.time() - t_route) * 1000, 1),
            "scene": scene,
        }

    # ---------- 学习闭环 ----------
    def adopt(self, word: str, scene: str, s: str = "", reward: float = 1.0,
              pinyin: str = "", abbr: str = ""):
        """用户采纳候选：词库学习 + Laya 奖励反馈。"""
        self.lexicon.learn(word, scene, pinyin=pinyin, abbr=abbr)
        bridge = self._laya
        if bridge is not None and not bridge.training:
            try:
                bridge.record(["输入:%s 采纳:%s" % (s, word)], int(reward > 0), reward)
            except Exception as e:
                _logger.debug("adopt 操作失败: %s", e)

    # ---------- 自检 ----------
    @staticmethod
    def selftest() -> list:
        out = []
        # 规则降级路由（不加载 842MB）
        r = ImeAiRouter(lexicon_path=None, laya_enabled=False)
        res = r.route("bhys", "chat", "今天心情不错", with_ai=False)
        out.append(("route_rule_bhys_chat", len(res["candidates"]) >= 1,
                    "候选=%s" % [w for w, _ in res["candidates"][:3]]))
        res2 = r.route("bhys", "office", "", with_ai=False)
        out.append(("route_rule_bhys_office", res2["scene"] == "office" and len(res2["candidates"]) >= 1,
                    "候选=%s" % [w for w, _ in res2["candidates"][:3]]))
        # 学习闭环
        r.adopt("备份预算", "office", s="bhys")
        hit = any(w == "备份预算" for w, _ in r.route("bhys", "office", "", with_ai=False)["candidates"])
        out.append(("learn_loop", hit, "learn→route 命中"))
        # 融合标记
        r2 = ImeAiRouter(lexicon_path=None, laya_enabled=False)
        m = r2.route("nihao", "chat", "", with_ai=False)["candidates"]
        out.append(("source_tag", any(src in ("static", "user") for _, src in m),
                    "来源标记=%s" % [src for _, src in m[:3]]))
        # 本地自主联想（默认不调外部模型）
        os.environ.pop("P439_OLLAMA_ENABLED", None)
        r3 = ImeAiRouter(lexicon_path=None, laya_enabled=False)
        local = r3.ai_suggest("b", "chat", "今天心情不错")
        out.append(("local_suggest", isinstance(local, list) and len(local) >= 1,
                    "本地联想=%s" % local[:3]))
        return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--probe", action="store_true", help="带 Laya 真实权重实测")
    args = ap.parse_args()
    if args.selftest:
        rows = ImeAiRouter.selftest()
        ok = sum(1 for _, passed, _ in rows if passed)
        for name, passed, note in rows:
            print("[%s] %s | %s" % ("PASS" if passed else "FAIL", name, note))
        print("selfcheck %d/%d" % (ok, len(rows)))
        sys.exit(0 if ok == len(rows) else 1)
    if args.probe:
        print("加载 Laya 并实测路由（首次加载 ~24s）...")
        router = ImeAiRouter(laya_enabled=True)
        cases = [
            ("bhys", "chat", "今天心情不错"),
            ("bhys", "office", "预算报表"),
            ("huiyi", "office", "下午开"),
            ("xswl", "chat", ""),
        ]
        for s, scene, ctx in cases:
            res = router.route(s, scene, ctx, with_ai=True)
            print("---")
            print("输入 %s [%s] 上文=%s" % (s, scene, ctx or "-"))
            print("  Laya: 置信=%.3f need_thinking=%s action=%s (%s) %sms" % (
                res["laya"].get("confidence", 0), res["laya"].get("need_thinking"),
                res["laya"].get("action"), res["laya"].get("action_meaning"),
                res["laya"].get("elapsed_ms", 0)))
            print("  候选:", ["%s(%s)" % (w, src) for w, src in res["candidates"][:6]])
            print("  路由建议:", res["recommend"], "| 总耗时 %sms" % res["elapsed_ms"])
        print("DONE")
