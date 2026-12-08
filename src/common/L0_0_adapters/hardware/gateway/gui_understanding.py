# -*- coding: utf-8 -*-
"""
GUI 理解模块（GuiUnderstanding）— 屏幕 UI 树文本化 + 意图→目标决策（AutoGLM XML Kernel 路线）

定位：手机屏幕"看"的能力（无需 VLM）——`uiautomator dump` 读 UI 树 → 文本化元素 →
自然语言指令匹配目标 → 交给 HardwareGateway（门控）执行。全脑模型消费屏幕文本描述做决策。

参考：Open-AutoGLM / PhoneAgent XML Kernel（UI 树文本化，快 10-20×、成本低 95%、
准确率 92%+）；项目专项《手机硬件网关与设备控制链路专项记录》§8.5 实测验证。

能力：
  scan()         UI 树文本化：返回屏幕可操作元素列表（文本/类/坐标/可点击）
  screen_text()  屏幕文本描述（推理数据：全脑/P100 转译直接消费）
  decide()       自然语言指令 → 目标元素（精确/包含匹配，可点击优先）
  act()          decide + 经 HardwareGateway 门控执行 + 可选经验沉淀
  get_activation_report()  L13

诚实边界：匹配不到目标 → 返回 ok=False + 屏幕描述（不硬点任意元素）；
XML Kernel 只覆盖有 UI 树的标准控件 APP（游戏/自定义绘制/视频画面无 UI 树）。
"""
import logging
import os
import re
import subprocess
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional

logger = logging.getLogger("gui_understanding")

# 意图中的动作词（decide 时剥离，剩下的作为目标名词）
_ACTION_WORDS = {"打开", "启动", "点击", "点开", "进入", "搜索", "打开一下",
                 "帮我", "请", "打开应用", "启动应用", "返回", "退出", "关闭"}


def _parse_ui_xml(xml_path: str) -> List[Dict[str, Any]]:
    """解析 uiautomator dump XML → 屏幕元素列表"""
    els: List[Dict[str, Any]] = []
    tree = ET.parse(xml_path)
    for node in tree.getroot().iter("node"):
        text = (node.get("text") or "").strip()
        desc = (node.get("content-desc") or "").strip()
        cls = (node.get("class") or "").split(".")[-1]
        bounds = node.get("bounds", "")
        clickable = node.get("clickable") == "true"
        label = text or desc
        m = re.findall(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", bounds)
        if not (label and m):
            continue
        x1, y1, x2, y2 = (int(v) for v in m[0])
        # 只保留可操作元素：clickable=true 或按钮类（纯文本标签非操作目标）
        if not (clickable or cls in ("Button", "ImageButton")):
            continue
        els.append({"text": label, "cls": cls, "cx": (x1 + x2) // 2,
                    "cy": (y1 + y2) // 2, "clickable": clickable,
                    "bounds": bounds})
    # 去重（同文本保留第一个，可点击优先）
    seen: Dict[str, Dict[str, Any]] = {}
    for e in els:
        prev = seen.get(e["text"])
        if prev is None or (not prev["clickable"] and e["clickable"]):
            seen[e["text"]] = e
    return list(seen.values())


# ── [2026-08-20 语音容错匹配] STT 音近误字容错（拼音相似 + 编辑距离）──

def _levenshtein(a: str, b: str) -> int:
    """编辑距离（语音误字容错基础）"""
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (0 if ca == cb else 1)))
        prev = cur
    return prev[-1]


def _pinyin(text: str) -> Optional[List[str]]:
    """中文 → 拼音序列（L8：pypinyin 不可用 → None）"""
    try:
        from pypinyin import lazy_pinyin
        return lazy_pinyin(text)
    except Exception:  # noqa: BLE001 — L8
        return None


def _py_similarity(a: List[str], b: List[str]) -> float:
    """拼音序列相似度（同位置匹配率，含长度差惩罚）"""
    n = max(len(a), len(b))
    if n == 0:
        return 0.0
    match = sum(1 for x, y in zip(a, b) if x == y)
    return match / n


def _fuzzy_score(key: str, text: str) -> float:
    """语音容错匹配分：max(编辑距离归一化, 拼音相似度)；0 不相关"""
    if not key or not text:
        return 0.0
    d_score = 1.0 - _levenshtein(key, text) / max(len(key), len(text))
    k_py, t_py = _pinyin(key), _pinyin(text)
    py_score = _py_similarity(k_py, t_py) if (k_py and t_py) else 0.0
    return max(d_score, py_score)


class GuiUnderstanding:
    """GUI 理解：UI 树文本化 + 意图决策（零 VLM）"""

    def __init__(self, config: Optional[Dict[str, Any]] = None,
                 adb_backend: Any = None):
        self._cfg = config or {}
        self._adb = adb_backend or None
        self._stats: Dict[str, int] = {"scan": 0, "decide_ok": 0,
                                       "decide_fail": 0, "act_ok": 0,
                                       "act_fail": 0}
        self._last_scan: List[Dict[str, Any]] = []

    # ── UI 树文本化（专项 §8.5 实测机制固化为正式接口）──

    def scan(self) -> List[Dict[str, Any]]:
        """uiautomator dump → 屏幕元素列表（L8：失败返回 []）"""
        self._stats["scan"] += 1
        try:
            adb = self._adb_adb()
            if adb is None:
                return []
            rc, _ = self._adb_run(adb, ["shell", "uiautomator", "dump",
                                        "/sdcard/_gui.xml"])
            if rc != 0:
                logger.warning("uiautomator dump 失败")
                return []
            tmp = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..",
                               "..", "data", "cache", "_gui_scan.xml")
            self._adb_run(adb, ["pull", "/sdcard/_gui.xml", tmp])
            self._adb_run(adb, ["shell", "rm", "/sdcard/_gui.xml"])
            if not os.path.exists(tmp):
                return []
            try:
                els = _parse_ui_xml(tmp)
            finally:
                os.remove(tmp)
            self._last_scan = els
            return els
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("UI 树扫描异常: %s", e)
            return []

    def screen_text(self, limit: int = 12) -> str:
        """屏幕文本描述（推理数据：全脑/P100 转译消费）"""
        els = self._last_scan or self.scan()
        lines = ["当前手机屏幕有这些可操作元素："]
        for e in els[:limit]:
            lines.append(f"{e['text']}（{e['cls']}，坐标 {e['cx']},{e['cy']}）")
        return "\n".join(lines)

    # ── 意图→目标决策（文本匹配，可点击优先）──

    def decide(self, intent: str) -> Dict[str, Any]:
        """自然语言指令 → 目标元素

        匹配：剥离动作词 → 目标名词；精确匹配 → 包含匹配（可点击优先）。
        匹配不到 → ok=False + 屏幕描述（诚实不硬点）。
        """
        self._stats["scan"] += 0
        els = self._last_scan or self.scan()
        target = self._match(intent, els)
        if target is None:
            self._stats["decide_fail"] += 1
            return {"ok": False, "reason": "屏幕未找到匹配目标",
                    "intent": intent, "screen_text": self.screen_text(4)}
        self._stats["decide_ok"] += 1
        return {"ok": True, "intent": intent, "element": target,
                "action": "tap", "x": target["cx"], "y": target["cy"],
                "screen_text": self.screen_text(4)}

    def _match(self, intent: str,
               els: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """匹配目标元素：动作词剥离 → 名词 → 精确/包含/模糊（语音容错）"""
        words = re.split(r"[\s,，、]+", intent)
        target_words = [w for w in words if w and w not in _ACTION_WORDS]
        if not target_words:
            return None
        key = "".join(target_words).lower()
        # 精确匹配（可点击优先）
        for e in sorted(els, key=lambda x: not x["clickable"]):
            if key == e["text"].lower():
                return e
        # 包含匹配（可点击优先）
        for e in sorted(els, key=lambda x: not x["clickable"]):
            if key in e["text"].lower() or e["text"].lower() in key:
                return e
        # [2026-08-20 语音容错] 模糊匹配：拼音相似/编辑距离（STT 音近误字容错）
        if len(key) >= 2:
            best_score, best = 0.0, None
            for e in sorted(els, key=lambda x: not x["clickable"]):
                t = e["text"]
                if len(t) < 2:
                    continue
                s = _fuzzy_score(key, t)
                if s > best_score:
                    best_score, best = s, e
            if best is not None and best_score >= 0.6:
                return best
        return None

    # ── 决策+执行（经 HardwareGateway 门控）──

    def act(self, intent: str, gateway: Any) -> Dict[str, Any]:
        """decide → gateway.control(phone, tap)（门控执行）

        gateway: HardwareGateway 实例（phone 通道已注册）。
        """
        d = self.decide(intent)
        if not d.get("ok"):
            self._stats["act_fail"] += 1
            return d
        try:
            r = gateway.control("phone", "tap", {"x": d["x"], "y": d["y"]})
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["act_fail"] += 1
            return {"ok": False, "error": str(e)[:80]}
        if r.get("ok"):
            self._stats["act_ok"] += 1
        else:
            self._stats["act_fail"] += 1
        return {"ok": r.get("ok"), "intent": intent,
                "element": d.get("element"), "gateway_result": r}

    # ── adb 工具 ──

    def _adb_adb(self) -> Optional[str]:
        if self._adb is not None:
            return getattr(self._adb, "_adb", None) or self._adb
        cfg = self._cfg.get("adb") or {}
        path = cfg.get("adb_path") or "adb"
        return path if self._device_online(path) else None

    def _device_online(self, adb_path: str) -> bool:
        try:
            r = subprocess.run([adb_path, "devices"], capture_output=True,
                               text=True, timeout=10)
            return any("device" in line and "devices" not in line
                       for line in r.stdout.splitlines())
        except Exception:  # noqa: BLE001 — L8
            return False

    @staticmethod
    def _adb_run(adb_path: str, args: List[str]) -> tuple:
        r = subprocess.run([adb_path] + args, capture_output=True,
                           text=True, timeout=30)
        return r.returncode, (r.stdout or "").strip()

    # ── L13 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {"module": "GuiUnderstanding (GUI 理解，AutoGLM XML Kernel 路线)",
                "activation": {"ok": True},
                "stats": dict(self._stats),
                "last_scan_elements": len(self._last_scan)}
