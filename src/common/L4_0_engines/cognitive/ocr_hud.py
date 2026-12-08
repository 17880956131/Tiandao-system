# -*- coding: utf-8 -*-
"""
OCR 文字阅读 HUD — 屏幕/画面文字 → 语义提示注入（Phase 8-耦合-HUD-OCR 补丁模块）

用户思想（2026-08-02）：
  模型需要"看电子书/读屏幕文字"时，文字级内容需 OCR 转译——画面里的文字
  经 OCR 提取为文本 → 语义提示注入感知，模型才能真正"读懂"文字内容
  （YOLO 只识别物体，不识别文字；电子书阅读必须 OCR）。

现状（调研实锤）：
  - 系统已装 Tesseract-OCR（C:\\Program Files\\Tesseract-OCR\\tesseract.exe），
    160 种语言含 chi_sim（简体中文）/chi_sim_vert（竖排）
  - 自研 research/tesseract/engine.py 是 Tesseract 模式移植（版面分析），
    无真实文字识别模型 → 用 pytesseract 绑定系统 tesseract 做真实 OCR

设计：
  1. 复用系统 tesseract.exe + pytesseract（轻量绑定，零二进制安装）
  2. lang 自动探测：chi_sim 可用则 chi_sim+eng，否则 eng
  3. L8 优雅降级：tesseract 不可用/OCR 失败 → None（感知路径不受影响）
  4. L13 激活报告：tesseract 路径/语言集/OCR 次数

接线（补丁方法论）：
  - perception_hud translate()：vision 帧存在时调 ocr → _hud["text_hint"]
  - e2e_language_bridge hint_texts 加 text_hint
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
from typing import Any, Dict, Optional

import numpy as np

from common.L1_0_definitions.brand import get_logger

logger = get_logger("ocr_hud")

# 默认配置
OCR_ENABLED = True
OCR_MAX_TEXT = 300        # 注入提示文本最大长度（控制语义占用）
OCR_MIN_INTERVAL_S = 5.0  # 两次 OCR 最小间隔（tesseract 推理开销大）
OCR_LANG_PREFERRED = "chi_sim+eng"  # 优先中文+英文
OCR_LANG_FALLBACK = "eng"

# 常见 tesseract 安装路径（Windows）
_TESSERACT_CANDIDATES = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    "/usr/bin/tesseract",
    "/opt/homebrew/bin/tesseract",
)


class OcrChannel:
    """OCR 文字阅读 HUD — 屏幕/画面文字 → 语义提示文本"""

    _instance: Optional["OcrChannel"] = None

    def __init__(self) -> None:
        self._pytesseract: Any = None
        self._tesseract_path: Optional[str] = None
        self._lang = OCR_LANG_FALLBACK
        self._last_ocr_at = 0.0
        self._ocr_count = 0
        self._activation: Dict[str, Any] = {"ok": False, "error": "未初始化"}
        self._init()

    @classmethod
    def get_instance(cls) -> "OcrChannel":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _init(self) -> None:
        """动态激活（L8）：tesseract 可用即激活，失败降级不 crash"""
        try:
            import pytesseract
            self._pytesseract = pytesseract
            path = os.environ.get("TESSERACT_CMD") or ""
            if not path or not os.path.exists(path):
                for cand in _TESSERACT_CANDIDATES:
                    if os.path.exists(cand):
                        path = cand
                        break
            if not path or not os.path.exists(path):
                raise FileNotFoundError("未找到 tesseract.exe")
            self._pytesseract.pytesseract.tesseract_cmd = path
            self._tesseract_path = path
            # 探测可用语言（含 chi_sim 简体中文）
            langs = self._probe_langs(path)
            self._lang = (OCR_LANG_PREFERRED if "chi_sim" in langs
                          else OCR_LANG_FALLBACK)
            self._activation = {
                "ok": True, "error": None,
                "tesseract_path": path,
                "lang": self._lang,
                "langs_available": len(langs),
                "enabled": OCR_ENABLED,
            }
            logger.info("OCR 文字阅读 HUD 已激活（tesseract %s, lang=%s）",
                        path, self._lang)
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._pytesseract = None
            self._activation = {
                "ok": False, "error": f"{type(e).__name__}: {e}",
                "enabled": OCR_ENABLED,
            }
            logger.warning("OCR 文字阅读 HUD 激活失败(降级无文字提示): %s", e)

    @staticmethod
    def _probe_langs(tesseract_path: str) -> list:
        try:
            r = subprocess.run(
                [tesseract_path, "--list-langs"],
                capture_output=True, text=True, timeout=10,
            )
            out = (r.stdout or "") + (r.stderr or "")
            return [ln.strip() for ln in out.splitlines()
                    if ln.strip() and not ln.strip().startswith("List")]
        except Exception as e:
            logger.debug("_probe_langs 执行失败: %s", e)
            return []

    # ── OCR：画面 → 文字 ──

    def ocr(self, frame: Any) -> Optional[str]:
        """帧/图片 → OCR 文字（清洗后截断）

        Args:
            frame: RGB ndarray（HxWx3）或路径字符串

        Returns:
            提取的文字文本 或 None（不可用/无文字/节流）
        """
        if not OCR_ENABLED or self._pytesseract is None:
            return None
        try:
            now = time.time()
            if now - self._last_ocr_at < OCR_MIN_INTERVAL_S:
                return None  # 节流（tesseract 推理开销大）
            img = self._to_image(frame)
            if img is None:
                return None
            text = self._pytesseract.image_to_string(
                img, lang=self._lang)
            cleaned = self._clean_text(text)
            if not cleaned:
                return None
            self._last_ocr_at = now
            self._ocr_count += 1
            return cleaned[:OCR_MAX_TEXT]
        except Exception as e:  # noqa: BLE001 — L8 降级
            logger.debug("OCR 失败(降级): %s", str(e)[:80])
            return None

    @staticmethod
    def _to_image(frame: Any):
        """帧 → PIL Image（RGB）"""
        try:
            from PIL import Image
            if isinstance(frame, str):
                return Image.open(frame)
            arr = np.asarray(frame)
            if arr.ndim == 3 and arr.shape[2] == 3:
                return Image.fromarray(arr.astype(np.uint8))
            if arr.ndim == 2:
                return Image.fromarray(arr.astype(np.uint8), mode="L")
            return None
        except Exception as e:
            logger.warning("_to_image 执行失败: %s", e)
            return None

    @staticmethod
    def _clean_text(text: str) -> Optional[str]:
        """清洗 OCR 输出：去空白行/控制字符/空白"""
        if not text:
            return None
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        cleaned = "\n".join(lines).strip()
        if not cleaned:
            return None
        # 过滤纯符号/噪声行（OCR 误识别）
        import re
        useful = [ln for ln in lines
                  if re.search(r"[\u4e00-\u9fffA-Za-z0-9]", ln)]
        return "\n".join(useful).strip() or None

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "OcrChannel (Phase 8-耦合-HUD-OCR)",
            "activation": self._activation,
            "ocr_count": self._ocr_count,
            "min_interval_s": OCR_MIN_INTERVAL_S,
        }


__all__ = ["OcrChannel", "OCR_ENABLED"]
