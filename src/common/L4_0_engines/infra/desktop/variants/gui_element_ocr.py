# -*- coding: utf-8 -*-
"""
GUI 元素级 OCR 感知（variants 补丁区，2026-08-22）

- 现有 OCR（image_to_string）只能得到"文字"，无坐标
- 本补丁用 image_to_data 提取 word 级 bounding box（text + 坐标 + 置信度）
  → "文字元素 + 坐标"，可定位可点击（元素级 GUI 理解的文本子集，最近路径）
- 位置: variants/ 补丁区（对 infra/desktop ai_desktop 的感知增强，独立模块）
- 硬约束: L8（失败返回空/None，不崩溃）；补丁方法论（不改生产路径）
- generation: g1（首版）；status: active
"""
from __future__ import annotations
from typing import Dict, List, Any, Optional
import logging

logger = logging.getLogger("gui_element_ocr")

try:
    import pytesseract
    _HAS_OCR = True
except Exception as e:
    logger.warning("gui_element_ocr 执行失败: %s", e)
    _HAS_OCR = False
    pytesseract = None


def extract_gui_elements(
    image: Any,
    lang: str = "chi_sim+eng",
    min_conf: int = 40,
) -> List[Dict[str, Any]]:
    """从屏幕图像提取 GUI 文字元素（含坐标）。

    返回 [{text, x, y, w, h, conf}]；失败/不可用 → []（L8）。
    """
    if not _HAS_OCR:
        logger.debug("pytesseract 不可用，元素级 OCR 降级为空")
        return []
    try:
        data = pytesseract.image_to_data(
            image, lang=lang, output_type=pytesseract.Output.DICT)
        items: List[Dict[str, Any]] = []
        n = len(data.get("text", []))
        for i in range(n):
            text = (data["text"][i] or "").strip()
            if not text:
                continue
            conf_raw = data.get("conf", [0] * n)[i]
            try:
                conf_v = int(conf_raw)
            except (TypeError, ValueError) as e:
                logger.warning("extract_gui_elements 执行失败: %s", e)
                conf_v = 0
            if conf_v < min_conf:
                continue
            items.append({
                "text": text,
                "x": int(data["left"][i]),
                "y": int(data["top"][i]),
                "w": int(data["width"][i]),
                "h": int(data["height"][i]),
                "conf": conf_v,
            })
        return items
    except Exception as e:
        logger.debug("元素级 OCR 提取失败: %s", str(e)[:80])
        return []


def locate_text(
    image: Any,
    target: str,
    lang: str = "chi_sim+eng",
) -> Optional[Dict[str, Any]]:
    """定位目标文字在屏幕上的中心坐标（用于点击）。

    返回 {x, y, text}；未找到/不可用 → None（L8）。
    """
    target_l = (target or "").strip().lower()
    if not target_l:
        return None
    for el in extract_gui_elements(image, lang=lang):
        if target_l in el["text"].lower():
            return {
                "x": el["x"] + el["w"] // 2,
                "y": el["y"] + el["h"] // 2,
                "text": el["text"],
            }
    return None
