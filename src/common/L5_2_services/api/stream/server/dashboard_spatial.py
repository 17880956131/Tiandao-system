# -*- coding: utf-8 -*-
from __future__ import annotations
r"""dashboard_spatial — 空间模型层（P563 P0）

数字人具身操作的基础：把"像素画面"升级为"结构化世界"。

感知源（P563 §1.2）：桌面 3D 环境的场景 + 虚拟桌面内内容（结构化元素清单），
非摄像头像素视觉——比像素识别更可靠、可查询、可碰撞。

端点：
  /api/spatial/model — 屏幕内容结构化元素清单 [{text, x, y, w, h, type, conf}]

[2026-10-07 P563] 本期落地 P0 空间模型层：全分辨率截屏（现实场景=用户桌面；
虚拟桌面激活后的画面适配留 P1）→ OCR（Tesseract-OCR + pytesseract，本机已装，
不新增依赖）→ 元素清单。数字人空间层/碰撞层为 P1/P2 规划。
"""
import time
import threading
import logging

from flask import jsonify

from common.L4_0_engines.api.core_modules.stream_server_core import app
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT

logger = logging.getLogger("dashboard.spatial")

_OCR_LOCK = threading.RLock()  # OCR 串行化（Tesseract 非线程安全）


def _grab_full_screen() -> object:
    """全分辨率截屏（空间模型层 OCR 源）

    [P563 P4] 虚拟桌面激活后：OCR 源 = 虚拟桌面画面（数字人工作的空间，
    模型联网操作的载体）；未激活：现实场景用户桌面。复用 P562 分场景取画面逻辑。
    """
    try:
        # 虚拟桌面优先（联网场景：模型在虚拟桌面操作，不影响用户桌面）
        from common.L5_2_services.api.stream.server.dashboard_screen import _grab_virtual_desktop
        img = _grab_virtual_desktop()
        if img is not None:
            return img
    except Exception as e:
        logger.debug("_grab_full_screen 操作失败: %s", e)
    try:
        # [P502-v10f] 走 L2 capture_screen（共享 SCREEN_CAPTURE_LOCK）——
        # 原直调 ImageGrab 与 snapshot/感知循环/视觉 worker 并发 → 0xc0000374。
        from common.L2_0_tools.vision.io import capture_screen
        frame = capture_screen()
        if frame is not None:
            from PIL import Image
            return Image.fromarray(frame.astype("uint8")).convert("RGB")
    except Exception as e:
        logger.debug("_grab_full_screen 操作失败: %s", e)
    return None


@app.route('/api/spatial/screen')
def spatial_screen_api():
    """[P563 P3] 空间画面（JPEG）——虚拟桌面优先，未激活回退用户桌面。

    前端合成呈现：此画面作为背景，元素框 + 数字人叠加其上（合成层）。
    """
    try:
        img = _grab_full_screen()
        if img is None:
            return jsonify({"status": "error", "error": "取画面失败"}), 500
        import io, base64
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=82)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return jsonify({"status": "ok", "data": {
            "mime": "image/jpeg", "base64": b64,
            "width": img.width, "height": img.height,
            "source": "virtual_desktop" if _vd_active() else "screen",
        }})
    except Exception as e:  # noqa: BLE001
        logger.warning("[spatial/screen] 异常: %s", e)
        return jsonify({"status": "error", "error": str(e)[:200]}), 500


def _vd_active() -> bool:
    """虚拟桌面是否激活（P562 state.json 标记；兼容新旧两格式：
    旧模块 visual.virtual_screen 写 {"started":true}，新模块写 {"state":"started"}）"""
    try:
        import json
        from pathlib import Path
        p = Path(PROJECT_ROOT) / "data" / "virtual_desktop" / "state.json"
        if p.exists():
            j = json.loads(p.read_text(encoding="utf-8"))
            return (j.get("state") == "started") or bool(j.get("started"))
    except Exception as e:
        logger.debug("_vd_active 操作失败: %s", e)
    return False


def _infer_type(txt: str) -> str:
    """元素类型推断（简单规则）：链接/按钮/文本"""
    t = (txt or "").lower()
    if "://" in t or t.startswith("www."):
        return "link"
    if len(txt) <= 6:
        return "button_label"
    return "text"


def _ocr_elements(img) -> list:
    """OCR 识别 → 元素清单 [{text, x, y, w, h, type, conf}]"""
    import pytesseract
    from pytesseract import Output
    try:
        data = pytesseract.image_to_data(
            img, lang="chi_sim+eng", output_type=Output.DICT)
    except Exception:  # noqa: BLE001 — chi_sim 未装 → 纯英文
        try:
            data = pytesseract.image_to_data(
                img, lang="eng", output_type=Output.DICT)
        except Exception as e:  # noqa: BLE001
            logger.warning("[spatial] OCR 失败: %s", e)
            return []
    elements = []
    n = len(data.get("text", []))
    for i in range(n):
        txt = (data["text"][i] or "").strip()
        if not txt:
            continue
        conf_s = str(data["conf"][i])
        try:
            conf = float(conf_s) if conf_s.lstrip("-").isdigit() else 0.0
        except Exception:  # noqa: BLE001
            conf = 0.0
        if conf < 40:  # 低置信度元素丢弃（如实：不编造识别不到的内容）
            continue
        elements.append({
            "text": txt,
            "x": int(data["left"][i]),
            "y": int(data["top"][i]),
            "w": int(data["width"][i]),
            "h": int(data["height"][i]),
            "type": _infer_type(txt),
            "conf": round(conf),
        })
    return elements


@app.route('/api/spatial/model')
def spatial_model_api():
    """[P563 P0] 空间模型层 — 屏幕内容结构化元素清单

    数字人具身操作的感知源：把像素画面变成可查询/可碰撞的结构化世界。
    现实场景=用户桌面全分辨率截屏（虚拟桌面画面适配留 P1）。
    """
    with _OCR_LOCK:
        try:
            t0 = time.time()
            img = _grab_full_screen()
            if img is None:
                return jsonify({"status": "error", "error": "截屏失败"}), 500
            elements = _ocr_elements(img)
            stats = {
                "total": len(elements),
                "types": {},
                "width": img.width,
                "height": img.height,
            }
            for e in elements:
                stats["types"][e["type"]] = stats["types"].get(e["type"], 0) + 1
            return jsonify({"status": "ok", "data": {
                "source": "virtual_desktop" if _vd_active() else "screen",
                "elements": elements[:60],
                "stats": stats,
                "elapsed_ms": int((time.time() - t0) * 1000),
                "updated_at": time.strftime("%H:%M:%S"),
            }})
        except Exception as e:  # noqa: BLE001
            logger.warning("[spatial/model] 异常: %s", e)
            return jsonify({"status": "error", "error": str(e)[:200]}), 500


# ═══════════════════════════════════════════════════════════════
# [P563 P1+P2] 数字人空间层 + 交互碰撞层（隐藏反馈链路）
# ═══════════════════════════════════════════════════════════════
# 数字人"在"空间里的状态：位置/目标/姿态；空间事件流（隐藏反馈）：
# move_start → arrive → collide(元素) → click/act。与直接操作后端的
# 语义反馈（点击成功/数据变化）本质不同——这里是空间交互反馈。

_avatar_state = {
    "x": 80, "y": 80,               # 当前位置（初始左上）
    "target": None,                  # 目标元素 {text, x, y}
    "moving": False,
    "pose": "idle",                  # idle / walking / clicking / typing
    "action": None,
}
_avatar_events = []                  # 最近空间事件（隐藏反馈链路）
_AVATAR_EVENT_MAX = 20


def _avatar_event(ev: str, detail: str, extra: dict = None) -> None:
    """记录一条数字人空间事件（环形缓冲最近 20 条）"""
    _rec = {"t": time.strftime("%H:%M:%S"), "event": ev, "detail": detail}
    if extra:
        _rec.update(extra)
    _avatar_events.append(_rec)
    if len(_avatar_events) > _AVATAR_EVENT_MAX:
        _avatar_events.pop(0)


@app.route('/api/spatial/avatar')
def spatial_avatar_api():
    """[P563 P1] 数字人空间状态 — 位置/目标/姿态 + 最近空间事件（隐藏反馈）"""
    return jsonify({"status": "ok", "data": {
        "avatar": dict(_avatar_state),
        "events": list(_avatar_events[-12:]),
    }})


@app.route('/api/spatial/act', methods=["POST"])
def spatial_act_api():
    """[P563 P2] 数字人具身操作 — 移动到目标元素 → 碰撞 → 操作

    输入：{text: "目标元素文本"} 或 {x, y}（元素中心坐标）
    过程（隐藏反馈链路）：move_start → arrive → collide(元素) → click
    说明：当前只做"空间到达+碰撞+操作意图"的事件闭环（不真实点击用户桌面，
    避免误操作真实环境）；虚拟桌面激活后接入真实点击（P4）。
    """
    try:
        from flask import request
        req = request.get_json(silent=True) or {}
        text = (req.get("text") or "").strip()
        tx, ty = req.get("x"), req.get("y")
        # ① 找目标元素（文本匹配 → 坐标直接指定）
        target = None
        if text:
            img = _grab_full_screen()
            if img is not None:
                els = _ocr_elements(img)
                for e in els:
                    if e["text"] == text or text in e["text"]:
                        target = e
                        break
        if target is None and tx is not None and ty is not None:
            target = {"text": text or "坐标目标", "x": int(tx), "y": int(ty),
                      "w": 20, "h": 20, "type": "manual", "conf": 100}
        if target is None:
            return jsonify({"status": "error", "error": "未找到目标元素（屏幕内容或坐标）"}), 404
        cx = target["x"] + target.get("w", 0) // 2
        cy = target["y"] + target.get("h", 0) // 2
        # ② 空间事件链（隐藏反馈）：move_start → arrive → collide → click
        _avatar_event("move_start", "走向目标", {
            "from": (int(_avatar_state["x"]), int(_avatar_state["y"])),
            "to": (cx, cy), "element": target["text"][:20]})
        _avatar_state["moving"] = True
        _avatar_state["pose"] = "walking"
        _avatar_state["target"] = {"text": target["text"][:30],
                                   "x": cx, "y": cy}
        time.sleep(0.4)  # 模拟移动耗时（空间感）
        _avatar_state["x"] = cx
        _avatar_state["y"] = cy
        _avatar_state["moving"] = False
        _avatar_event("arrive", "到达目标", {"element": target["text"][:20],
                                             "pos": (cx, cy)})
        _avatar_event("collide", "与元素碰撞", {"element": target["text"][:20],
                                                "type": target.get("type", "")})
        _avatar_state["pose"] = "clicking"
        time.sleep(0.2)
        _avatar_event("click", "执行操作", {"element": target["text"][:20],
                                             "intent": "act"})
        _avatar_state["pose"] = "idle"
        _avatar_state["action"] = "click:" + target["text"][:20]
        return jsonify({"status": "ok", "data": {
            "target": {"text": target["text"][:30], "x": cx, "y": cy,
                       "type": target.get("type", "")},
            "avatar": dict(_avatar_state),
            "events": list(_avatar_events[-6:]),
        }})
    except Exception as e:  # noqa: BLE001
        logger.warning("[spatial/act] 异常: %s", e)
        return jsonify({"status": "error", "error": str(e)[:200]}), 500
