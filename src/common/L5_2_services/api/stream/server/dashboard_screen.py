# -*- coding: utf-8 -*-
from __future__ import annotations
r"""dashboard_screen — 虚拟屏·模型第一视角快照路由（P512 拆分）

从 dashboard.py 提取（P168 模式：子模块 import app 直接注册路由，
dashboard.py import 本模块装载）。功能域：/api/screen/snapshot
——模型通过虚拟屏"看到"的画面 + 感知状态可视化。

模型第一视角 = 认知视角（用户定义）：
① 原始画面通道（raw：屏幕截屏/摄像头真实输入帧）
② 模型认知呈现层（识别/理解结果叠加：视觉感知方向处理的可视化）

[2026-10-07 方案B] 计划任务 TiandaoSystemService 为 Interactive 登录类型
（服务进程持有桌面句柄）→ 屏幕截屏复活为原始画面通道；
YOLO 识别结果（dashboard.py 视觉 worker）叠加到画面顶部（模型视角）。

回退链：屏幕截屏（ImageGrab→subprocess 兜底）→ 感知状态合成画面（零依赖必成功）。
"""
import threading
import time

from flask import jsonify

from common.L4_0_engines.api.core_modules.stream_server_core import app


import logging
_logger = logging.getLogger(__name__)
def _ensure_vision_worker():
    """确保 dashboard.py 视觉感知后台循环常驻（原仅 vision/perception API 首次调用启动）"""
    try:
        from common.L5_2_services.api.stream.server import dashboard as _dash
        if not getattr(_dash, "_vision_worker_started", False):
            _dash._vision_worker_started = True
            threading.Thread(
                target=_dash._vision_worker, daemon=True).start()
    except Exception as e:
        _logger.debug("_ensure_vision_worker 操作失败: %s", e)


def _read_vision_state() -> dict:
    """读 dashboard.py 视觉 worker 最近状态（延迟 import 避免循环导入）"""
    try:
        from common.L5_2_services.api.stream.server import dashboard as _dash
        with _dash._vision_lock:
            return dict(getattr(_dash, "_vision_state", {}))
    except Exception:  # noqa: BLE001
        return {}


def _grab_screen() -> object:
    """屏幕截屏：ImageGrab 直接（交互会话桌面句柄）→ subprocess 独立进程兜底"""
    try:
        from PIL import ImageGrab
        im = ImageGrab.grab()
        if im is not None:
            return im.convert("RGB").resize((320, 240))
    except Exception as e:
        _logger.debug("_grab_screen 操作失败: %s", e)
    try:
        import subprocess as _sp
        import sys as _sys
        import io as _io
        _code = (
            "from PIL import ImageGrab,Image;"
            "sh=ImageGrab.grab().resize((320,240),Image.LANCZOS);"
            "b=io.BytesIO();"
            "sh.save(b,format='PNG');"
            "import sys;"
            "sys.stdout.buffer.write(b.getvalue())"
        )
        _r = _sp.run([_sys.executable, "-c", _code],
                     capture_output=True, timeout=20)
        if _r.returncode == 0 and _r.stdout:
            from PIL import Image
            return Image.open(_io.BytesIO(_r.stdout)).convert("RGB")
    except Exception as e:
        _logger.debug("_grab_screen 操作失败: %s", e)
    return None


def _paint_synthetic(now: str) -> object:
    """感知状态合成画面（零桌面/零硬件依赖必成功兜底）"""
    from PIL import Image, ImageDraw, ImageFont
    _font = _font_sm = None
    try:
        _font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
        _font_sm = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 12)
    except Exception as e:
        _logger.debug("_paint_synthetic 操作失败: %s", e)
    img = Image.new("RGB", (320, 240), (10, 14, 26))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 319, 239], outline=(40, 55, 90), width=1)
    d.text((10, 8), "模型第一视角 · 认知呈现", fill=(120, 200, 255), font=_font)
    d.text((10, 30), "源:合成  注入:✗  时间:%s" % now,
           fill=(170, 190, 220), font=_font_sm)
    d.text((10, 48), "识别: 等待视觉输入", fill=(170, 170, 170), font=_font_sm)
    try:
        from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import (
            UnifiedSensorPool,
        )
        _spA = UnifiedSensorPool.get_instance()
        _stA = _spA.get_statistics() if hasattr(_spA, "get_statistics") else {}
        _line = "推送:%s  消费:%s  丢弃:%s" % (
            _stA.get("pushed", "-"), _stA.get("consumed", "-"),
            _stA.get("dropped", "-"))
    except Exception:  # noqa: BLE001
        _line = "感知采样中..."
    d.text((10, 70), _line, fill=(140, 220, 160), font=_font_sm)
    d.rectangle([10, 210, 310, 228], outline=(60, 80, 120), width=1)
    d.text((16, 214), "感知-认知-表达 循环: 运行中",
           fill=(255, 200, 120), font=_font_sm)
    return img


@app.route('/api/screen/snapshot')
def screen_snapshot():
    """[积木] 模型第一视角快照 — 真实画面（屏幕/摄像头）+ 认知识别叠加

    方案B（2026-10-07）：计划任务 Interactive 登录 → 桌面句柄可用 → 屏幕截屏
    复活为原始画面通道；YOLO 识别结果叠加画面顶部（模型视角标注）。
    失败链：截屏 → 合成感知状态画面（必成功兜底）。
    """
    try:
        _ensure_vision_worker()
        import io as _ioA
        import base64 as _b64A
        from PIL import Image, ImageDraw, ImageFont
        _fontA = _fontA_sm = None
        try:
            _fontA = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
            _fontA_sm = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 12)
        except Exception as e:
            _logger.debug("screen_snapshot 操作失败: %s", e)
        _now = time.strftime("%H:%M:%S")
        # ① 原始画面通道：摄像头帧优先（与识别同源）→ 屏幕截屏 → 合成兜底
        _img, _source = None, "screen"
        try:
            from common.L5_2_services.api.stream.server import dashboard as _dash
            _cf, _src = _dash._get_camera_frame()
            if _cf is not None and _src == "camera":
                _img = Image.fromarray(_cf[:, :, ::-1]).resize((320, 240), Image.LANCZOS)
                _source = "camera"
        except Exception as e:
            _logger.debug("screen_snapshot 操作失败: %s", e)
        if _img is None:
            _img = _grab_screen()
            _source = "screen"
        if _img is None:
            _img = _paint_synthetic(_now)
            _source = "synthetic_state"
        # ② 模型认知叠加：YOLO 识别 + 语义理解（模型"看到/理解"了什么）
        _vs = _read_vision_state()
        _objs = _vs.get("objects", []) or []
        _und = _vs.get("understand", "")
        _d = ImageDraw.Draw(_img)
        _d.rectangle([0, 0, 319, 26], fill=(8, 12, 24))
        if _objs:
            from common.L5_2_services.api.stream.server.dashboard_vision import describe_objects
            _txt = "识别:" + describe_objects(_objs[:5])
            if _und:
                _txt += " | 理解:" + _und
        else:
            _txt = "识别: 等待视觉输入"
        _d.text((6, 5), "模型视角 " + _txt, fill=(255, 220, 120),
                font=_fontA_sm)
        _d.text((6, 232), "源:%s  %s" % (_source, _now),
                fill=(200, 210, 230), font=_fontA_sm)
        _bufA = _ioA.BytesIO()
        _img.save(_bufA, format="JPEG", quality=70)
        _b64A_img = _b64A.b64encode(_bufA.getvalue()).decode("ascii")
        # ③ 认知画布状态可视化（P502-v10i）：canvas_stats 读真实画布（不再硬编码 0）；
        #    画布空时写入系统状态文字（擦除左上区域后重画，避免累积），
        #    使虚拟屏首帧有真实内容，前端不再恒显"等待模型第一帧…"。
        _fill_ratio = 0.0
        _last_act = ""
        try:
            from common.L5_2_services.api.stream.server import dashboard as _dash
            _vs_canvas = _dash.STATE.get("virtual_screen")
            if _vs_canvas is not None:
                try:
                    _sum = _vs_canvas._canvas_summary()
                    _fill_ratio = float(_sum.get("fill_ratio", 0.0))
                    _last_act = str(_sum.get("last_action", ""))
                except Exception as e:
                    _logger.debug("screen_snapshot 操作失败: %s", e)
                if _fill_ratio < 0.005:
                    try:
                        _vs_canvas._erase_region({"x": 60, "y": 60, "radius": 130})
                        _vs_canvas._draw_text({"x": 30, "y": 30,
                                        "text": "Tiandao v1.2 | " + _now + " | src:" + _source,
                                        "color": [80, 220, 120], "size": 1.2})
                        _vs_canvas._draw_text({"x": 30, "y": 85,
                                        "text": "Cognitive canvas | model view",
                                        "color": [120, 170, 255], "size": 0.8})
                        _fill_ratio = float(_vs_canvas._canvas_summary().get("fill_ratio", 0.0))
                    except Exception as e:
                        _logger.debug("screen_snapshot 操作失败: %s", e)
        except Exception as e:
            _logger.debug("screen_snapshot 操作失败: %s", e)
        return jsonify({"status": "ok", "data": {
            "available": True, "image": _b64A_img,
            "canvas_stats": {"fill_ratio": round(_fill_ratio, 3), "last_action": _last_act},
            "source": _source,
            "width": 320, "height": 240,
            "updated_at": _now,
            "vision": {
                "source": _vs.get("source", "none"),
                "injected": _vs.get("injected", False),
                "objects": _objs[:5], "yolo_ready": _vs.get("yolo_ready", False),
            },
        }})
    except Exception as e:  # noqa: BLE001 — L8 降级
        return jsonify({"status": "error", "error": str(e)}), 500
