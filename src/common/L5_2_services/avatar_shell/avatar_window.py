# -*- coding: utf-8 -*-
"""Avatar Shell 主窗口 — PyQt5 + PyOpenGL 渲染 VRM，实时驱动 morph target。

外观链：按 primitive 建批次，绑定内嵌 baseColor 纹理 + UV；固定管线环境光/方向光；
alpha MASK/BLEND 分支处理。控制器保留 demo / 轮询 / 快照既有行为。
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

# ── CRT first-load preload (reversible; no site-packages DLL touched) ───────
# Root cause [measured 2026-12-06]: PyQt5 bundles an old VS2019 MSVCP140 14.26
# under Qt5\bin. A same-name CRT is locked by whichever resolves first; when
# PyQt5 is imported before torch, torch c10.dll initializes against that old
# copy and fails WinError 1114 (DLL init failed); on other paths the same
# mismatch can escalate to a 0xc0000005 access violation (WER msvcp140!0x12ea0).
# Preload the System32 newer CRT (14.50) by absolute path before any PyQt5/torch
# native module, so the base runtime locks the backward-compatible new copy.
# Switch: TIANDAO_CRT_PRELOAD=0 disables this preload (rollback knob). Any load
# failure is a soft warning only and must never abort boot.
def _preload_system32_crt() -> None:
    if os.environ.get("TIANDAO_CRT_PRELOAD", "1") == "0":
        return
    import ctypes
    _sys32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
    for _name in (
        "vcruntime140.dll",
        "vcruntime140_1.dll",
        "msvcp140.dll",
        "msvcp140_atomic_wait.dll",
        "msvcp140_1.dll",
        "msvcp140_2.dll",
        "concrt140.dll",
    ):
        _path = os.path.join(_sys32, _name)
        if not os.path.exists(_path):
            continue
        try:
            ctypes.windll.LoadLibrary(_path)
        except OSError:
            import logging as _logging
            _logging.getLogger(__name__).warning("CRT preload soft-fail: %s", _name)


_preload_system32_crt()

import numpy as np

# 项目模块在此导入；注意：这些模块顶层并不 import torch，无法靠“先引项目模块”
# 抢占 CRT 首载——真正先加载 CRT 的是下方 PyQt5。CRT 首载锁定由上方预载保证。
from common.L4_0_engines.cognitive.avatar_self_params import SelfAvatarIdentity, avatar_self_enabled
from common.L5_2_services.avatar_shell.vrm_loader import VRMDataLoader
from common.L5_2_services.avatar_shell.param_mapper import ParamMapper

from PyQt5.QtWidgets import QApplication, QOpenGLWidget
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QSurfaceFormat, QColor

from OpenGL.GL import *
from OpenGL.GLU import gluPerspective


class AvatarGLWidget(QOpenGLWidget):
    """VRM 渲染组件 — 按批次绑定纹理/UV，受光渲染。"""

    def __init__(self, loader: VRMDataLoader, mapper: ParamMapper, config: Dict[str, Any], parent=None):
        super().__init__(parent)
        self.loader = loader
        self.mapper = mapper
        self.config = config
        self._batch_gl: List[Dict[str, Any]] = []
        self._tex_map: Dict[int, int] = {}
        self._base_face_pos: np.ndarray = np.zeros((0, 3), dtype=np.float32)
        self._current_weights: Dict[str, float] = {}
        self._material_color = (0.85, 0.7, 0.6)
        self._paint_times: List[float] = []
        self._paint_durations: List[float] = []
        self._last_paint_ms: float = 0.0
        self._solid_color: Optional[tuple] = None
        self._start_time = time.time()
        self._rot_y = 0.0
        self._ready = False
        render_cfg = config.get("render", {}) or {}
        self._textures_enabled = bool(render_cfg.get("textures", True))
        self._lighting_enabled = bool(render_cfg.get("lighting", True))
        win_cfg = config.get("window", {})
        self.camera_z = float(win_cfg.get("camera_z", -2.5))
        self.fov = float(win_cfg.get("fov_deg", 45.0))

    # ── GL 初始化 ──────────────────────────────────────────────────────

    def initializeGL(self) -> None:
        glClearColor(0.0, 0.0, 0.0, 0.0)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)

        self._base_face_pos = self.loader.face_pos.copy()

        # 上传内嵌纹理
        for tex_index, img in self.loader.texture_images.items():
            h, w = img.shape[0], img.shape[1]
            tid = glGenTextures(1)
            glBindTexture(GL_TEXTURE_2D, tid)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, img.tobytes())
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
            self._tex_map[tex_index] = tid

        # 每批次 GPU 缓冲
        for b in self.loader.batches:
            vbo_pos = glGenBuffers(1)
            glBindBuffer(GL_ARRAY_BUFFER, vbo_pos)
            glBufferData(GL_ARRAY_BUFFER, b["pos"].nbytes, b["pos"],
                         GL_DYNAMIC_DRAW if b["is_face"] else GL_STATIC_DRAW)
            vbo_nrm = glGenBuffers(1)
            glBindBuffer(GL_ARRAY_BUFFER, vbo_nrm)
            glBufferData(GL_ARRAY_BUFFER, b["nrm"].nbytes, b["nrm"], GL_STATIC_DRAW)
            vbo_uv = glGenBuffers(1)
            glBindBuffer(GL_ARRAY_BUFFER, vbo_uv)
            glBufferData(GL_ARRAY_BUFFER, b["uv"].nbytes, b["uv"], GL_STATIC_DRAW)
            ibo = glGenBuffers(1)
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo)
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, b["idx"].nbytes, b["idx"], GL_STATIC_DRAW)
            self._batch_gl.append({
                "vbo_pos": vbo_pos, "vbo_nrm": vbo_nrm, "vbo_uv": vbo_uv, "ibo": ibo,
                "idx_count": len(b["idx"]), "mat_index": b["mat_index"],
                "is_face": b["is_face"],
            })

        self._ready = True

    def resizeGL(self, w: int, h: int) -> None:
        glViewport(0, 0, w, h)

    # ── 绘制 ──────────────────────────────────────────────────────────

    def paintGL(self) -> None:
        if not self._ready:
            return
        t0 = time.perf_counter()
        self._paint_times.append(t0)
        if len(self._paint_times) > 600:
            self._paint_times.pop(0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        # Face morph 位置（所有 face 批次共享同一 POSITION）
        morphed = self.loader.get_morphed_positions(self._current_weights)
        blink_cfg = self.config.get("morph_mapping", {}).get("auto_blink", {})
        elapsed_ms = (time.time() - self._start_time) * 1000.0
        blink_w = self.mapper.to_blink_weight(elapsed_ms, blink_cfg)
        if blink_w > 0.0 and blink_cfg.get("morph"):
            mn = blink_cfg["morph"]
            if mn in self.loader.morph_deltas:
                morphed = morphed + self.loader.morph_deltas[mn] * blink_w

        # 上传 face 批次位置
        for bg, b in zip(self._batch_gl, self.loader.batches):
            if b["is_face"]:
                glBindBuffer(GL_ARRAY_BUFFER, bg["vbo_pos"])
                glBufferSubData(GL_ARRAY_BUFFER, 0, morphed.nbytes, morphed)

        # 矩阵
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(self.fov, self.width() / max(1, self.height()), 0.01, 100.0)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glTranslatef(0, 0, self.camera_z)
        glRotatef(self._rot_y, 0, 1, 0)

        # 光照：环境光 + 方向光
        if self._lighting_enabled:
            glEnable(GL_LIGHTING)
            glEnable(GL_LIGHT0)
            glLightModelfv(GL_LIGHT_MODEL_AMBIENT, [0.35, 0.35, 0.35, 1.0])
            glLightfv(GL_LIGHT0, GL_POSITION, [0.3, 0.8, 0.6, 0.0])
            glLightfv(GL_LIGHT0, GL_DIFFUSE, [0.9, 0.9, 0.9, 1.0])
            glLightfv(GL_LIGHT0, GL_AMBIENT, [0.2, 0.2, 0.2, 1.0])
            glMaterialfv(GL_FRONT, GL_DIFFUSE, [1.0, 1.0, 1.0, 1.0])
            glMaterialfv(GL_FRONT, GL_AMBIENT, [0.4, 0.4, 0.4, 1.0])
        else:
            glDisable(GL_LIGHTING)

        if self._textures_enabled:
            glEnable(GL_TEXTURE_2D)

        if self._solid_color is not None:
            glDisable(GL_LIGHTING)
            glDisable(GL_TEXTURE_2D)
            glColor3fv(self._solid_color)

        glEnableClientState(GL_VERTEX_ARRAY)
        glEnableClientState(GL_NORMAL_ARRAY)
        if self._textures_enabled:
            glEnableClientState(GL_TEXTURE_COORD_ARRAY)

        # 先画 MASK/OPAQUE，再画 BLEND
        ordered = sorted(self._batch_gl, key=lambda g: 0 if self.loader.materials[g["mat_index"]]["alpha_mode"] != "BLEND" else 1)
        for bg in ordered:
            mat = self.loader.materials[bg["mat_index"]]
            tex = self._tex_map.get(mat["texture_index"]) if self._textures_enabled else None
            if tex is not None:
                glBindTexture(GL_TEXTURE_2D, tex)
            else:
                glBindTexture(GL_TEXTURE_2D, 0)

            if mat["alpha_mode"] == "BLEND":
                glEnable(GL_BLEND)
            else:
                glDisable(GL_BLEND)

            glBindBuffer(GL_ARRAY_BUFFER, bg["vbo_nrm"])
            glNormalPointer(GL_FLOAT, 0, None)
            if self._textures_enabled:
                glBindBuffer(GL_ARRAY_BUFFER, bg["vbo_uv"])
                glTexCoordPointer(2, GL_FLOAT, 0, None)
            glBindBuffer(GL_ARRAY_BUFFER, bg["vbo_pos"])
            glVertexPointer(3, GL_FLOAT, 0, None)
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, bg["ibo"])
            glDrawElements(GL_TRIANGLES, bg["idx_count"], GL_UNSIGNED_INT, None)

        glDisableClientState(GL_VERTEX_ARRAY)
        glDisableClientState(GL_NORMAL_ARRAY)
        if self._textures_enabled:
            glDisableClientState(GL_TEXTURE_COORD_ARRAY)
        if self._textures_enabled:
            glDisable(GL_TEXTURE_2D)
        self._last_paint_ms = (time.perf_counter() - t0) * 1000.0
        self._paint_durations.append(self._last_paint_ms)
        if len(self._paint_durations) > 600:
            self._paint_durations.pop(0)

    # ── 对外接口 ───────────────────────────────────────────────────────

    def update_render_params(self, morph_weights: Dict[str, float], material_color: tuple) -> None:
        self._current_weights = morph_weights
        self._material_color = material_color
        self.update()

    def capture_screenshot(self, filepath: str) -> None:
        qimg = self.grabFramebuffer()
        qimg.save(filepath, "PNG")

    def fps_detail(self) -> Dict[str, Any]:
        ts, d = self._paint_times, self._paint_durations
        if len(ts) < 3:
            return {"frames": len(ts)}
        iv = np.diff(ts) * 1000.0
        return {
            "frames": len(ts),
            "fps": round((len(ts) - 1) / (ts[-1] - ts[0]), 2),
            "interval_ms": {
                "mean": round(float(iv.mean()), 3), "p50": round(float(np.percentile(iv, 50)), 3),
                "p95": round(float(np.percentile(iv, 95)), 3), "max": round(float(iv.max()), 3),
                "min": round(float(iv.min()), 3),
            },
            "paint_ms": {
                "mean": round(float(np.mean(d)), 3), "p95": round(float(np.percentile(d, 95)), 3),
                "max": round(float(np.max(d)), 3),
            },
        }

    def fps_stats(self) -> Dict[str, Any]:
        ts = self._paint_times
        if len(ts) < 2:
            return {"frames": len(ts), "fps": 0.0, "avg_frame_ms": 0.0, "span_s": 0.0,
                    "last_paint_ms": round(self._last_paint_ms, 3)}
        span = ts[-1] - ts[0]
        frames = len(ts) - 1
        return {
            "frames": len(ts),
            "fps": round(frames / span, 2) if span > 0 else 0.0,
            "avg_frame_ms": round(span / frames * 1000, 3) if frames > 0 else 0.0,
            "span_s": round(span, 3),
            "last_paint_ms": round(self._last_paint_ms, 3),
        }


class AvatarShellWindow:
    """Avatar Shell 主控制器 — 管理窗口、轮询、演示模式、证据采集。"""

    def __init__(self, config: Dict[str, Any], project_root: str):
        self.config = config
        self.project_root = project_root

        # 关闭帧交换同步（vsync），尝试解锁刷新率上限；须在 widget 创建前设默认格式
        fmt = QSurfaceFormat()
        fmt.setSwapInterval(0)
        QSurfaceFormat.setDefaultFormat(fmt)

        self.app = QApplication(sys.argv)

        vrm_rel = config.get("vrm_path", "client/web/assets/AvatarSample_A.vrm")
        vrm_abs = os.path.join(project_root, vrm_rel)
        self.loader = VRMDataLoader(vrm_abs)
        face_mesh = int(config.get("face_mesh_index", 0))
        face_prim = int(config.get("face_primitive_index", 0))
        render_cfg = config.get("render", {}) or {}
        self.loader.load(face_mesh, face_prim,
                         include_body=bool(render_cfg.get("include_body", False)),
                         include_hair=bool(render_cfg.get("include_hair", False)))

        self.mapper = ParamMapper(config)

        win_cfg = config.get("window", {})
        self.gl_widget = AvatarGLWidget(self.loader, self.mapper, config)

        if win_cfg.get("frameless", True):
            self.gl_widget.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        if win_cfg.get("translucent_background", True):
            self.gl_widget.setAttribute(Qt.WA_TranslucentBackground)
        if win_cfg.get("always_on_top", True):
            self.gl_widget.setWindowFlag(Qt.WindowStaysOnTopHint, True)

        w = int(win_cfg.get("width", 512))
        h = int(win_cfg.get("height", 512))
        x = int(win_cfg.get("x", 100))
        y = int(win_cfg.get("y", 100))
        self.gl_widget.resize(w, h)
        self.gl_widget.move(x, y)
        self.gl_widget.setWindowTitle("Avatar Shell")

        self.ident = SelfAvatarIdentity.get_instance()

        poll_ms = int(config.get("poll_interval_ms", 150))
        self.poll_timer = QTimer()
        self.poll_timer.timeout.connect(self._poll_params)
        self.poll_timer.start(poll_ms)

        render_fps = int(win_cfg.get("render_fps", 30)) if win_cfg else 30
        self._render_fires: List[float] = []
        self._render_last = 0.0
        self._render_min_gap = 1.0 / render_fps if render_fps > 0 else 1.0 / 30.0
        # 高频短间隔定时器 + 帧间隔节流：较长间隔 QTimer 在本会话会被调度合并/滞后
        # （33ms 定时仅 ~21fps），1ms 定时器可稳定触发，按目标帧间隔节流重绘。
        self.render_timer = QTimer()
        self.render_timer.setTimerType(Qt.PreciseTimer)
        self.render_timer.timeout.connect(self._render_tick)
        self.render_timer.start(1)

        self.demo_timer = QTimer()
        self.demo_step = 0
        self.demo_states = config.get("demo", {}).get("cognitive_states", [])
        self.evidence_capture = config.get("demo", {}).get("evidence_capture", [])
        self.evidence_dir = os.path.join(project_root, "docs", "validation", "evidence", "P1036")
        self._current_snap: Dict[str, Any] = {}

    def _render_tick(self) -> None:
        now = time.perf_counter()
        if now - self._render_last < self._render_min_gap:
            return
        self._render_last = now
        self._render_fires.append(now)
        if len(self._render_fires) > 600:
            self._render_fires.pop(0)
        self.gl_widget.update()

    def show(self) -> None:
        self.gl_widget.show()
        if self.config.get("demo", {}).get("enabled", True) and self.demo_states:
            self._schedule_demo_step()

    def _schedule_demo_step(self) -> None:
        if self.demo_step >= len(self.demo_states):
            return
        state = self.demo_states[self.demo_step]
        delay = int(state.get("delay_ms", 2000))
        self.demo_timer.singleShot(delay, lambda: self._apply_cognitive_state(state))

    def _apply_cognitive_state(self, state: Dict[str, Any]) -> None:
        cognitive = state.get("cognitive", {})
        label = state.get("label", f"step_{self.demo_step}")
        converge_steps = int(self.config.get("demo", {}).get("converge_steps", 30))
        for _ in range(converge_steps):
            self.ident.derive_params(cognitive)
        print(f"[Demo] Step {self.demo_step}: derive_params({cognitive}) x{converge_steps} -> '{label}'")
        for ev in self.evidence_capture:
            if ev.get("after_state") == label:
                self._capture_evidence(ev, label)
        self.demo_step += 1
        self._schedule_demo_step()

    def _capture_evidence(self, ev: Dict[str, Any], label: str) -> None:
        os.makedirs(self.evidence_dir, exist_ok=True)
        QTimer.singleShot(200, lambda: self._do_capture(ev, label))

    def _do_capture(self, ev: Dict[str, Any], label: str) -> None:
        self._poll_params()
        shot_name = ev.get("screenshot", f"evidence_{label}.png")
        shot_path = os.path.join(self.evidence_dir, shot_name)
        self.gl_widget.capture_screenshot(shot_path)
        snap_name = ev.get("snapshot_json", f"snapshot_{label}.json")
        snap_path = os.path.join(self.evidence_dir, snap_name)
        snap = self.ident.to_dict()
        with open(snap_path, "w", encoding="utf-8") as f:
            json.dump(snap, f, indent=2, ensure_ascii=False)
        print(f"[Evidence] Captured: {shot_path} + {snap_path}")

    def _poll_params(self) -> None:
        try:
            snap = self.ident.to_dict()
            self._current_snap = snap
            morph_weights = self.mapper.to_morph_weights(snap)
            material_color = self.mapper.to_material_color(snap)
            self.gl_widget.update_render_params(morph_weights, material_color)
        except Exception as e:
            print(f"[Poll] Warning: {e}")
            self.gl_widget.update_render_params({}, (0.7, 0.7, 0.7))

    def timer_detail(self) -> Dict[str, Any]:
        ts = self._render_fires
        if len(ts) < 3:
            return {"fires": len(ts)}
        iv = np.diff(ts) * 1000.0
        return {
            "fires": len(ts),
            "interval_ms": {
                "mean": round(float(iv.mean()), 3), "p50": round(float(np.percentile(iv, 50)), 3),
                "p95": round(float(np.percentile(iv, 95)), 3), "max": round(float(iv.max()), 3),
            },
        }

    def run(self) -> int:
        return self.app.exec_()
