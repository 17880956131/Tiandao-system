"""
SystemHUD — 终端实时启动仪表盘
================================

灵感来自 Claude HUD (github.com/jarrodwatts/claude-hud)，为天道系统启动过程
提供终端底部实时状态面板。

特性：
  - 零外部依赖（仅 ANSI 转义码 + threading）
  - 启动进度条（Phase1/Phase2/深度分组）
  - 模型架构状态
  - 系统就绪标志位
  - 耗时统计

用法：
  hud = SystemHUD()
  hud.start()
  # ... 系统初始化 ...
  hud.update_phase("Phase1", {"硬件扫描": "done", "模块发现": "done"})
  hud.progress("depth_0", 45, 62, "基础设施层")
  hud.stop()
"""

from __future__ import annotations
from common.L1_0_definitions.types.desktop.hud_types import HudLine
from common.L3_0_base import BaseModule

import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


class SystemHUD(BaseModule):
    """终端实时启动仪表盘

    基于 CSI 转义码，在 Windows Terminal / PowerShell / macOS Terminal 中
    将多行状态面板实时刷新在终端顶部。
    """

    def __init__(self, enabled: bool = True):
        self._enabled = enabled and sys.stdout.isatty()
        self._lines: List[HudLine] = []
        self._lock = threading.Lock()
        self._t0 = time.time()
        self._running = False
        self._refresh_thread: Optional[threading.Thread] = None
        self._dirty = True

        # 状态数据
        self.phase = "启动中"
        self.graph = "TiandaoSystem v4.1"
        self.elapsed_str = "0.0s"
        self.progress_groups: Dict[str, Dict] = {}
        self.model_layers = 0
        self.model_modules = 0
        self.is_ready = False
        self.is_fully_ready = False
        self.events: List[str] = []

        # 颜色 (ANSI)
        self.C_RESET = "\033[0m"
        self.C_BOLD = "\033[1m"
        self.C_DIM = "\033[2m"
        self.C_GREEN = "\033[32m"
        self.C_YELLOW = "\033[33m"
        self.C_RED = "\033[31m"
        self.C_CYAN = "\033[36m"
        self.C_MAGENTA = "\033[35m"
        self.C_BLUE = "\033[34m"
        self.C_WHITE = "\033[37m"

    # ── 公开 API ──

    def start(self):
        if not self._enabled:
            return
        self._running = True
        self._t0 = time.time()
        sys.stdout.write("\033[?25l")  # 隐藏光标
        self._render()

    def stop(self):
        if not self._enabled:
            return
        self._running = False
        if self._refresh_thread:
            self._refresh_thread.join(timeout=1.0)
        self._render_final()
        sys.stdout.write("\033[?25h")  # 恢复光标
        sys.stdout.write("\n")
        sys.stdout.flush()

    def update_phase(self, phase: str, graph: str = ""):
        with self._lock:
            self.phase = phase
            if graph:
                self.graph = graph
            self._dirty = True

    def progress(self, group: str, done: int, total: int, label: str = ""):
        with self._lock:
            self.progress_groups[group] = {
                "done": done, "total": total, "label": label
            }
            self._dirty = True

    def set_model(self, layers: int, modules: int):
        with self._lock:
            self.model_layers = layers
            self.model_modules = modules
            self._dirty = True

    def set_ready(self, ready: bool, fully_ready: bool = False):
        with self._lock:
            self.is_ready = ready
            self.is_fully_ready = fully_ready
            self._dirty = True

    def event(self, text: str):
        with self._lock:
            line = f"[{self._elapsed_str()}] {text}"
            self.events.insert(0, line)
            self.events = self.events[:3]
            self._dirty = True

    def refresh(self):
        if self._enabled and self._dirty:
            self._render()

    def join(self, timeout: float = None):
        if self._refresh_thread:
            self._refresh_thread.join(timeout=timeout)

    # ── 渲染核心 ──

    def _elapsed_str(self) -> str:
        elapsed = time.time() - self._t0
        if elapsed < 60:
            return f"{elapsed:.1f}s"
        m = int(elapsed // 60)
        s = elapsed % 60
        return f"{m}m{s:.0f}s"

    def _bar(self, done: int, total: int, width: int = 20) -> str:
        if total == 0:
            return self.C_DIM + "─" * width + self.C_RESET
        ratio = min(done / total, 1.0)
        filled = int(ratio * width)
        if ratio < 0.5:
            c = self.C_RED
        elif ratio < 0.8:
            c = self.C_YELLOW
        else:
            c = self.C_GREEN
        return c + "█" * filled + self.C_DIM + "░" * (width - filled) + self.C_RESET

    def _status_icon(self, done: int, total: int) -> str:
        if total == 0:
            return "⏳"
        if done >= total:
            return self.C_GREEN + "✅" + self.C_RESET
        return self.C_YELLOW + "⚡" + self.C_RESET

    def _build_lines(self) -> List[HudLine]:
        elapsed = self._elapsed_str()
        lines: List[HudLine] = []

        # Line 1: 系统标识 + 阶段 + 耗时
        phase_color = self.C_CYAN if self.is_fully_ready else self.C_YELLOW
        ready_mark = ""
        if self.is_fully_ready:
            ready_mark = f" {self.C_GREEN}✓{self.C_RESET}"
        elif self.is_ready:
            ready_mark = f" {self.C_YELLOW}◐{self.C_RESET}"

        l1 = (
            f"{self.C_BOLD}{self.C_MAGENTA}天道{self.C_RESET}"
            f" {self.C_DIM}v4.1{self.C_RESET}"
            f" {self.C_DIM}│{self.C_RESET}"
            f" {phase_color}{self.phase}{self.C_RESET}{ready_mark}"
            f" {self.C_DIM}│{self.C_RESET}"
            f" {self.C_DIM}⏱{elapsed}{self.C_RESET}"
        )
        lines.append(HudLine(text=l1))

        # Line 2: 模块初始化进度
        progs = self.progress_groups
        if progs:
            parts = []
            for grp, info in sorted(progs.items()):
                d, t = info["done"], info["total"]
                icon = self._status_icon(d, t)
                bar = self._bar(d, t, width=10)
                parts.append(f"{icon} {info['label']}:{bar} {d}/{t}")
            l2 = f"  {self.C_DIM}│{self.C_RESET} ".join(parts)
            lines.append(HudLine(text=l2))

        # Line 3: 模型架构
        if self.model_layers > 0:
            l3 = (
                f"  {self.C_GREEN}🧠{self.C_RESET} "
                f"{self.C_BOLD}模型架构{self.C_RESET}: "
                f"{self.model_layers}层 {self.model_modules}模块"
            )
            lines.append(HudLine(text=l3))

        # Line 4: 状态位
        is_r = f"{self.C_GREEN}✓{self.C_RESET}" if self.is_ready else f"{self.C_DIM}⋯{self.C_RESET}"
        is_fr = f"{self.C_GREEN}✓{self.C_RESET}" if self.is_fully_ready else f"{self.C_DIM}⋯{self.C_RESET}"
        l4 = (
            f"  is_ready={is_r}"
            f"  is_fully_ready={is_fr}"
        )
        lines.append(HudLine(text=l4))

        # Line 5-7: 最近事件
        for evt in self.events[:2]:
            lines.append(HudLine(text=f"  {self.C_DIM}{evt}{self.C_RESET}"))

        return lines

    def _render(self):
        """渲染到终端"""
        lines = self._build_lines()

        # 先清旧行 (向上滚动 + 清除)
        n_old = len(self._lines)
        out: List[str] = []

        if n_old > 0:
            out.append(f"\033[{n_old}A")  # 光标上移 n 行
            out.append("\033[J")  # 清除到屏幕底部

        for line in lines:
            out.append(f"\033[2K")  # 清除当前行
            out.append(line.text)
            out.append("\n")

        sys.stdout.write("".join(out))
        sys.stdout.flush()
        self._lines = lines
        self._dirty = False

    def _render_final(self):
        """最后一次渲染（不保留 HUD 行）"""
        n_old = len(self._lines)
        out: List[str] = []
        if n_old > 0:
            out.append(f"\033[{n_old}A")
            out.append("\033[J")
        sys.stdout.write("".join(out))
        sys.stdout.flush()

TiandaoHUD = SystemHUD  # [品牌兼容] 旧名别名，指向同一类（新代码请用 SystemHUD）
