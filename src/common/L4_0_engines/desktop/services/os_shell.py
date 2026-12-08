import json
import os
import threading
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional
from common.L1_0_definitions.brand import get_logger

from common.L3_0_base import BaseModule
from common.L4_0_engines.desktop.services._types import (
    FileEvent, ShellCommand, TrayAction, TrayActionRecord)
from common.L4_0_engines.desktop.services._utils import (
    ALERT_COOLDOWN_SECONDS, MAX_MONITORED_FILES, WATCH_PATHS_DEFAULT,
    logger, OS_DATA_DIR)


class SystemTray(BaseModule):
    def __init__(self, title: str = "Tiandao AI OS",
                 on_quit: Optional[Callable[[], None]] = None,
                 on_show: Optional[Callable[[], None]] = None,
                 on_restart: Optional[Callable[[], None]] = None):
        self.title = title
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._on_quit = on_quit
        self._on_show = on_show
        self._on_restart = on_restart
        self._history = deque(maxlen=500)
        self._status_text: str = "Tiandao AI OS 运行中"
        self._lock = threading.RLock()

    def _icon_image(self) -> Any:
        icon_path = os.path.join(OS_DATA_DIR, "tray_icon.png")
        if os.path.exists(icon_path):
            return icon_path
        icon_file = os.path.join(OS_DATA_DIR, "tray_icon.png")
        if not os.path.exists(icon_file):
            return None
        return icon_file

    def _menu_builder(self, icon: Any, clicked_item: str):
        return (
            lambda _icon, item: getattr(self, '_on_menu_' + item, lambda: None)()
        )

    def _run_cli(self):
        self._running = True
        self._status_text = "Tiandao AI OS 运行中"
        while self._running:
            time.sleep(0.5)

    def handle_command(self, command_text: str) -> Dict[str, Any]:
        ch = command_text.lower().strip()
        with self._lock:
            if ch == 's' or ch == 'status':
                self._history.append(TrayActionRecord(TrayAction.STATUS))
                return {"action": "status", "status": self._status_text,
                        "history": len(self._history)}
            elif ch == 'r' or ch == 'restart':
                self._history.append(TrayActionRecord(TrayAction.RESTART))
                if self._on_restart:
                    self._on_restart()
                return {"action": "restart", "status": "restarting"}
            elif ch == 'c' or ch == 'console':
                self._history.append(TrayActionRecord(TrayAction.CONSOLE))
                if self._on_show:
                    self._on_show()
                return {"action": "console"}
            elif ch == 'q' or ch == 'quit':
                self._history.append(TrayActionRecord(TrayAction.QUIT))
                self.quit()
                return {"action": "quit", "status": "quitting"}
            else:
                return {"action": "unknown", "input": command_text}

    def start(self, use_gui: bool = True):
        if self._running:
            return
        try:
            if use_gui:
                import pystray
                from PIL import Image, ImageDraw

                img = Image.new("RGBA", (64, 64), (42, 47, 58, 0))
                draw = ImageDraw.Draw(img)
                draw.ellipse([8, 8, 56, 56], fill=(130, 76, 178))
                draw.ellipse([18, 18, 46, 46], fill=(42, 47, 58))
                draw.ellipse([24, 24, 40, 40], fill=(100, 200, 100))

                menu = pystray.Menu(
                    pystray.MenuItem("状态", self._on_tray_status, default=True),
                    pystray.MenuItem("打开控制台", self._on_tray_console),
                    pystray.Menu.SEPARATOR,
                    pystray.MenuItem("重启服务", self._on_tray_restart),
                    pystray.MenuItem("退出", self.quit),
                )
                self._icon = pystray.Icon(
                    self.title, img, self.title, menu)

                self._thread = threading.Thread(
                    target=self._icon.run, daemon=True)
                self._thread.start()
                self._running = True
                self._status_text = "Tiandao AI OS 运行中 (GUI)"
                return
        except ImportError as e:
            logger.debug("start 执行失败: %s", e)
        self._status_text = "Tiandao AI OS 运行中 (CLI)"
        self._thread = threading.Thread(
            target=self._run_cli, daemon=True)
        self._thread.start()
        self._running = True

    def _on_tray_status(self):
        with self._lock:
            self._history.append(TrayActionRecord(TrayAction.STATUS))
        logger.info("Tray: status")

    def _on_tray_console(self):
        with self._lock:
            self._history.append(TrayActionRecord(TrayAction.CONSOLE))
        if self._on_show:
            self._on_show()

    def _on_tray_restart(self):
        with self._lock:
            self._history.append(TrayActionRecord(TrayAction.RESTART))
        if self._on_restart:
            self._on_restart()

    def notify(self, title: str, message: str):
        # [P398] 走 OSAL.show_notification（跨平台，移除 powershell 直调）
        try:
            from common.L3_0_base.os_abstraction import get_os_adapter
            if not get_os_adapter().show_notification(title, message):
                logger.debug("notify: OSAL 不支持通知或失败")
        except Exception as e:
            logger.debug("notify 执行失败: %s", e)
            import traceback; import logging
            get_logger("os_shell").debug('skip: %s', traceback.format_exc()[-120:])
    def quit(self):
        with self._lock:
            self._running = False
            self._status_text = "Tiandao AI OS 已退出"
        if self._on_quit:
            self._on_quit()

    def is_running(self) -> bool:
        return self._running

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "status": self._status_text,
                "history_count": len(self._history),
            }


class ShellCommandParser(BaseModule):
    def __init__(self):
        self._commands: Dict[str, ShellCommand] = {}
        self._alias_map: Dict[str, str] = {}
        self._execution_history = deque(maxlen=2000)
        self._lock = threading.RLock()
        self._register_builtins()

    def _register_builtins(self):
        # [P398] 系统操作统一走 OSAL（移除 start/explorer/rundll32/powershell 直调）
        builtins = [
            ("open_browser", ["打开浏览器", "open browser", "上网", "浏览器"],
             lambda args: self._osal_open_url("https://www.google.com"),
             "打开默认浏览器", False),
            ("open_notepad", ["打开记事本", "记事本", "notepad", "写笔记"],
             lambda args: self._osal_launch("notepad"),
             "打开记事本", False),
            ("open_explorer", ["打开文件夹", "文件管理器", "open folder", "资源管理器"],
             lambda args: self._osal_launch(
                 "explorer", args.get("path", os.path.expanduser("~")) if args else os.path.expanduser("~")),
             "打开文件资源管理器", False),
            ("screenshot", ["截图", "截屏", "screenshot", "screen capture"],
             self._handle_screenshot,
             "截取当前屏幕", False),
            ("lock_screen", ["锁屏", "锁定", "lock", "lock screen"],
             lambda args: self._osal_lock_screen(),
             "锁屏", True),
            ("volume_up", ["音量增大", "加大音量", "volume up", "声音大点"],
             lambda args: self._osal_volume_delta(+10),
             "增大音量", False),
            ("volume_down", ["音量减小", "减小音量", "volume down", "声音小点"],
             lambda args: self._osal_volume_delta(-10),
             "减小音量", False),
            ("system_info", ["系统信息", "system info", "查看配置", "硬件信息"],
             self._handle_system_info,
             "查看系统信息", False),
            ("open_calc", ["计算器", "打开计算器", "calculator", "calc"],
             lambda args: self._osal_launch("calc"),
             "打开计算器", False),
            ("open_terminal", ["终端", "命令行", "terminal", "cmd", "控制台"],
             lambda args: self._osal_launch("terminal"),
             "打开命令行终端", False),
            ("sleep", ["休眠", "睡眠", "sleep mode", "待机"],
             lambda args: self._osal_sleep(),
             "使系统进入睡眠", True),
        ]
        for name, keywords, handler, desc, confirm in builtins:
            cmd = ShellCommand(
                name=name, keywords=keywords,
                handler=handler, description=desc,
                requires_confirm=confirm)
            self._commands[name] = cmd
            for kw in keywords:
                self._alias_map[kw.lower()] = name

    # ── [P398] OSAL 封装辅助（跨平台，移除 Windows 直调） ──

    def _get_osal(self):
        from common.L3_0_base.os_abstraction import get_os_adapter
        return get_os_adapter()

    def _osal_open_url(self, url: str) -> Dict[str, Any]:
        try:
            ok = self._get_osal().open_url(url)
            return {"success": ok, "output": "已打开浏览器" if ok else "打开浏览器失败",
                    "returncode": 0 if ok else -1}
        except Exception as e:
            return {"success": False, "output": str(e), "returncode": -1}

    def _osal_launch(self, app: str, path: Optional[str] = None) -> Dict[str, Any]:
        try:
            ok = self._get_osal().launch_app(app, path)
            return {"success": ok, "output": f"已启动 {app}" if ok else f"启动 {app} 失败",
                    "returncode": 0 if ok else -1}
        except Exception as e:
            return {"success": False, "output": str(e), "returncode": -1}

    def _osal_lock_screen(self) -> Dict[str, Any]:
        try:
            ok = self._get_osal().lock_screen()
            return {"success": ok, "output": "已锁屏" if ok else "锁屏失败",
                    "returncode": 0 if ok else -1}
        except Exception as e:
            return {"success": False, "output": str(e), "returncode": -1}

    def _osal_volume_delta(self, delta: int) -> Dict[str, Any]:
        try:
            osal = self._get_osal()
            cur = osal.get_volume()
            if cur is None:
                return {"success": False, "output": "无法获取当前音量", "returncode": -1}
            new = max(0, min(100, cur + delta))
            ok = osal.set_volume(new)
            return {"success": ok, "output": f"音量 {cur}% → {new}%" if ok else "设置音量失败",
                    "returncode": 0 if ok else -1}
        except Exception as e:
            return {"success": False, "output": str(e), "returncode": -1}

    def _osal_sleep(self) -> Dict[str, Any]:
        try:
            ok = self._get_osal().sleep_system()
            return {"success": ok, "output": "系统已进入睡眠" if ok else "睡眠失败",
                    "returncode": 0 if ok else -1}
        except Exception as e:
            return {"success": False, "output": str(e), "returncode": -1}

    def _handle_screenshot(self, args=None) -> Dict[str, Any]:
        try:
            import tkinter as tk
            import datetime
        except ImportError as e:
            logger.debug("_handle_screenshot 执行失败: %s", e)
            return {"success": False,
                     "output": "截图功能需要安装 tkinter (python -m pip install pillow)"}
        try:
            from PIL import ImageGrab
            root = tk.Tk()
            root.withdraw()
            root.update()
            root.after(300)
            img = ImageGrab.grab()
            filename = f"screenshot_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            save_path = os.path.join(os.path.expanduser("~\\Desktop"), filename)
            img.save(save_path)
            root.destroy()
            return {"success": True,
                     "output": f"截图已保存至: {save_path}", "path": save_path}
        except Exception as e:
            return {"success": False, "output": f"截图失败: {e}"}

    def _handle_system_info(self, args=None) -> Dict[str, Any]:
        info = {"platform": os.name, "cwd": os.getcwd()}
        try:
            import platform
            info["system"] = platform.system()
            info["release"] = platform.release()
            info["machine"] = platform.machine()
        except Exception as e:
            logger.debug("_handle_system_info 执行失败: %s", e)
            import traceback; import logging
            get_logger("os_shell").debug('skip: %s', traceback.format_exc()[-120:])
        try:
            if os.name == "nt":
                # [P515 修复] Windows ctypes 直读（去 psutil）
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                _st = _w32.mem_status()
                info["cpu_percent"] = 0.0
                info["memory_total_gb"] = round(_st[0] / (1024**3), 1) if _st else 0.0
                info["memory_used_gb"] = round((_st[0] - _st[1]) / (1024**3), 1) if _st else 0.0
                info["memory_percent"] = float(_st[2]) if _st else 0.0
            else:
                import psutil
                info["cpu_percent"] = psutil.cpu_percent(interval=1)
                mem = psutil.virtual_memory()
                info["memory_total_gb"] = round(mem.total / (1024**3), 1)
                info["memory_used_gb"] = round(mem.used / (1024**3), 1)
                info["memory_percent"] = mem.percent
        except ImportError as e:
            logger.debug("_handle_system_info 执行失败: %s", e)
            info["cpu_percent"] = "psutil not installed"
        return {"success": True, "output": json.dumps(info, ensure_ascii=False),
                 "data": info}

    def register(self, name: str, keywords: List[str],
                  handler: Callable[[Optional[Dict[str, Any]]], Dict[str, Any]],
                  description: str = "",
                  requires_confirm: bool = False) -> str:
        cmd = ShellCommand(
            name=name, keywords=keywords,
            handler=handler, description=description,
            requires_confirm=requires_confirm)
        with self._lock:
            self._commands[name] = cmd
            for kw in keywords:
                self._alias_map[kw.lower()] = name
        return name

    def parse_and_execute(self, text: str,
                           args: Optional[Dict[str, Any]] = None,
                           confirm_fn: Optional[Callable[[str], bool]] = None
                           ) -> Dict[str, Any]:
        text_lower = text.lower().strip()
        cmd_name = self._alias_map.get(text_lower)
        if cmd_name is None:
            for name, cmd in self._commands.items():
                for kw in cmd.keywords:
                    if kw in text_lower or text_lower in kw:
                        cmd_name = name
                        break
                if cmd_name:
                    break
        if cmd_name is None:
            return {"success": False,
                     "output": f"未识别命令: '{text}'.\n可用命令: {self.list_commands()}",
                     "available": self.list_commands()}
        cmd = self._commands[cmd_name]
        if cmd.requires_confirm:
            if confirm_fn and not confirm_fn(cmd_name):
                return {"success": False,
                         "output": f"命令 '{cmd_name}' 需要确认但被拒绝",
                         "need_confirm": True}
        try:
            result = cmd.handler(args)
        except Exception as e:
            result = {"success": False, "output": str(e)}
        entry = {
            "command": cmd_name,
            "text": text,
            "success": result.get("success", False),
            "timestamp": time.time(),
        }
        with self._lock:
            self._execution_history.append(entry)
        return {"success": result.get("success", False),
                 "output": result.get("output", ""),
                 "command": cmd_name,
                 "raw_result": result}

    def list_commands(self) -> List[str]:
        return [f"{c.name}: {c.description}" for c in self._commands.values()]

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            total = len(self._execution_history)
            succeed = sum(1 for e in self._execution_history if e["success"])
            return {
                "commands_registered": len(self._commands),
                "commands_executed": total,
                "success_rate": round(succeed / max(1, total), 3),
                "aliases": len(self._alias_map),
            }


class FileWatcher(BaseModule):
    def __init__(self, watch_paths: Optional[List[str]] = None,
                 max_monitored: int = MAX_MONITORED_FILES):
        self._watch_paths: List[str] = [
            p for p in (watch_paths or WATCH_PATHS_DEFAULT) if os.path.exists(p)]
        self._max_monitored = max_monitored
        self._events: List[FileEvent] = []
        self._alert_queue: List[FileEvent] = []
        self._alert_callbacks: List[Callable[[FileEvent], None]] = []
        self._last_alert_time: float = 0.0
        self._running: bool = False
        self._thread: Optional[threading.Thread] = None
        self._observer: Any = None
        self._lock = threading.RLock()

    def _on_file_event(self, event: Any):
        fe = FileEvent(
            path=event.src_path,
            event_type=event.event_type,
            is_directory=event.is_directory,
        )
        with self._lock:
            self._events.append(fe)
            if len(self._events) > self._max_monitored:
                self._events = self._events[-self._max_monitored:]

            alert_now = time.time() - self._last_alert_time > ALERT_COOLDOWN_SECONDS
            if alert_now and len(self._alert_callbacks) > 0:
                self._last_alert_time = time.time()
                self._alert_queue.append(fe)
                for cb in self._alert_callbacks:
                    try:
                        cb(fe)
                    except Exception as e:
                        logger.debug("_on_file_event 执行失败: %s", e)
                        import traceback; import logging
                        get_logger("os_shell").debug('skip: %s', traceback.format_exc()[-120:])
    def start(self, use_watchdog: bool = True):
        if self._running:
            return
        if use_watchdog:
            try:
                from watchdog.observers import Observer
                from watchdog.events import FileSystemEventHandler

                class Handler(FileSystemEventHandler):
                    def __init__(self, parent):
                        self.parent = parent

                    def on_created(self, event):
                        self.parent._on_file_event(event)

                    def on_modified(self, event):
                        self.parent._on_file_event(event)

                    def on_deleted(self, event):
                        self.parent._on_file_event(event)

                    def on_moved(self, event):
                        fe = FileEvent(
                            path=event.dest_path,
                            event_type="moved",
                            is_directory=event.is_directory,
                            old_path=event.src_path)
                        parent = self.parent
                        with parent._lock:
                            parent._events.append(fe)

                self._observer = Observer()
                for path in self._watch_paths:
                    if os.path.exists(path):
                        self._observer.schedule(
                            Handler(self), path, recursive=True)
                self._observer.start()
                self._running = True
                return
            except ImportError as e:
                logger.debug("start 执行失败: %s", e)
        self._running = True
        self._thread = threading.Thread(
            target=self._poll_mode, daemon=True)
        self._thread.start()

    def _poll_mode(self):
        baseline: Dict[str, float] = {}
        for wp in self._watch_paths:
            for root, _, files in os.walk(wp):
                for f in files:
                    fp = os.path.join(root, f)
                    try:
                        baseline[fp] = os.path.getmtime(fp)
                    except OSError as e:
                        logger.warning("_poll_mode 执行失败: %s", e)
        while self._running:
            time.sleep(2.0)
            current: Dict[str, float] = {}
            for wp in self._watch_paths:
                if not os.path.exists(wp):
                    continue
                for root, _, files in os.walk(wp):
                    for f in files:
                        fp = os.path.join(root, f)
                        try:
                            current[fp] = os.path.getmtime(fp)
                        except OSError as e:
                            logger.warning("_poll_mode 执行失败: %s", e)
            new_files = set(current.keys()) - set(baseline.keys())
            deleted_files = set(baseline.keys()) - set(current.keys())
            modified_files = {
                fp for fp in current
                if fp in baseline and current[fp] != baseline[fp]}
            for fp in new_files:
                fe = FileEvent(path=fp, event_type="created", is_directory=False)
                with self._lock:
                    self._events.append(fe)
            for fp in deleted_files:
                fe = FileEvent(path=fp, event_type="deleted", is_directory=False)
                with self._lock:
                    self._events.append(fe)
            for fp in modified_files:
                fe = FileEvent(path=fp, event_type="modified", is_directory=False)
                with self._lock:
                    self._events.append(fe)
            baseline = current
            if len(current) > self._max_monitored:
                break

    def add_alert_handler(self, callback: Callable[[FileEvent], None]):
        self._alert_callbacks.append(callback)

    def recent_events(self, n: int = 50) -> List[FileEvent]:
        with self._lock:
            return self._events[-n:]

    def stop(self):
        self._running = False
        if self._observer:
            self._observer.stop()
            self._observer.join()

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            event_counts: Dict[str, int] = {}
            for e in self._events[-1000:]:
                event_counts[e.event_type] = event_counts.get(e.event_type, 0) + 1
            return {
                "watch_paths": self._watch_paths,
                "total_events": len(self._events),
                "event_breakdown": event_counts,
                "alerts_sent": len(self._alert_queue),
                "running": self._running,
            }


class WholeBrainShell(BaseModule):
    def __init__(self):
        self.tray = SystemTray(
            on_quit=self._on_system_quit,
            on_show=self._on_show_console,
            on_restart=self._on_restart)
        self.parser = ShellCommandParser()
        self.watcher = FileWatcher()
        self._running = False
        self._config: Dict[str, Any] = {"auto_start": True, "watch_documents": True}
        self._load_config()

    def _load_config(self):
        path = os.path.join(OS_DATA_DIR, "shell_config.json")
        if os.path.exists(path):
            try:
                with open(path, "r") as f:
                    self._config.update(json.load(f))
            except Exception as e:
                logger.debug("_load_config 执行失败: %s", e)
                import traceback; import logging
                get_logger("os_shell").debug('skip: %s', traceback.format_exc()[-120:])
    def _save_config(self):
        path = os.path.join(OS_DATA_DIR, "shell_config.json")
        try:
            with open(path, "w") as f:
                json.dump(self._config, f, indent=2)
        except Exception as e:
            logger.warning("Failed to save shell config: %s", e)

    def _on_system_quit(self):
        self._running = False
        self.watcher.stop()

    def _on_show_console(self):
        pass

    def _on_restart(self):
        pass

    def start(self):
        if self._running:
            return
        self._running = True
        self.tray.start(use_gui=True)
        if self._config.get("watch_documents", True):
            self.watcher.start(use_watchdog=True)
        self.watcher.add_alert_handler(self._on_file_alert)
        logger.info("WholeBrainShell started")
        return self

    def _on_file_alert(self, event: FileEvent):
        try:
            self.tray.notify(
                "Tiandao AI OS",
                f"{event.event_type}: {os.path.basename(event.path)}")
        except Exception as e:
            logger.debug("_on_file_alert 执行失败: %s", e)
            import traceback; import logging
            get_logger("os_shell").debug('skip: %s', traceback.format_exc()[-120:])
    def execute(self, text: str,
                 args: Optional[Dict[str, Any]] = None,
                 confirm_fn: Optional[Callable[[str], bool]] = None
                 ) -> Dict[str, Any]:
        return self.parser.parse_and_execute(text, args=args, confirm_fn=confirm_fn)

    def stop(self):
        self._running = False
        self.watcher.stop()
        self.tray.quit()
        self._save_config()

    def get_stats(self) -> Dict[str, Any]:
        return {
            "tray": self.tray.get_stats(),
            "parser": self.parser.get_stats(),
            "watcher": self.watcher.get_stats(),
            "config": self._config,
        }

TiandaoShell = WholeBrainShell  # [品牌兼容] 旧名别名指向同一类（新代码请用 WholeBrainShell）
