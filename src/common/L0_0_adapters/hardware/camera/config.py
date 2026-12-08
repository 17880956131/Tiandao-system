import logging
import os
import threading
from pathlib import Path

_logger = logging.getLogger(__name__)

_CAMERA_INDEX_CACHE = None
_CAMERA_OWNER = None

# [P483] 扩展合法摄像头访问方白名单 — 与 L5_0_core/camera/config.py 对齐（历史多路径摄像头访问收敛）
_ALLOWED_FILES = {"unified_hardware_pool.py", "device_manager.py", "hardware/camera.py",
                  "hardware_capabilities.py", "physical_data_trainer.py", "pool.py",
                  "camera_capture.py", "camera_integration.py", "screen_capture.py",
                  "demo.py", "generic.py"}

_stderr_lock = threading.Lock()
_stderr_suppress_depth = 0
_saved_stderr_fd = None
_devnull_fd = None

# [P502-v10i] 摄像头打开/扫描互斥锁：HardwarePool 动态扫描（试开+read+release）
# 与采集线程打开同一摄像头并发 → Windows DSHOW 摄像头独占冲突 → 0xC0000374
# （ntdll 堆损坏，11:55/11:59 两次装配期崩溃）。RLock 支持扫描内多次 open 重入。
_CAMERA_ACCESS_LOCK = threading.RLock()


def register_camera_owner(owner_name: str):
    global _CAMERA_OWNER
    _CAMERA_OWNER = owner_name


def get_camera_owner() -> str:
    return _CAMERA_OWNER


def _get_project_root() -> Path:
    """获取项目根目录（adapters/hardware → adapters → tiandao → src → 根目录）"""
    return Path(__file__).resolve().parents[4]


def read_camera_device_index() -> int:
    global _CAMERA_INDEX_CACHE
    if _CAMERA_INDEX_CACHE is not None:
        return _CAMERA_INDEX_CACHE

    try:
        import yaml
        root = _get_project_root()
        candidates = [
            str(root / "configs" / "device_manager.yaml"),
        ]
        for c in candidates:
            if not os.path.exists(c):
                continue
            with open(c, "r") as f:
                cfg = yaml.safe_load(f)
            devices = cfg.get("devices", {}) if cfg else {}
            for name, dev in devices.items():
                if dev.get("type") == "camera" and dev.get("status") not in ("disabled",):
                    idx = dev.get("device_index", 0)
                    _CAMERA_INDEX_CACHE = idx
                    return idx
    except Exception as e:
        _logger.debug("read_camera_device_index skip: %s", e)

    _CAMERA_INDEX_CACHE = 0
    return 0


def scan_camera_index(max_index: int = 5) -> int:
    """扫描可用摄像头索引（[P490 加固] 原实现 cv2.VideoCapture 循环枚举：
    摄像头索引不可用时内部 obsensor/ffmpeg DLL 加载失败会进程级崩溃
    0xc06d007f——Python 无法捕获。Windows 改为 PnP 预检：设备在即返回
    默认索引 0（不触发 DLL 加载）；非 Windows 用子进程试开隔离。）
    """
    import sys
    try:
        if sys.platform == "win32":
            import subprocess
            _cf = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # [P877] 弹窗治理：powershell 子进程不弹控制台窗
            r = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "Get-PnpDevice -Class Camera -Status OK | Measure-Object | Select -Expand Count"],
                capture_output=True, text=True, timeout=10, creationflags=_cf)
            n = int((r.stdout or "0").strip() or "0")
            return 0 if n > 0 else 0
        import subprocess
        probe = ("import cv2,sys;cap=cv2.VideoCapture(0);"
                 "sys.exit(0 if (cap is not None and cap.isOpened()) else 1)")
        r = subprocess.run([sys.executable, "-c", probe],
                           capture_output=True, timeout=15,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return 0 if r.returncode == 0 else 0
    except Exception:
        return 0


def _check_owner_guard():
    if _CAMERA_OWNER is None:
        return True
    import logging, traceback, os
    stack = traceback.extract_stack()
    caller = "?"
    this_file = os.path.abspath(__file__).replace("\\", "/")
    for frame in reversed(stack):
        filename = frame.filename.replace("\\", "/")
        # [修复 20261106] 原判断用 "camera_config.py" 字符串，但本文件实际路径为
        # hardware/camera/config.py，该字符串永不命中 → 自身帧被当成 caller，
        # 白名单必然不匹配，任何调用一律判违规（UnifiedHardwarePool 自己也被拦，
        # 导致 07:39:55 物理摄像头不可用→虚拟模式）。改为按绝对路径跳过自身帧。
        if os.path.abspath(frame.filename).replace("\\", "/") == this_file:
            continue
        # 白名单匹配修复：与 L5_0_core/camera/config.py 参考实现对齐——统一 endswith。
        # 原实现仅做 basename 等值 → 带斜杠条目（如 "hardware/camera.py"）永不命中。
        # endswith 对纯 basename 条目等价于 basename 匹配（无回归），对斜杠条目按路径后缀生效。
        for allowed in _ALLOWED_FILES:
            if filename.endswith(allowed):
                return True
        caller = f"{filename}:{frame.lineno} {frame.name}"
        break
    logging.getLogger("common.L5_0_core.camera.config").warning(
        "⚠️ 摄像头访问违规: %s 直接打开摄像头, 而 UnifiedHardwarePool(%s) 已注册为唯一持有者。"
        "请改为从 UnifiedSensorPool.subscribe('camera/rgb') 获取帧。",
        caller, _CAMERA_OWNER)
    return False


def open_camera_silently(idx: int = None, backend=None):
    import cv2, logging, traceback
    # [P502-v10i] 打开全程持锁（与 HardwarePool 动态扫描互斥——0xC0000374 治理）
    with _CAMERA_ACCESS_LOCK:
        if _check_owner_guard() is False:
            return None
        if idx is None:
            idx = read_camera_device_index()
            if idx == 0:
                idx = scan_camera_index()
        if backend is None:
            backend = cv2.CAP_DSHOW
        _suppress_cv_stderr()
        cap = cv2.VideoCapture(idx, backend)
        _restore_cv_stderr()
        return cap


def _suppress_cv_stderr():
    """线程安全的 stderr 抑制，支持重入，避免文件描述符泄漏。

    heap corruption 根因:
    - 旧实现每次打开新的 devnull 但从不关闭 (fd泄漏)
    - 全局变量 _saved_stderr_fd 无锁保护 (并发时 double-close)
    - io.StringIO() 无 fileno() 导致静默失败状态不一致
    """
    global _stderr_suppress_depth, _saved_stderr_fd, _devnull_fd
    with _stderr_lock:
        try:
            if _stderr_suppress_depth > 0:
                _stderr_suppress_depth += 1
                return
            _saved_stderr_fd = os.dup(2)
            if _devnull_fd is None:
                _devnull_fd = os.open(os.devnull, os.O_WRONLY)
            os.dup2(_devnull_fd, 2)
            _stderr_suppress_depth = 1
        except Exception as e:
            _logger.debug("_suppress_cv_stderr skip: %s", e)
            _saved_stderr_fd = None
            _stderr_suppress_depth = 0


def _restore_cv_stderr():
    """线程安全的 stderr 恢复，与 suppress 配对。"""
    global _stderr_suppress_depth, _saved_stderr_fd
    with _stderr_lock:
        try:
            if _stderr_suppress_depth <= 0:
                return
            _stderr_suppress_depth -= 1
            if _stderr_suppress_depth == 0 and _saved_stderr_fd is not None:
                os.dup2(_saved_stderr_fd, 2)
                os.close(_saved_stderr_fd)
                _saved_stderr_fd = None
        except Exception as e:
            _logger.debug("_restore_cv_stderr skip: %s", e)
            _saved_stderr_fd = None
            _stderr_suppress_depth = 0


def _close_devnull():
    """程序退出时清理 devnull 文件描述符。"""
    global _devnull_fd
    with _stderr_lock:
        if _devnull_fd is not None:
            try:
                os.close(_devnull_fd)
            except Exception as e:
                _logger.debug("_close_devnull 操作失败: %s", e)
            _devnull_fd = None


# ════════════════════════════════════════════════════════════════════
# [2026-11-11] 稳定硬件 ID 绑定（替代脆弱的 device_index 盲目扫描）
#
# 背景：OpenCV/DirectShow 的 index 是枚举顺序，USB 换口/重启/插拔都会漂移；
# 且 SetupAPI 枚举顺序与 DirectShow 顺序在本机实测相反（SetupAPI: XiaoMi=0；
# DirectShow: UGREEN=0），不能用 SetupAPI 序号当 OpenCV index。
# 方案：用 ffmpeg 解析 DirectShow 枚举（与 OpenCV CAP_DSHOW 同源、同顺序），
# 同时拿到友好名与 @device_pnp 符号链接（含 vid_pid/实例后缀），建立
# 「dshow index ↔ 稳定标识」映射，按配置 match 解析真实 index。
# ════════════════════════════════════════════════════════════════════

_DSHOW_ENUM_CACHE = None
_DSHOW_ENUM_LOCK = threading.RLock()


def _find_ffmpeg():
    """定位 ffmpeg 可执行文件（与 scripts/cam_connect.py 的 find_ffmpeg 同口径）。

    解析顺序：FFMPEG_BIN 环境变量 → PATH(which) → 用户 WinGet Links →
    ProgramFiles / SystemDrive 下的标准安装目录；不写死盘符与用户名。
    """
    import shutil
    env_bin = os.environ.get("FFMPEG_BIN")
    if env_bin and os.path.exists(env_bin):
        return env_bin
    p = shutil.which("ffmpeg")
    if p:
        return p
    home = os.path.expanduser("~")
    candidates = [
        os.path.join(home, r"AppData\Local\Microsoft\WinGet\Links\ffmpeg.exe"),
    ]
    program_files = os.environ.get("ProgramFiles")
    if program_files:
        candidates.append(os.path.join(program_files, "ffmpeg", "bin", "ffmpeg.exe"))
    system_drive = os.environ.get("SystemDrive", "")
    if system_drive:
        candidates.append(os.path.join(system_drive, "ffmpeg", "bin", "ffmpeg.exe"))
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def enumerate_dshow_cameras(force: bool = False):
    """枚举 DirectShow 视频输入设备，返回有序列表（index = OpenCV CAP_DSHOW 序号）。

    每项: {"index": int, "name": str, "vid_pid": "VID:PID",
           "instance_suffix": str, "path": str}
    枚举失败（无 ffmpeg / 调用异常）返回空列表，由调用方按 on_mismatch 处理。
    """
    global _DSHOW_ENUM_CACHE
    with _DSHOW_ENUM_LOCK:
        if _DSHOW_ENUM_CACHE is not None and not force:
            return _DSHOW_ENUM_CACHE

        import re
        import subprocess
        import sys

        result = []
        ff = _find_ffmpeg()
        if not ff:
            _logger.warning("ffmpeg 未找到，无法枚举 DirectShow 稳定标识，将退回 index 模式")
            _DSHOW_ENUM_CACHE = result
            return result

        try:
            cf = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.run(
                [ff, "-hide_banner", "-list_devices", "true",
                 "-f", "dshow", "-i", "dummy"],
                capture_output=True, text=True, timeout=15,
                creationflags=cf, encoding="utf-8", errors="replace",
            )
            # 设备信息在 stderr；ffmpeg 无设备时返回非零，不影响解析
            text = proc.stderr or ""
        except Exception as e:
            _logger.warning("ffmpeg DirectShow 枚举调用失败: %s", e)
            _DSHOW_ENUM_CACHE = result
            return result

        # 不同 ffmpeg 版本对视频设备的类型标记不同：实测有 (video) 也有 (none)，
        # 因此匹配任意 "名称" (类型)，仅排除 (audio)。
        name_re = re.compile(r'"([^"]+)"\s*\(([^)]*)\)')
        pnp_re = re.compile(r"@device_pnp_.*?usb#vid_([0-9a-f]{4})&pid_([0-9a-f]{4})",
                            re.IGNORECASE)
        suffix_re = re.compile(r"@device_pnp_.*?usb#[^#]*#([^#]+)#", re.IGNORECASE)

        cur = None
        for line in text.splitlines():
            mname = name_re.search(line)
            if mname and mname.group(2).strip().lower() != "audio":
                cur = {"index": len(result), "name": mname.group(1),
                       "vid_pid": "", "instance_suffix": "", "path": ""}
                result.append(cur)
                continue
            if cur is not None and "@device_pnp_" in line:
                mpnp = pnp_re.search(line)
                if mpnp:
                    cur["vid_pid"] = "{}:{}".format(
                        mpnp.group(1).upper(), mpnp.group(2).upper())
                    msuf = suffix_re.search(line)
                    if msuf:
                        cur["instance_suffix"] = msuf.group(1)
                    mp = re.search(r'"(@device_pnp_[^"]+)"', line)
                    if mp:
                        cur["path"] = mp.group(1)

        _DSHOW_ENUM_CACHE = result
        return result


def resolve_camera_index(match: dict = None, fallback_index: int = None,
                         on_mismatch: str = "error"):
    """按 match 稳定标识解析当前 DirectShow index。

    match 支持（任一命中即可，多条件为 AND）:
      - dshow_name: 友好名精确匹配
      - name_contains: 友好名子串（大小写不敏感）
      - vid_pid: "VID:PID"（大小写不敏感）
      - instance_suffix: 实例位置子串（大小写不敏感）
    返回 (index, resolved_info)；解析不到时：
      - on_mismatch="fallback": 用 fallback_index（并告警，不保证物理身份）
      - on_mismatch="error": 抛 CameraIdentityError，禁止盲目抢占
    """
    devices = enumerate_dshow_cameras()

    if not match:
        # 未声明 match：保持旧行为但明确这是未绑定状态
        return fallback_index, None

    def _hit(dev):
        if "dshow_name" in match and dev["name"] != match["dshow_name"]:
            return False
        if "name_contains" in match and str(match["name_contains"]).lower() \
                not in dev["name"].lower():
            return False
        if "vid_pid" in match and dev["vid_pid"] != str(match["vid_pid"]).upper():
            return False
        if "instance_suffix" in match and str(match["instance_suffix"]).lower() \
                not in dev["instance_suffix"].lower():
            return False
        return True

    for dev in devices:
        if _hit(dev):
            return dev["index"], dev

    if on_mismatch == "fallback":
        _logger.warning(
            "摄像头稳定标识未命中 match=%s；退回 device_index=%s（不保证物理身份）",
            match, fallback_index)
        return fallback_index, None

    raise CameraIdentityError(
        "未找到匹配物理摄像头: match={}；在线设备={}".format(
            match, [d["name"] for d in devices]))


class CameraIdentityError(RuntimeError):
    """稳定硬件 ID 匹配失败：拒绝盲目打开，防止角色与物理设备错位。"""
