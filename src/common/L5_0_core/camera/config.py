import os
import threading
from pathlib import Path

_CAMERA_INDEX_CACHE = None
_CAMERA_OWNER = None

# [P483] 扩展合法摄像头访问方白名单 — 历史多路径摄像头访问收敛
# 摄像头"唯一持有者"由 UnifiedHardwarePool 协调；以下模块为系统确需直接读帧/扫描探测的合法访问方。
_ALLOWED_FILES = {"unified_hardware_pool.py", "device_manager.py", "hardware/camera.py",
                  "hardware_capabilities.py", "physical_data_trainer.py",
                  "camera_capture.py", "camera_integration.py", "screen_capture.py",
                  "demo.py", "generic.py"}

_stderr_lock = threading.Lock()
_stderr_suppress_depth = 0
_saved_stderr_fd = None
_devnull_fd = None


import logging
_logger = logging.getLogger(__name__)
def register_camera_owner(owner_name: str):
    global _CAMERA_OWNER
    _CAMERA_OWNER = owner_name


def get_camera_owner() -> str:
    return _CAMERA_OWNER


def read_camera_device_index() -> int:
    global _CAMERA_INDEX_CACHE
    if _CAMERA_INDEX_CACHE is not None:
        return _CAMERA_INDEX_CACHE

    try:
        import yaml
        candidates = []
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_config_path
            _routed = _get_config_path('device_manager', required=False)
            if _routed:
                candidates.append(str(_routed))
        except Exception as e:
            _logger.debug("read_camera_device_index 操作失败: %s", e)
        try:
            from common.L1_0_definitions.constants.path_constants import config_get as _configuration_get
            candidates.append(str(_configuration_get(
                'paths', 'device_manager',
                default='configs/common/hardware/device_manager.yaml')))
        except Exception as e:
            _logger.debug("read_camera_device_index 操作失败: %s", e)
        candidates.append('configs/common/hardware/device_manager.yaml')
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
        _logger.debug("read_camera_device_index 操作失败: %s", e)

    _CAMERA_INDEX_CACHE = 0
    return 0


def scan_camera_index(max_index: int = 5) -> int:
    import cv2
    _suppress_cv_stderr()
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                cap.release()
                _restore_cv_stderr()
                return idx
            cap.release()
    _restore_cv_stderr()
    return 0


def open_camera_silently(idx: int = None, backend=None):
    import cv2, logging, traceback
    if _check_owner_guard() is False:
        return None  # 另一个模块已持有摄像头, 不重复打开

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


def _check_owner_guard():
    if _CAMERA_OWNER is None:
        return True  # 无人持有, 允许打开
    import logging, traceback
    stack = traceback.extract_stack()
    caller = "?"
    for frame in reversed(stack):
        filename = frame.filename.replace("\\", "/")
        if "camera_config.py" in filename:
            continue
        for allowed in _ALLOWED_FILES:
            if filename.endswith(allowed):
                return True  # 已注册的持有者, 允许打开
        caller = f"{filename}:{frame.lineno} {frame.name}"
        break
    logging.getLogger("common.L5_0_core.camera.config").warning(
        "⚠️ 摄像头访问违规: %s 直接打开摄像头, 而 UnifiedHardwarePool(%s) 已注册为唯一持有者。"
        "请改为从 UnifiedSensorPool.subscribe('camera/rgb') 获取帧。",
        caller, _CAMERA_OWNER)
    return False  # 拒绝打开


def _suppress_cv_stderr():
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
        except Exception:
            _saved_stderr_fd = None
            _stderr_suppress_depth = 0


def _restore_cv_stderr():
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
        except Exception:
            _saved_stderr_fd = None
            _stderr_suppress_depth = 0


def _close_devnull():
    global _devnull_fd
    with _stderr_lock:
        if _devnull_fd is not None:
            try:
                os.close(_devnull_fd)
            except Exception as e:
                _logger.debug("_close_devnull 操作失败: %s", e)
            _devnull_fd = None
