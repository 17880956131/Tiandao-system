# -*- coding: utf-8 -*-
"""
模拟后端 - 纯软件实现的动作执行器，用于开发测试

功能：
1. 鼠标模拟 - click/double_click/long_press/swipe/move
2. 键盘模拟 - input_text/press_key/hotkey
3. 无硬件依赖 - 纯pyautogui实现

用途：
- 开发测试时的降级方案
- 无ADB/HDC设备时的替代方案
- 桌面自动化操作
"""

import time
import logging
import ctypes
from typing import Dict, Any, List, Optional

try:
    import pyautogui
    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0.05
    _pyautogui_available = True
except ImportError:
    _pyautogui_available = False


# ============ [P728/P729] 非侵入检查（P727 Phase 1 项 3 + P729 配置化收尾） ============
# 数字人可操作目标窗口白名单（标题子串）——默认值（配置文件缺失时回退）；
# 配置真源：configs/systems/nonintrusive.yaml（agent_target_titles/user_active_delay_ms/workspace_region）
_DEFAULT_AGENT_TARGET_TITLES = ("记事本", "notepad", "计算器", "calc",
                                "命令提示符", "cmd", "运行", "资源管理器", "explorer")
# 数字人工作区矩形（坐标限定；None=不限定——配置 workspace_region 控制）
AGENT_WORKSPACE_REGION = None  # e.g. (left, top, width, height)
# 用户活跃延迟等待上限（毫秒）——P728 固定 3s → P729 配置化
_USER_ACTIVE_DELAY_MS = 3000
_NONINTRUSIVE_CONFIG_LOADED = False


def _load_nonintrusive_config() -> dict:
    """[P729] 懒加载非侵入配置（configs/systems/nonintrusive.yaml）

    L0 层不依赖 L3 config_router 的分层约束——本地查找项目根 configs/ 目录读取；
    配置缺失/损坏时回退默认值（白名单/P728 行为），不抛异常。
    """
    global AGENT_WORKSPACE_REGION, _USER_ACTIVE_DELAY_MS, _NONINTRUSIVE_CONFIG_LOADED
    if _NONINTRUSIVE_CONFIG_LOADED:
        return {}
    _NONINTRUSIVE_CONFIG_LOADED = True
    try:
        import os
        _cfg_path = None
        _cur = os.path.dirname(os.path.abspath(__file__))
        while _cur and not os.path.isdir(os.path.join(_cur, "configs")):
            _parent = os.path.dirname(_cur)
            if _parent == _cur:
                break
            _cur = _parent
        if _cur:
            _cand = os.path.join(_cur, "configs", "systems", "nonintrusive.yaml")
            if os.path.exists(_cand):
                _cfg_path = _cand
        if _cfg_path:
            import yaml
            with open(_cfg_path, "r", encoding="utf-8") as _f:
                _d = yaml.safe_load(_f) or {}
            _titles = _d.get("agent_target_titles")
            if isinstance(_titles, list) and _titles:
                global _DEFAULT_AGENT_TARGET_TITLES
                _DEFAULT_AGENT_TARGET_TITLES = tuple(str(t) for t in _titles)
            _ms = _d.get("user_active_delay_ms")
            if _ms:
                _USER_ACTIVE_DELAY_MS = max(100, int(_ms))
            AGENT_WORKSPACE_REGION = _d.get("workspace_region")
    except Exception as _e:
        logging.getLogger(__name__).warning("[P729] 非侵入配置加载失败，用默认: %s", _e)
    return {}


def _foreground_title() -> Optional[str]:
    """获取当前前台窗口标题（ctypes，无 pywin32 依赖；L0 层不依赖上层模块）"""
    try:
        _u32 = ctypes.windll.user32
        _hwnd = _u32.GetForegroundWindow()
        if not _hwnd:
            return None
        _buf = ctypes.create_unicode_buffer(512)
        _u32.GetWindowTextW(_hwnd, _buf, 512)
        return _buf.value or ""
    except Exception:
        return None


def _nonintrusive_allowed(x: Optional[int] = None, y: Optional[int] = None) -> bool:
    """[P728] 操作前非侵入检查：①坐标限定数字人工作区（配置化，默认不限）②前台白名单
    （用户活跃则延迟最多 user_active_delay_ms → 仍活跃则放弃，不抢用户当前操作）"""
    _load_nonintrusive_config()  # [P729] 懒加载配置（首次调用读一次）
    # ① 坐标限定（配置化）
    if AGENT_WORKSPACE_REGION is not None and x is not None and y is not None:
        _l, _t, _w, _h = AGENT_WORKSPACE_REGION
        if not (_l <= x < _l + _w and _t <= y < _t + _h):
            logging.getLogger(__name__).warning(
                "[P728] 坐标越出数字人工作区 (%d,%d) vs %s，拒绝执行", x, y, AGENT_WORKSPACE_REGION)
            return False
    # ② 前台检查：白名单/桌面/无前台 → 允许；否则延迟（总量 user_active_delay_ms）→ 放弃
    _delay_each = max(0.1, _USER_ACTIVE_DELAY_MS / 1000.0 / 3)
    for _attempt in range(3):
        _title = _foreground_title()
        if _title is None or not _title.strip():
            return True  # 无前台（桌面）
        _t_low = _title.lower()
        if any(_kw in _t_low for _kw in ("桌面", "program manager", "taskbar")):
            return True
        if any(_kw in _t_low for _kw in _DEFAULT_AGENT_TARGET_TITLES):
            return True
        time.sleep(_delay_each)  # 用户活跃，延迟等待（非侵入：不打断用户当前操作）
    logging.getLogger(__name__).warning(
        "[P728] 前台窗口被用户占用（%s），放弃操作（非侵入纪律）", _title)
    return False


class SimulatedBackend:
    """模拟后端 - 使用pyautogui进行鼠标键盘模拟
    
    当ADB/HDC/Physical后端不可用时的降级方案。
    所有操作都在本地桌面执行，无需外部设备。
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self._initialized = False
        
        if not _pyautogui_available:
            self.logger.warning("pyautogui未安装，模拟后端将仅记录操作不实际执行")
            self._dry_run = True
        else:
            self._dry_run = False
            self.logger.info("模拟后端初始化完成 (pyautogui模式)")
        
        self._initialized = True
        self._action_count = 0
        self._last_position = (0, 0)
    
    def click(self, x: int, y: int) -> bool:
        """模拟单击
        
        Args:
            x: x坐标
            y: y坐标
            
        Returns:
            bool: 操作是否成功
        """
        self._action_count += 1
        self._last_position = (x, y)
        
        if self._dry_run:
            self.logger.info(f"[DRY-RUN] 模拟点击: ({x}, {y})")
            return True
        
        if not _nonintrusive_allowed(x, y):  # [P728] 非侵入检查
            return False
        
        try:
            pyautogui.click(x, y)
            self.logger.debug(f"模拟点击成功: ({x}, {y})")
            return True
        except pyautogui.FailSafeException:
            self.logger.warning(f"触发FailSafe，鼠标移至角落: ({x}, {y})")
            return False
        except Exception as e:
            self.logger.error(f"模拟点击失败: {e}")
            return False
    
    def double_click(self, x: int, y: int) -> bool:
        """模拟双击
        
        Args:
            x: x坐标
            y: y坐标
            
        Returns:
            bool: 操作是否成功
        """
        self._action_count += 1
        self._last_position = (x, y)
        
        if self._dry_run:
            self.logger.info(f"[DRY-RUN] 模拟双击: ({x}, {y})")
            return True
        
        if not _nonintrusive_allowed(x, y):  # [P728] 非侵入检查
            return False
        
        try:
            pyautogui.doubleClick(x, y)
            self.logger.debug(f"模拟双击成功: ({x}, {y})")
            return True
        except Exception as e:
            self.logger.error(f"模拟双击失败: {e}")
            return False
    
    def long_press(self, x: int, y: int, duration: int = 1000) -> bool:
        """模拟长按
        
        Args:
            x: x坐标
            y: y坐标
            duration: 持续时间（毫秒）
            
        Returns:
            bool: 操作是否成功
        """
        self._action_count += 1
        self._last_position = (x, y)
        
        if self._dry_run:
            self.logger.info(f"[DRY-RUN] 模拟长按: ({x}, {y}), {duration}ms")
            return True
        
        if not _nonintrusive_allowed(x, y):  # [P728] 非侵入检查
            return False
        
        try:
            pyautogui.moveTo(x, y)
            pyautogui.mouseDown()
            time.sleep(duration / 1000.0)
            pyautogui.mouseUp()
            self.logger.debug(f"模拟长按成功: ({x}, {y}), {duration}ms")
            return True
        except Exception as e:
            self.logger.error(f"模拟长按失败: {e}")
            return False
    
    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration: int = 500) -> bool:
        """模拟滑动
        
        Args:
            x1: 起点x坐标
            y1: 起点y坐标
            x2: 终点x坐标
            y2: 终点y坐标
            duration: 持续时间（毫秒）
            
        Returns:
            bool: 操作是否成功
        """
        self._action_count += 1
        self._last_position = (x2, y2)
        
        if self._dry_run:
            self.logger.info(f"[DRY-RUN] 模拟滑动: ({x1},{y1}) -> ({x2},{y2}), {duration}ms")
            return True
        
        if not _nonintrusive_allowed(x1, y1) or not _nonintrusive_allowed(x2, y2):  # [P728] 非侵入检查
            return False
        
        try:
            pyautogui.moveTo(x1, y1)
            pyautogui.dragTo(x2, y2, duration=duration / 1000.0)
            self.logger.debug(f"模拟滑动成功: ({x1},{y1}) -> ({x2},{y2})")
            return True
        except Exception as e:
            self.logger.error(f"模拟滑动失败: {e}")
            return False
    
    def move(self, x: int, y: int) -> bool:
        """移动鼠标
        
        Args:
            x: x坐标
            y: y坐标
            
        Returns:
            bool: 操作是否成功
        """
        self._last_position = (x, y)
        
        if self._dry_run:
            self.logger.info(f"[DRY-RUN] 移动鼠标: ({x}, {y})")
            return True
        
        if not _nonintrusive_allowed(x, y):  # [P728] 非侵入检查
            return False
        
        try:
            pyautogui.moveTo(x, y)
            return True
        except Exception as e:
            self.logger.error(f"移动鼠标失败: {e}")
            return False
    
    def input_text(self, text: str) -> bool:
        """模拟文本输入
        
        Args:
            text: 要输入的文本
            
        Returns:
            bool: 操作是否成功
        """
        self._action_count += 1
        
        if self._dry_run:
            self.logger.info(f"[DRY-RUN] 模拟输入文本: {text[:20]}...")
            return True
        
        if not _nonintrusive_allowed():  # [P728] 非侵入检查（输入注入不抢用户）
            return False
        
        try:
            pyautogui.typewrite(text, interval=0.05)
            self.logger.debug(f"模拟输入文本成功: {text[:20]}...")
            return True
        except Exception as e:
            self.logger.error(f"模拟输入文本失败: {e}")
            return False
    
    def press_key(self, key: str) -> bool:
        """模拟按键
        
        Args:
            key: 按键名称（如 'enter', 'esc', 'space'）
            
        Returns:
            bool: 操作是否成功
        """
        self._action_count += 1
        
        if self._dry_run:
            self.logger.info(f"[DRY-RUN] 模拟按键: {key}")
            return True
        
        if not _nonintrusive_allowed():  # [P728] 非侵入检查（按键注入不抢用户）
            return False
        
        try:
            pyautogui.press(key)
            self.logger.debug(f"模拟按键成功: {key}")
            return True
        except Exception as e:
            self.logger.error(f"模拟按键失败: {e}")
            return False
    
    def hotkey(self, keys: List[str]) -> bool:
        """模拟组合键
        
        Args:
            keys: 按键列表（如 ['ctrl', 'c']）
            
        Returns:
            bool: 操作是否成功
        """
        self._action_count += 1
        
        if self._dry_run:
            self.logger.info(f"[DRY-RUN] 模拟组合键: {keys}")
            return True
        
        if not _nonintrusive_allowed():  # [P728] 非侵入检查（组合键注入不抢用户）
            return False
        
        try:
            pyautogui.hotkey(*keys)
            self.logger.debug(f"模拟组合键成功: {keys}")
            return True
        except Exception as e:
            self.logger.error(f"模拟组合键失败: {e}")
            return False
    
    def scroll(self, clicks: int, direction: str = 'down') -> bool:
        """模拟滚动
        
        Args:
            clicks: 滚动次数
            direction: 滚动方向 ('up' / 'down')
            
        Returns:
            bool: 操作是否成功
        """
        self._action_count += 1
        
        if self._dry_run:
            self.logger.info(f"[DRY-RUN] 模拟滚动: {clicks}次 {direction}")
            return True
        
        if not _nonintrusive_allowed():  # [P728] 非侵入检查（滚动不抢用户）
            return False
        
        try:
            if direction == 'up':
                pyautogui.scroll(clicks)
            else:
                pyautogui.scroll(-clicks)
            self.logger.debug(f"模拟滚动成功: {clicks}次 {direction}")
            return True
        except Exception as e:
            self.logger.error(f"模拟滚动失败: {e}")
            return False
    
    def get_position(self) -> tuple:
        """获取当前鼠标位置
        
        Returns:
            tuple: (x, y) 当前位置
        """
        if self._dry_run:
            return self._last_position
        
        try:
            return pyautogui.position()
        except Exception:
            return self._last_position
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息
        
        Returns:
            Dict: 包含操作计数、最后位置等
        """
        return {
            'action_count': self._action_count,
            'last_position': self._last_position,
            'dry_run': self._dry_run,
            'initialized': self._initialized,
            'backend_type': 'simulated'
        }
    
    def reset_stats(self):
        """重置统计信息"""
        self._action_count = 0
    
    def release(self):
        """释放资源"""
        self.logger.info("模拟后端资源释放")
    
    def __del__(self):
        self.release()


def create_simulated_backend() -> SimulatedBackend:
    """工厂函数：创建模拟后端实例"""
    return SimulatedBackend()


__all__ = ['SimulatedBackend', 'create_simulated_backend']