# -*- coding: utf-8 -*-
"""
动作执行器 - Action Execution System

来自 Open-AutoGLM ActionHandler 设计灵感
支持多种动作类型的注册和执行
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
import logging
import time

from .device_factory import ActionResult

logger = logging.getLogger(__name__)


# ExecutionResult 已合并至 device_factory.ActionResult（统一含 screenshot + duration_ms 字段）
ExecutionResult = ActionResult

# 2026-08-14：Action 权威定义在 L3 embodied._types（原 L0→L4 two.ends 反向依赖+循环已消除）
from common.L3_0_base.models_cognitive.embodied._types import Action, ActionType

# [链路断联修复② 2026-08-19] 动作名 → ActionType 映射（Action.type 必需字段；
# 仅用于 __str__ 语义，未知动作回退 MOVE）
_ACTION_TYPE_MAP = {
    "tap": ActionType.MOVE,
    "click": ActionType.MOVE,
    "swipe": ActionType.MOVE,
    "type": ActionType.DRAW,
    "back": ActionType.ADJUST,
    "home": ActionType.ADJUST,
    "launch": ActionType.ADJUST,
    "wait": ActionType.WAIT,
    "screenshot": ActionType.DRAW,
}


class ActionRegistry:
    """动作注册表"""
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._actions: Dict[str, Action] = {}
        self._action_groups: Dict[str, List[str]] = {}
        self._register_default_actions()
    
    def _register_default_actions(self):
        """注册默认动作"""
        self.register("tap", self._default_tap, "点击操作")
        self.register("swipe", self._default_swipe, "滑动操作")
        self.register("type", self._default_type, "文本输入")
        self.register("back", self._default_back, "返回操作")
        self.register("home", self._default_home, "主页操作")
        self.register("launch", self._default_launch, "启动应用")
        self.register("wait", self._default_wait, "等待操作")
        self.register("screenshot", self._default_screenshot, "截图操作")
    
    def _default_tap(self, x: int, y: int, **kwargs) -> ExecutionResult:
        """默认点击处理"""
        try:
            from .device_factory import get_device_factory
            factory = get_device_factory()
            factory.tap(x, y)
            return ExecutionResult(True, f"Tapped at ({x}, {y})")
        except Exception as e:
            return ExecutionResult(False, f"Tap failed: {str(e)}")
    
    def _default_swipe(self, start_x: int, start_y: int, end_x: int, end_y: int, 
                      duration_ms: int = 300, **kwargs) -> ExecutionResult:
        """默认滑动处理"""
        try:
            from .device_factory import get_device_factory
            factory = get_device_factory()
            factory.swipe(start_x, start_y, end_x, end_y, duration_ms)
            return ExecutionResult(True, f"Swiped from ({start_x}, {start_y}) to ({end_x}, {end_y})")
        except Exception as e:
            return ExecutionResult(False, f"Swipe failed: {str(e)}")
    
    def _default_type(self, text: str, **kwargs) -> ExecutionResult:
        """默认文本输入处理"""
        try:
            from .device_factory import get_device_factory
            factory = get_device_factory()
            factory.type_text(text)
            return ExecutionResult(True, f"Typed text: {text[:20]}...")
        except Exception as e:
            return ExecutionResult(False, f"Type failed: {str(e)}")
    
    def _default_back(self, **kwargs) -> ExecutionResult:
        """默认返回处理"""
        try:
            from .device_factory import get_device_factory
            factory = get_device_factory()
            factory.back()
            return ExecutionResult(True, "Pressed back button")
        except Exception as e:
            return ExecutionResult(False, f"Back failed: {str(e)}")
    
    def _default_home(self, **kwargs) -> ExecutionResult:
        """默认主页处理"""
        try:
            from .device_factory import get_device_factory
            factory = get_device_factory()
            factory.home()
            return ExecutionResult(True, "Pressed home button")
        except Exception as e:
            return ExecutionResult(False, f"Home failed: {str(e)}")
    
    def _default_launch(self, app: str, **kwargs) -> ExecutionResult:
        """默认启动应用处理"""
        try:
            from .device_factory import get_device_factory
            factory = get_device_factory()
            success = factory.launch_app(app)
            if success:
                return ExecutionResult(True, f"Launched app: {app}")
            else:
                return ExecutionResult(False, f"App not found: {app}")
        except Exception as e:
            return ExecutionResult(False, f"Launch failed: {str(e)}")
    
    def _default_wait(self, duration: float = 1.0, **kwargs) -> ExecutionResult:
        """默认等待处理"""
        time.sleep(duration)
        return ExecutionResult(True, f"Waited {duration}s")
    
    def _default_screenshot(self, **kwargs) -> ExecutionResult:
        """默认截图处理"""
        try:
            from .device_factory import get_device_factory
            factory = get_device_factory()
            screenshot = factory.get_screenshot()
            return ExecutionResult(True, "Screenshot captured", data={"screenshot": screenshot})
        except Exception as e:
            return ExecutionResult(False, f"Screenshot failed: {str(e)}")
    
    def register(
        self,
        name: str,
        handler: Callable[..., ExecutionResult],
        description: str = "",
        group: Optional[str] = None,
        **kwargs
    ):
        """注册动作"""
        # [链路断联修复② 2026-08-19] Action dataclass 首字段 type 是必需的
        # （ActionType 枚举）；原代码未传 → ActionRegistry 构造即 TypeError
        # （动作注册表从未可用，比 get_action_executor 断链更底层的缺陷）。
        # 按动作名映射 ActionType，未知动作回退 MOVE（type 仅用于 __str__ 语义）。
        _type = _ACTION_TYPE_MAP.get(name, ActionType.MOVE)
        action = Action(
            name=name,
            handler=handler,
            description=description,
            type=_type,
            **kwargs
        )
        self._actions[name] = action
        
        if group:
            if group not in self._action_groups:
                self._action_groups[group] = []
            self._action_groups[group].append(name)
        
        logger.info(f"Registered action: {name}")
    
    def unregister(self, name: str) -> bool:
        """注销动作"""
        if name in self._actions:
            del self._actions[name]
            logger.info(f"Unregistered action: {name}")
            return True
        return False
    
    def get(self, name: str) -> Optional[Action]:
        """获取动作"""
        return self._actions.get(name)
    
    def list_actions(self, group: Optional[str] = None) -> List[str]:
        """列出动作"""
        if group:
            return self._action_groups.get(group, [])
        return list(self._actions.keys())
    
    def execute(self, name: str, **parameters) -> ExecutionResult:
        """执行动作"""
        action = self.get(name)
        if action is None:
            return ExecutionResult(False, f"Action not found: {name}")
        
        start_time = time.time()
        # [P728] 非侵入（P727 Phase 1 项 2）：操作前保存用户前台窗口，操作后还原——
        # 数字人动作（点击/输入/启动）不得让用户前台窗口改变（不抢焦点）。
        _saved_fg = None
        try:
            import ctypes
            _saved_fg = int(ctypes.windll.user32.GetForegroundWindow())
        except Exception as e:
            logger.debug("execute 操作失败: %s", e)
        try:
            result = action.handler(**parameters)
            result.duration_ms = (time.time() - start_time) * 1000
            return result
        except Exception as e:
            return ExecutionResult(
                False,
                f"Action execution failed: {str(e)}",
                duration_ms=(time.time() - start_time) * 1000
            )
        finally:
            # 还原用户前台窗口（仅当前台仍被数字人操作改变——用户主动切换则不抢）
            if _saved_fg:
                try:
                    import ctypes
                    _cur_fg = int(ctypes.windll.user32.GetForegroundWindow())
                    if _cur_fg != _saved_fg and _cur_fg != 0:
                        ctypes.windll.user32.SetForegroundWindow(_saved_fg)
                except Exception as e:
                    logger.debug("execute 操作失败: %s", e)
    
    def execute_from_dict(self, action_dict: Dict[str, Any]) -> ExecutionResult:
        """从字典执行动作"""
        action_type = action_dict.get("action")
        parameters = {k: v for k, v in action_dict.items() if k != "action"}
        return self.execute(action_type, **parameters)


def get_action_registry() -> ActionRegistry:
    """获取全局动作注册表"""
    return ActionRegistry()


# ============ 虚拟屏动作分发扩展 ============

def execute_action(action: Dict[str, Any]) -> bool:
    """
    执行AI返回的动作（简化接口）
    
    Args:
        action: 动作字典，格式如
            {
                'type': 'click',
                'x': 100,
                'y': 200
            }
            
    Returns:
        是否成功
    """
    registry = get_action_registry()
    
    # 映射类型到动作名
    type_mapping = {
        'click': 'tap',
        'tap': 'tap',
        'swipe': 'swipe',
        'input': 'type',
        'type': 'type',
        'text': 'type',
        'back': 'back',
        'home': 'home',
        'wait': 'wait',
        'screenshot': 'screenshot',
    }
    
    action_type = action.get('type', 'tap')
    mapped_type = type_mapping.get(action_type.lower(), action_type)
    
    # 准备参数
    params = {}
    
    if mapped_type in ['tap', 'click']:
        params['x'] = action.get('x', 500)
        params['y'] = action.get('y', 500)
    
    elif mapped_type == 'swipe':
        params['start_x'] = action.get('x1', action.get('start_x', 100))
        params['start_y'] = action.get('y1', action.get('start_y', 500))
        params['end_x'] = action.get('x2', action.get('end_x', 300))
        params['end_y'] = action.get('y2', action.get('end_y', 500))
        params['duration_ms'] = action.get('duration', 300)
    
    elif mapped_type in ['type', 'input', 'text']:
        params['text'] = action.get('text', action.get('content', ''))
    
    elif mapped_type == 'wait':
        params['duration'] = action.get('duration', action.get('wait', 1.0))
    
    # 执行动作
    result = registry.execute(mapped_type, **params)
    return result.success


def execute_action_sequence(actions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    执行动作序列
    
    Args:
        actions: 动作列表
        
    Returns:
        结果统计
    """
    results = {
        'total': len(actions),
        'success': 0,
        'failed': 0,
        'failed_actions': []
    }
    
    for i, action in enumerate(actions):
        success = execute_action(action)
        if success:
            results['success'] += 1
        else:
            results['failed'] += 1
            results['failed_actions'].append({
                'index': i,
                'action': action
            })
        
        # 动作间隔
        interval = action.get('interval', 0.5)
        if interval > 0:
            time.sleep(interval)
    
    return results


# ============ [链路断联修复② 2026-08-19] 决策循环兼容执行器 ============

class _LoopActionExecutor:
    """DecisionExecutionLoop 兼容适配器（loop.py 期望接口）。

    背景：loop.py `_execute` 期望 `_action_executor` 有
    print_text/speak/mouse_click/type_text 方法；原代码导入不存在的
    `get_action_executor` → 执行器恒 None → 动作静默返回 success=True 永不执行
    （勘察实锤，硬断联）。

    方案（复用不重造）：包装 ActionRegistry（tap/swipe/type/back/home/launch/
    wait/screenshot 已注册），把 loop 期望的方法名映射到注册表真实动作。
    L8：设备不可用 → ActionRegistry 内部已降级（ExecutionResult success=False），
    不 crash，动作如实记录失败而非"静默成功"。
    """

    def __init__(self, registry: Optional[ActionRegistry] = None):
        self._registry = registry or get_action_registry()

    # ── loop.py `_execute` 期望的接口 ──

    def print_text(self, text: str = "", **kwargs) -> ExecutionResult:
        """打印文本 → 注册表 type 动作（真实设备输入或 ADB）"""
        return self._registry.execute("type", text=text, **kwargs)

    def speak(self, text: str = "", **kwargs) -> ExecutionResult:
        """语音输出 → 注册表 type 动作（TTS 主路径由 TiandaoSystem 承载，
        此处保证动作真实下发而非静默空壳）"""
        return self._registry.execute("type", text=text, **kwargs)

    def mouse_click(self, x: int = 500, y: int = 500,
                    **kwargs) -> ExecutionResult:
        """鼠标点击 → 注册表 tap 动作"""
        return self._registry.execute("tap", x=x, y=y, **kwargs)

    def type_text(self, text: str = "", **kwargs) -> ExecutionResult:
        """键盘输入 → 注册表 type 动作"""
        return self._registry.execute("type", text=text, **kwargs)

    # ── 通用分发（其他动作名直通注册表） ──

    def execute(self, name: str, **params) -> ExecutionResult:
        return self._registry.execute(name, **params)


_executor_instance: Optional[_LoopActionExecutor] = None


def get_action_executor() -> _LoopActionExecutor:
    """获取决策循环兼容执行器（单例懒加载，复用 ActionRegistry 单例）。

    [链路断联修复② 2026-08-19] 修复 loop.py 导入断链：此前该函数不存在 →
    DecisionExecutionLoop 执行器恒 None → 动作永不执行。现提供兼容适配，
    决策循环动作真实下发（L8：设备不可用如实失败不 crash）。
    """
    global _executor_instance
    if _executor_instance is None:
        _executor_instance = _LoopActionExecutor()
    return _executor_instance


__all__ = [
    "ExecutionResult",
    "Action",
    "ActionRegistry",
    "get_action_registry",
    "get_action_executor",
    "execute_action",
    "execute_action_sequence",
]
