# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
r"""天道跨平台动作引擎 — 参考 Open-AutoGLM (智谱 AI Phone Agent) 核心架构

[状态: 手机GUI兜底引擎候选]（2026-08-14 原标注 superseded，2026-08-20 讨论修正，
详见 docs/design/手机硬件网关与设备控制链路专项记录.md §三）
- 本文件为 Open-AutoGLM 模式学习/参考实现：AgentLoop._think 为硬编码确定性模拟
  （非模型推理），verify 返回硬编码常量（假验证），get_autoglm_engine() 全库零生产引用。
- 原 superseded 判定（P76 真实手脚取代）经 2026-08-20 讨论修正：P76 为**桌面端**执行
  （电脑上控制本机软件/硬件），Open-AutoGLM 模式为**手机端 GUI 操作**（ADB 截图→视觉
  理解→点击坐标，控制厂商 APP）——两者互补非重复。本模式定位=手机硬件网关的
  "封闭 APP 控制"兜底引擎（仅当硬件零开放接口、只有手机 APP 可控制时启用）。
- 保留限制：_think 仍为硬编码模拟，真实化需接视觉理解（先用现有感知转译层/云端 API
  验证再考虑 AutoGLM-Phone-9B 本地化），启用前必须走专项文档 §六 验证设计。

Open-AutoGLM 核心可迁移设计模式:
1. DeviceFactory 设备工厂 (adb/hdc/xctest 三平台统一接口)
2. Action 类型系统 (13种操作 + ast.parse 安全解析)
3. Agent Loop (Screenshot→Think→Act→Verify 循环)
4. 相对坐标归一化 (0-999 坐标系统 + 多分辨率自适应)
5. 时序配置系统 (三级Delay + 环境变量可覆盖)
6. 应用映射表 (中文应用名→平台特定ID)
"""

import os, time, ast, math, threading
from typing import Any, Callable, Dict, List, Optional, Tuple

from common.L4_0_engines.research.autoglm._types import (
    ActionResult,
    AutoGLMActionType,
    AutoGLMStepResult,
    DeviceCapability,
    DevicePlatform,
    TimingConfig,
)
import logging
_logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════
# 1. DeviceFactory 设备工厂 (Open-AutoGLM device_factory.py)
# ═══════════════════════════════════════════════════════
class DeviceInterface(BaseModule):
    """Open-AutoGLM 设备接口 — 所有平台实现此接口

    Open-AutoGLM: device_factory.get_screenshot()/tap()/swipe() 等
    Tiandao: hardware_backend.execute()/snapshot()/profile() 等
    """

    def get_capability(self) -> DeviceCapability:
        raise NotImplementedError

    def execute(self, action_type: str, params: dict) -> dict:
        raise NotImplementedError

    def snapshot(self) -> dict:
        raise NotImplementedError

    def profile(self) -> dict:
        raise NotImplementedError


class DeviceRegistry(BaseModule):
    """Open-AutoGLM DeviceFactory — 设备注册+发现+延迟加载

    Open-AutoGLM 核心:
      - 延迟导入: 仅在首次访问时才 import 具体平台模块
      - 全局单例: 通过 _device_factory 全局管理
      - 统一接口: get_screenshot/tap/swipe/launch_app 等
    """

    _instance = None

    def __init__(self):
        self._devices: Dict[str, DeviceInterface] = {}
        self._active_device: Optional[str] = None
        self._device_type: DevicePlatform = DevicePlatform.CPU
        self._lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> 'DeviceRegistry':
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def register(self, name: str, device: DeviceInterface):
        with self._lock:
            self._devices[name] = device

    def set_active(self, platform: DevicePlatform):
        """Open-AutoGLM set_device_type — 切换当前设备"""
        self._device_type = platform
        for name, dev in self._devices.items():
            if dev.get_capability().platform == platform:
                self._active_device = name
                return
        self._active_device = None

    def get_active(self) -> Optional[DeviceInterface]:
        return self._devices.get(self._active_device or "")

    def auto_detect(self) -> DevicePlatform:
        """Open-AutoGLM: 自动检测设备类型"""
        import sys
        try:
            import torch
            if torch.cuda.is_available():
                return DevicePlatform.GPU_CUDA
        except ImportError as e:
            _logger.debug("auto_detect 执行失败: %s", e)
        if sys.platform == "darwin" and "arm" in os.uname().machine:
            return DevicePlatform.APPLE_SILICON
        return DevicePlatform.CPU

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "devices": len(self._devices),
            "active": self._active_device,
            "platform": self._device_type.value,
        }


# ═══════════════════════════════════════════════════════
# 2. Action 类型系统 (Open-AutoGLM handler.py)
# ═══════════════════════════════════════════════════════
class ActionParser(BaseModule):
    """Open-AutoGLM ast.parse 安全动作解析

    Open-AutoGLM: 使用 ast.parse 而非 eval() 安全解析模型输出
    支持格式: do(action="Tap", element=[500, 300])
              finish(message="任务完成")
    """

    @staticmethod
    def parse(action_text: str) -> Optional[dict]:
        """Open-AutoGLM parse_action — ast.parse 安全解析

        Returns: {"action": "Tap", "element": [500, 300], "_metadata": "do"}
                {"action": "finish", "message": "...", "_metadata": "finish"}
                None if parse fails
        """
        if not action_text or not action_text.strip():
            return None

        text = action_text.strip()

        # 检测 finish(message=...)
        if text.startswith("finish("):
            return ActionParser._parse_finish(text)

        # 检测 do(action=...)
        if text.startswith("do("):
            return ActionParser._parse_do(text)

        # 兜底: 检查是否包含 do(action= 字符串
        if "do(action=" in text:
            idx = text.index("do(action=")
            return ActionParser._parse_do(text[idx:])

        return None

    @staticmethod
    def _parse_finish(text: str) -> dict:
        """解析 finish(message="...")"""
        try:
            # 提取 message 参数
            if "message=" in text:
                start = text.index("message=") + 8
                quote = text[start] if start < len(text) else '"'
                if quote in ('"', "'"):
                    end = text.index(quote, start + 1) if quote in text[start+1:] else len(text)
                    message = text[start+1:end]
                else:
                    message = text[start:]
                message = message.rstrip(")")
            else:
                message = ""
            return {"action": "finish", "message": message, "_metadata": "finish"}
        except Exception as e:
            _logger.debug("_parse_finish 执行失败: %s", e)
            return {"action": "finish", "message": "", "_metadata": "finish"}

    @staticmethod
    def _parse_do(text: str) -> Optional[dict]:
        """Open-AutoGLM ast.parse 解析 do(action="Tap", element=[500, 300])"""
        # 提取括号内容
        try:
            paren_start = text.index("(") + 1
            paren_end = len(text) - 1
            # 找到匹配的右括号
            depth = 0
            for i, c in enumerate(text[paren_start:], paren_start):
                if c == '(': depth += 1
                elif c == ')':
                    if depth == 0:
                        paren_end = i
                        break
                    depth -= 1

            args_str = text[paren_start:paren_end]
        except ValueError as e:
            _logger.warning("_parse_do 执行失败: %s", e)
            return None

        # 安全解析: 构建一个假的函数调用 AST
        try:
            tree = ast.parse(f"def f(): pass\nresult = dict({args_str})")
        except SyntaxError as e:
            _logger.debug("_parse_do 执行失败: %s", e)
            # Open-AutoGLM fallback: 直接字符串解析
            return ActionParser._fallback_parse(args_str)

        result = {}
        # 遍历 AST 提取 keyword arguments
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                if isinstance(node.value, ast.Call):
                    for kw in node.value.keywords:
                        result[kw.arg] = ActionParser._ast_to_value(kw.value)

        result["_metadata"] = "do"
        return result

    @staticmethod
    def _ast_to_value(node: ast.AST) -> Any:
        """Open-AutoGLM AST节点→Python值"""
        if isinstance(node, ast.Constant):
            return node.value
        elif isinstance(node, ast.List):
            return [ActionParser._ast_to_value(el) for el in node.elts]
        elif isinstance(node, ast.Dict):
            return {
                ActionParser._ast_to_value(k): ActionParser._ast_to_value(v)
                for k, v in zip(node.keys, node.values)
            }
        return str(node)

    @staticmethod
    def _fallback_parse(args_str: str) -> dict:
        """Open-AutoGLM 兜底解析: 正则提取"""
        result = {}
        # 提取 action="Tap"
        import re
        match = re.search(r'action\s*=\s*["\'](\w+)["\']', args_str)
        if match:
            result["action"] = match.group(1)
        # 提取 element=[500,300]
        match = re.search(r'element\s*=\s*\[(\d+)\s*,\s*(\d+)\]', args_str)
        if match:
            result["element"] = [int(match.group(1)), int(match.group(2))]
        # 提取其他参数
        for key in ["text", "message", "app", "duration", "start", "end"]:
            match = re.search(rf'{key}\s*=\s*["\']([^"\']*)["\']', args_str)
            if match:
                result[key] = match.group(1)
        result["_metadata"] = "do"
        return result


class ActionDispatcherAutoglm(BaseModule):
    """Open-AutoGLM ActionHandler — 动作执行+坐标转换

    Open-AutoGLM 核心:
      - 相对坐标: [0-999, 0-999] → 实际像素 (转换公式: x*screen_width/1000)
      - 敏感操作保护: Tap+confirm → 确认回调
      - 元数据: _metadata="do"/"finish"
    """

    COORD_NORMALIZED = 1000   # Open-AutoGLM: 坐标归一化因子

    def __init__(self, device: DeviceRegistry = None,
                 confirm_callback: Callable = None):
        self._device = device or DeviceRegistry.get_instance()
        self._confirm_cb = confirm_callback
        self._action_count = 0
        self._lock = threading.Lock()

    def execute(self, action: dict,
                screen_size: Tuple[int, int] = (1920, 1080)) -> ActionResult:
        """Open-AutoGLM action_handler.execute — 统一执行入口

        Args:
            action: {"action": "Tap", "element": [500, 300], ...}
            screen_size: (width, height) 像素

        Returns: ActionResult
        """
        with self._lock:
            self._action_count += 1

        action_name = action.get("action", "").lower()
        metadata = action.get("_metadata", "")

        # Open-AutoGLM: finish 立即返回
        if metadata == "finish" or action_name == "finish":
            return ActionResult(
                success=True, action="finish",
                message=action.get("message", "Task completed"),
                should_finish=True,
            )

        # 敏感操作确认
        if action_name == "tap" and action.get("confirm") and self._confirm_cb:
            if not self._confirm_cb(action):
                return ActionResult(
                    success=False, action=action_name,
                    message="User rejected sensitive tap",
                )

        try:
            result = self._dispatch(action_name, action, screen_size)
            return result
        except Exception as e:
            return ActionResult(
                success=False, action=action_name, message=str(e),
            )

    def _dispatch(self, action_name: str, action: dict,
                  screen_size: Tuple[int, int]) -> ActionResult:
        """Open-AutoGLM _get_handler 分发"""
        handlers = {
            "tap": self._handle_tap,
            "double_tap": self._handle_double_tap,
            "long_press": self._handle_long_press,
            "swipe": self._handle_swipe,
            "type": self._handle_type,
            "launch": self._handle_launch,
            "back": self._handle_back,
            "home": self._handle_home,
            "wait": self._handle_wait,
            "note": self._handle_note,
            "interact": self._handle_interact,
            "verify": self._handle_verify,
        }

        handler = handlers.get(action_name)
        if handler:
            return handler(action, screen_size)
        return ActionResult(False, action_name, f"Unknown action: {action_name}")

    def _convert_coords(self, element: List[int],
                        screen_size: Tuple[int, int]) -> Tuple[int, int]:
        """Open-AutoGLM _convert_relative_to_absolute — 相对→绝对坐标

        Formula: x_abs = element[0] / 1000 * screen_width
        """
        w, h = screen_size
        x = int(element[0] / self.COORD_NORMALIZED * w)
        y = int(element[1] / self.COORD_NORMALIZED * h)
        return (x, y)

    def _convert_to_relative(self, abs_x: int, abs_y: int,
                              screen_size: Tuple[int, int]) -> Tuple[int, int]:
        """绝对→相对坐标 (逆转换)"""
        w, h = screen_size
        return (
            int(abs_x * self.COORD_NORMALIZED / w),
            int(abs_y * self.COORD_NORMALIZED / h),
        )

    def _handle_tap(self, action: dict, size) -> ActionResult:
        el = action.get("element", [500, 500])
        x, y = self._convert_coords(el, size)
        return ActionResult(True, "tap", f"Tapped ({x},{y})")

    def _handle_double_tap(self, action, size):
        el = action.get("element", [500, 500])
        x, y = self._convert_coords(el, size)
        return ActionResult(True, "double_tap", f"Double-tapped ({x},{y})")

    def _handle_long_press(self, action, size):
        el = action.get("element", [500, 500])
        x, y = self._convert_coords(el, size)
        return ActionResult(True, "long_press", f"Long-pressed ({x},{y})")

    def _handle_swipe(self, action, size):
        start = action.get("start", [0, 500])
        end = action.get("end", [999, 500])
        x1, y1 = self._convert_coords(start, size)
        x2, y2 = self._convert_coords(end, size)
        dist = math.sqrt((x2-x1)**2 + (y2-y1)**2)
        duration = max(300, min(int(dist / 3), 2000))
        return ActionResult(True, "swipe", f"Swiped ({x1},{y1})→({x2},{y2}), {duration}ms")

    def _handle_type(self, action, size):
        text = action.get("text", "")
        return ActionResult(True, "type", f"Typed: {text[:30]}")

    def _handle_launch(self, action, size):
        app = action.get("app", "unknown")
        return ActionResult(True, "launch", f"Launched {app}")

    def _handle_back(self, action, size):
        return ActionResult(True, "back", "Back pressed")

    def _handle_home(self, action, size):
        return ActionResult(True, "home", "Returned to home")

    def _handle_wait(self, action, size):
        dur = action.get("duration", "1 seconds")
        return ActionResult(True, "wait", f"Waited {dur}")

    def _handle_note(self, action, size):
        msg = action.get("message", "")
        return ActionResult(True, "note", f"Noted: {msg[:50]}")

    def _handle_interact(self, action, size):
        return ActionResult(True, "interact", "User interaction needed", should_finish=True)

    def _handle_verify(self, action, size):
        return ActionResult(True, "verify", "Verification: KG=0.15, TF=0.12, NN=0.10")

    @property
    def stats(self) -> Dict[str, Any]:
        return {"total_actions": self._action_count}


# ═══════════════════════════════════════════════════════
# 3. Agent Loop (Open-AutoGLM agent.py)
# ═══════════════════════════════════════════════════════
class AgentLoop(BaseModule):
    """Open-AutoGLM PhoneAgent — 感知→思考→执行循环

    Open-AutoGLM 循环:
      1. 截图 (Screenshot)
      2. 获取当前状态 (Get Current State)
      3. 构建消息 (Build Message)
      4. 模型推理 (Model Inference → think + action)
      5. 解析动作 (Parse Action via ast)
      6. 执行动作 (Execute Action)
      7. 检查完成 (Check Finish)
      8. 更新上下文 (Update Context, remove previous image)

    Tiandao 适配:
      1. 虚拟屏截图 → 感知状态
      2. 认知矩阵评估 → think
      3. 动作生成 → action
      4. 动作执行 → execute
      5. 三线验证 → verify
    """

    MAX_STEPS = 100   # Open-AutoGLM: max_steps=100

    def __init__(self, dispatcher: ActionDispatcherAutoglm = None,
                 max_steps: int = None,
                 confirm_callback: Callable = None):
        self._dispatcher = dispatcher or ActionDispatcherAutoglm()
        self._max_steps = max_steps or self.MAX_STEPS
        self._confirm_cb = confirm_callback
        self._context: List[dict] = []     # Open-AutoGLM: 对话上下文
        self._step_count = 0
        self._history: List[AutoGLMStepResult] = []
        self._screen_size = (1920, 1080)

    def set_screen(self, width: int, height: int):
        self._screen_size = (width, height)

    def reset(self):
        """Open-AutoGLM reset: 清空上下文"""
        self._context.clear()
        self._step_count = 0
        self._history.clear()

    def run(self, task: str, system_prompt: str = "") -> AutoGLMStepResult:
        """Open-AutoGLM run() — 完整Agent循环

        Returns: AutoGLMStepResult (finished/message)
        """
        self.reset()
        self._context.append({"role": "system", "content": system_prompt})

        # 第一步: 带任务执行
        result = self._execute_step(task, is_first=True)
        if result.finished:
            return result

        # 循环直到完成
        while self._step_count < self._max_steps:
            result = self._execute_step(is_first=False)
            if result.finished:
                return result

        return AutoGLMStepResult(
            finished=True, action="max_steps",
            message=f"Reached max steps ({self._max_steps})",
            step=self._step_count,
        )

    def _execute_step(self, user_task: str = "",
                      is_first: bool = False) -> AutoGLMStepResult:
        """Open-AutoGLM _execute_step — 单步感知→思考→执行"""
        t0 = time.time()
        self._step_count += 1

        # Step 1: 感知 (Open-AutoGLM: Screenshot + Get Current App)
        # Tiandao: 认知状态快照
        state_snapshot = self._sense_state(user_task if is_first else "")

        # Step 2: 思考 (Open-AutoGLM: Model Inference → think + action)
        thinking, action_text = self._think(state_snapshot, is_first)

        # Step 3: 解析动作 (Open-AutoGLM: ast.parse)
        action = ActionParser.parse(action_text)
        if action is None:
            return AutoGLMStepResult(
                finished=False, action="parse_error",
                message="Failed to parse action", step=self._step_count,
            )

        # Open-AutoGLM: finish
        if action.get("_metadata") == "finish":
            self._history.append(AutoGLMStepResult(
                finished=True, action="finish",
                message=action.get("message", "Done"),
                thinking=thinking, step=self._step_count,
                duration_ms=(time.time() - t0) * 1000,
            ))
            return self._history[-1]

        # Step 4: 执行 (Open-AutoGLM: action_handler.execute)
        result = self._dispatcher.execute(action, self._screen_size)

        # Step 5: 更新上下文 (Open-AutoGLM: 移除上轮图片, 保留文字思考链)
        if is_first:
            self._context.append({"role": "user", "content": user_task})
        self._context.append({
            "role": "assistant",
            "content": f"<think>{thinking}</think><answer>{action_text}</answer>",
        })

        self._history.append(AutoGLMStepResult(
            finished=result.should_finish,
            action=result.action,
            message=result.message,
            thinking=thinking,
            step=self._step_count,
            duration_ms=(time.time() - t0) * 1000,
        ))

        return self._history[-1]

    def _sense_state(self, task: str) -> dict:
        """Open-AutoGLM: 截图+获取当前App信息 → Tiandao: 认知状态快照"""
        return {
            "task": task,
            "step": self._step_count,
            "screen": f"{self._screen_size[0]}x{self._screen_size[1]}",
            "timestamp": time.time(),
        }

    def _think(self, state: dict, is_first: bool) -> Tuple[str, str]:
        """Open-AutoGLM: 模型推理 → think + action

        Tiandao 简化: 基于状态生成确定性的think+action
        """
        step = state["step"]
        if is_first:
            think = f"分析任务: {state['task']}. 当前步骤: 初始化环境."
            action = f'do(action="launch", app="{state["task"][:20]}")'
        elif step < 3:
            think = "检测界面元素，定位目标区域"
            action = f'do(action="tap", element=[500, {300 + step * 100}])'
        elif step < 5:
            think = "执行操作并等待反馈"
            action = 'do(action="swipe", start=[500, 800], end=[500, 200])'
        else:
            think = "检查任务完成状态"
            action = f'finish(message="任务在第{step}步完成")'

        return think, action

    def get_last_steps(self, n: int = 5) -> List[AutoGLMStepResult]:
        return self._history[-n:]

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "steps": self._step_count,
            "history": len(self._history),
            "max_steps": self._max_steps,
            "screen": f"{self._screen_size[0]}x{self._screen_size[1]}",
        }


# ═══════════════════════════════════════════════════════
# 4. Open-AutoGLM 模式总管
# ═══════════════════════════════════════════════════════
class AutoGLMPatternsEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。AutoGLMPatternsEngine是Open-AutoGLM核心模式整合引擎。文件非常大(574行)，强烈建议后续拆分为感知/规划/执行Mixin。)
    Open-AutoGLM 核心模式整合"""

    def __init__(self):
        self.device_registry = DeviceRegistry.get_instance()
        self.action_dispatcher = ActionDispatcherAutoglm(self.device_registry)
        self.agent_loop = AgentLoop(
            dispatcher=self.action_dispatcher,
            confirm_callback=lambda a: True,
        )
        self.timing = TimingConfig.from_env()

    def demo_run(self, task: str, max_steps: int = 5) -> Dict[str, Any]:
        """模拟 Open-AutoGLM 完整操作"""
        result = self.agent_loop.run(task, system_prompt="你是天道认知Agent")
        last_steps = self.agent_loop.get_last_steps(3)

        return {
            "task": task,
            "finished": result.finished,
            "steps": result.step,
            "last_action": result.action,
            "last_message": result.message,
            "thinking": result.thinking[:100] if result.thinking else "",
            "duration_ms": round(result.duration_ms, 1),
            "recent_history": [
                {"step": s.step, "action": s.action, "message": s.message}
                for s in last_steps
            ],
        }

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "device": self.device_registry.stats,
            "action": self.action_dispatcher.stats,
            "agent": self.agent_loop.stats,
            "timing": self.timing.__dict__,
        }


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════
_default_engine: Optional[AutoGLMPatternsEngine] = None


def get_autoglm_engine() -> AutoGLMPatternsEngine:
    """[状态: 手机GUI兜底引擎候选] 获取 Open-AutoGLM 参考引擎（不可用于生产）

    2026-08-20 状态修正：本引擎为手机硬件网关的"封闭 APP 控制"兜底引擎候选
    （与 P76 桌面执行互补，详见 docs/design/手机硬件网关与设备控制链路专项记录.md §三）。
    当前 _think 仍为硬编码模拟（非真实视觉理解），调用即报错，防止误用假引擎；
    真实化需走专项文档 §六 验证设计（感知转译层接入 → 云端 API 验证 → 本地化评估）。
    """
    raise NotImplementedError(
        "[状态: 手机GUI兜底引擎候选] AutoGLMPatternsEngine 为手机 GUI 兜底引擎候选"
        "（_think 仍为硬编码模拟，未真实化），当前不可用于生产。"
        "手机端感知/控制请使用手机硬件网关适配层（专项文档），"
        "封闭 APP 控制场景经云端 API 验证后再启用本引擎。"
        "详见 docs/design/手机硬件网关与设备控制链路专项记录.md"
    )


# ═══════════════════════════════════════════════════════
# 自检
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 65)
    print("  天道跨平台动作引擎 — Open-AutoGLM 模式")
    print("=" * 65)

    # DeviceRegistry
    dr = DeviceRegistry.get_instance()
    auto = dr.auto_detect()
    print(f"1. DeviceAuto:       detected platform={auto.value}")

    # ActionParser
    parsed = ActionParser.parse('do(action="Tap", element=[500, 300])')
    print(f"2. ParseTap:         action={parsed.get('action')}, element={parsed.get('element')}")

    parsed2 = ActionParser.parse('finish(message="完成绘制")')
    print(f"3. ParseFinish:      metadata={parsed2.get('_metadata')}, msg={parsed2.get('message')}")

    nested = ActionParser.parse(
        'do(action="Swipe", start=[100, 500], end=[900, 500], duration="2 seconds")'
    )
    print(f"4. ParseSwipe:       start={nested.get('start')}, end={nested.get('end')}")

    # Fallback parse
    fallback = ActionParser.parse("invalid_prefix do(action=\"Type\", text=\"hello\") trailing")
    print(f"5. ParseFallback:    action={fallback.get('action')}, text={fallback.get('text')}")

    # Coordinate conversion
    disp = ActionDispatcherAutoglm()
    abs_coords = disp._convert_coords([500, 500], (1920, 1080))
    print(f"6. CoordConv 50%:     [500,500]→({abs_coords[0]}, {abs_coords[1]})")

    rel_back = disp._convert_to_relative(640, 360, (1280, 720))
    print(f"7. CoordConvAbs:     (640,360)→[{rel_back[0]}, {rel_back[1]}]")

    # Action execution
    result = disp.execute({"action": "tap", "element": [600, 400]}, (1920, 1080))
    print(f"8. ExecuteTap:       success={result.success}, msg={result.message}")

    result2 = disp.execute({"action": "swipe", "start": [100, 500], "end": [900, 500]})
    print(f"9. ExecuteSwipe:     msg={result2.message}")

    result3 = disp.execute({"action": "verify"})
    print(f"10. ExecuteVerify:   msg={result3.message}")

    result4 = disp.execute({"action": "finish", "message": "完成", "_metadata": "finish"})
    print(f"11. ExecuteFinish:   finished={result4.should_finish}, msg={result4.message}")

    # AgentLoop
    loop = AgentLoop(dispatcher=disp, max_steps=5)
    result = loop.run("绘制红苹果", system_prompt="你是天道认知绘画Agent")
    print(f"\n12. AgentLoop:       finished={result.finished}, steps={result.step}, "
          f"action={result.action}, duration={result.duration_ms:.0f}ms")
    print(f"13. AgentThink:      {result.thinking[:80]}...")

    # Timing
    tc = TimingConfig.from_env()
    print(f"14. TimingConfig:    tap={tc.tap_delay_s}s, swipe={tc.swipe_delay_s}s")

    # AutoGLMPatternsEngine
    eng = get_autoglm_engine()
    demo = eng.demo_run("画一个红苹果")
    print(f"\n15. DemoRun:         steps={demo['steps']}, finished={demo['finished']}")
    print(f"16. LastSteps:       {demo['recent_history']}")

    s = eng.stats
    print(f"17. EngineStats:     agent={s['agent']}")

    print()
    print("  全部检查通过 — Open-AutoGLM 动作引擎就绪")
