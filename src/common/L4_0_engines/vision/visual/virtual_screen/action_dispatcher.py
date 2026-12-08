# -*- coding: utf-8 -*-
"""

动作分发模块 - 基于 hardware/action_executor 的动作执行能力

功能：
1. 支持多种后端 - adb/hdc/physical/simulated
2. [规则R 2026-10-08] 禁止自动降级：主后端不可用时显式失败（unavailable），
   模拟后端仅显式选择 backend='simulated' 时启用（设计即模拟）
3. 统一接口 - 为虚拟屏提供标准化的动作执行接口

修复：
- 新增simulated后端（显式模拟模式）
- 后端初始化失败显式暴露，不自动切换模拟模式
"""
from common.L3_0_base import BaseModule

import time
from typing import Dict, Any
import logging
_logger = logging.getLogger(__name__)


class ActionDispatcherL422(BaseModule):
    """动作分发器 - 将AI决策转换为具体动作
    
    支持的后端类型：
    - 'adb': Android设备（通过ADB）
    - 'hdc': HarmonyOS设备（通过HDC）
    - 'physical': 物理设备
    - 'simulated': 纯软件模拟（pyautogui）
    - 'offscreen': 离屏工作区（playwright headless，P733——数字人专属电脑）
    """
    
    def __init__(self, backend='adb'):
        """
        初始化动作分发器
        
        Args:
            backend: 后端类型 ('adb', 'hdc', 'physical', 'simulated')
        """
        self.logger = logging.getLogger(__name__)
        self.backend = backend
        self.executor = None
        self._fallback_mode = False
        
        self._init_executor()
    
    def _init_executor(self):
        """初始化动作执行器

        [规则R 2026-10-08] 禁止自动降级切模拟：主后端不可用 = 初始化失败（unavailable，
        显式暴露，executor=None 后 execute_action 显式失败）；模拟后端仅当调用方
        显式选择 backend='simulated' 时启用（设计即模拟）。
        """
        # 首先尝试指定的后端
        try:
            # [2026-08-02 P0-fix] 正确 import 路径：后端实现位于 L0_0_adapters
            # 旧路径 common.L4_0_engines.infra.detect.backend 无这些类，
            # 导致所有后端初始化失败并连锁降级
            if self.backend == 'adb':
                from common.L0_0_adapters.hardware.backend.variants import ADBBackend
                self.executor = ADBBackend()
                self.logger.info("ADB后端初始化成功")
            elif self.backend == 'hdc':
                from common.L0_0_adapters.hardware.backend.variants import HDCBackend
                self.executor = HDCBackend()
                self.logger.info("HDC后端初始化成功")
            elif self.backend == 'physical':
                from common.L0_0_adapters.hardware.backend.variants import PhysicalBackend
                self.executor = PhysicalBackend()
                self.logger.info("Physical后端初始化成功")
            elif self.backend == 'simulated':
                # 显式模拟模式（设计即模拟，规则R 例外）
                from common.L0_0_adapters.hardware.backend.variants import SimulatedBackend
                self.executor = SimulatedBackend()
                self._fallback_mode = True
                self.logger.info("Simulated后端初始化成功（显式模拟模式）")
            elif self.backend == 'offscreen':
                # [P733] 离屏工作区后端（playwright headless——数字人专属电脑）
                # 执行器=OffscreenWorkspaceHub 单例（动作作用于活动工作区）
                from common.L4_0_engines.vision.visual.virtual_screen.offscreen_workspace import (
                    get_offscreen_hub)
                self.executor = get_offscreen_hub()
                self.logger.info("Offscreen后端初始化成功（playwright 离屏工作区 Hub）")
            else:
                raise ValueError(
                    f"未知的后端类型: {self.backend}（可用: adb/hdc/physical/simulated/offscreen）")
        except ImportError as e:
            self.logger.error(f"后端 {self.backend} 依赖缺失（unavailable，不降级模拟）: {e}")
            self.executor = None
        except Exception as e:
            self.logger.error(f"后端 {self.backend} 初始化失败（unavailable，不降级模拟）: {e}")
            self.executor = None

    def _use_simulated_backend(self):
        """切到模拟后端（[规则R 2026-10-08] 仅显式调用，禁止自动降级路径使用）"""
        try:
            from common.L0_0_adapters.hardware.backend.variants import SimulatedBackend
            self.executor = SimulatedBackend()
            self._fallback_mode = True
            self.logger.info("已切换到模拟后端（显式模拟模式）")
        except ImportError as e:
            _logger.debug("_use_simulated_backend 执行失败: %s", e)
            self.logger.error("模拟后端也不可用，动作执行将失败")
            self.executor = None
            self._fallback_mode = True
    
    def execute_action(self, action: Dict[str, Any]) -> bool:
        """
        执行单个动作
        
        Args:
            action: 动作描述，格式如：
                {
                    'type': 'click',
                    'x': 100,
                    'y': 200
                }
                
        Returns:
            bool: 动作是否成功执行
        """
        if self.executor is None:
            self.logger.error("动作执行器未初始化")
            return False

        # [P733] 离屏后端：动作直接转发 OffscreenWorkspaceHub（navigate/click(selector)/
        #   type(text)/scroll——playwright 语义，与 adb 坐标动作格式不同）
        if self.backend == 'offscreen':
            try:
                _res = self.executor.execute_action(action)
                _ok = bool(_res.get("ok", False)) if isinstance(_res, dict) else bool(_res)
                if not _ok and isinstance(_res, dict):
                    self.logger.warning("Offscreen 动作失败: %s", _res.get("message", ""))
                return _ok
            except Exception as _e:
                self.logger.error("Offscreen 动作异常: %s", str(_e)[:120])
                return False

        action_type = action.get('type', '')
        
        try:
            if action_type == 'click':
                x = action.get('x', 0)
                y = action.get('y', 0)
                return self._execute_click(x, y)
            
            elif action_type == 'double_click':
                x = action.get('x', 0)
                y = action.get('y', 0)
                return self._execute_double_click(x, y)
            
            elif action_type == 'long_press':
                x = action.get('x', 0)
                y = action.get('y', 0)
                duration = action.get('duration', 1000)
                return self._execute_long_press(x, y, duration)
            
            elif action_type == 'swipe':
                x1 = action.get('x1', 0)
                y1 = action.get('y1', 0)
                x2 = action.get('x2', 0)
                y2 = action.get('y2', 0)
                duration = action.get('duration', 500)
                return self._execute_swipe(x1, y1, x2, y2, duration)
            
            elif action_type == 'input':
                text = action.get('text', '')
                return self._execute_input(text)
            
            elif action_type == 'key':
                key = action.get('key', '')
                return self._execute_key(key)
            
            else:
                self.logger.warning(f"未知动作类型: {action_type}")
                return False
                
        except Exception as e:
            self.logger.error(f"动作执行失败: {e}")
            return False
    
    def _execute_click(self, x: int, y: int) -> bool:
        """执行点击"""
        try:
            if hasattr(self.executor, 'click'):
                self.executor.click(x, y)
                self.logger.info(f"执行点击: ({x}, {y})")
                return True
            return False
        except Exception as e:
            self.logger.error(f"点击失败: {e}")
            return False
    
    def _execute_double_click(self, x: int, y: int) -> bool:
        """执行双击"""
        try:
            if hasattr(self.executor, 'double_click'):
                self.executor.double_click(x, y)
                self.logger.info(f"执行双击: ({x}, {y})")
                return True
            return False
        except Exception as e:
            self.logger.error(f"双击失败: {e}")
            return False
    
    def _execute_long_press(self, x: int, y: int, duration: int) -> bool:
        """执行长按"""
        try:
            if hasattr(self.executor, 'long_press'):
                self.executor.long_press(x, y, duration)
                self.logger.info(f"执行长按: ({x}, {y}, {duration}ms)")
                return True
            return False
        except Exception as e:
            self.logger.error(f"长按失败: {e}")
            return False
    
    def _execute_swipe(self, x1: int, y1: int, x2: int, y2: int, duration: int) -> bool:
        """执行滑动"""
        try:
            if hasattr(self.executor, 'swipe'):
                self.executor.swipe(x1, y1, x2, y2, duration)
                self.logger.info(f"执行滑动: ({x1},{y1}) -> ({x2},{y2}, {duration}ms)")
                return True
            return False
        except Exception as e:
            self.logger.error(f"滑动失败: {e}")
            return False
    
    def _execute_input(self, text: str) -> bool:
        """执行文本输入"""
        try:
            if hasattr(self.executor, 'input_text'):
                self.executor.input_text(text)
                self.logger.info(f"执行文本输入: {text}")
                return True
            return False
        except Exception as e:
            self.logger.error(f"文本输入失败: {e}")
            return False
    
    def _execute_key(self, key: str) -> bool:
        """执行按键"""
        try:
            if hasattr(self.executor, 'press_key'):
                self.executor.press_key(key)
                self.logger.info(f"执行按键: {key}")
                return True
            return False
        except Exception as e:
            self.logger.error(f"按键失败: {e}")
            return False
    
    def execute_sequence(self, actions: list) -> Dict[str, Any]:
        """
        执行动作序列
        
        Args:
            actions: 动作列表
            
        Returns:
            Dict包含执行结果统计
        """
        results = {
            'total': len(actions),
            'success': 0,
            'failed': 0,
            'failed_actions': []
        }
        
        for i, action in enumerate(actions):
            success = self.execute_action(action)
            if success:
                results['success'] += 1
            else:
                results['failed'] += 1
                results['failed_actions'].append({
                    'index': i,
                    'action': action
                })
            
            # 动作间隔
            interval = action.get('interval', 0.1)
            if interval > 0:
                time.sleep(interval)
        
        return results


def create_action_dispatcher(backend='adb') -> ActionDispatcherL422:
    """工厂函数：创建动作分发器"""
    return ActionDispatcherL422(backend=backend)


# [2026-07-31 P0-fix] 历史别名
# 类名从 ActionDispatcher 演化为 ActionDispatcherL422, 添加别名保持向后兼容
# visual/__init__.py 通过 getattr(_mod, 'ActionDispatcher') 加载
ActionDispatcher = ActionDispatcherL422


__all__ = ['ActionDispatcher', 'ActionDispatcherL422', 'create_action_dispatcher']
