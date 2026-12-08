# -*- coding: utf-8 -*-
"""
统一虚拟屏接口 - 让AI模型能够"看到"并操作虚拟界面

核心功能：
1. AI可观察 - get_screen_state() 获取界面状态
2. AI可操作 - execute_action() 执行动作
3. 统一接口 - 为认知意识矩阵提供标准化的输入输出
"""

import time
import logging
from typing import Dict, Any, Optional, List
import numpy as np

from .screen_capture import create_screen_capture
from .action_dispatcher import create_action_dispatcher
from common.L3_0_base import BaseModule


class VirtualScreenInterface(BaseModule):
    """统一虚拟屏接口"""
    
    def __init__(self, 
                 capture_source='camera',
                 action_backend='adb',
                 camera_index=0):
        """
        初始化虚拟屏接口
        
        Args:
            capture_source: 屏幕捕获源 ('camera', 'screen', 'window')
            action_backend: 动作执行后端 ('adb', 'hdc', 'physical')
            camera_index: 摄像头索引
        """
        self.logger = logging.getLogger(__name__)
        
        # 初始化组件
        self.capture = create_screen_capture(
            source=capture_source,
            camera_index=camera_index
        )
        self.dispatcher = create_action_dispatcher(backend=action_backend)
        
        # 状态管理
        self.history = []
        self.max_history = 100
        
        self.logger.info(f"虚拟屏初始化完成 - 捕获源: {capture_source}, 动作后端: {action_backend}")
    
    def get_screen_state(self) -> Dict[str, Any]:
        """
        获取当前屏幕状态供AI分析
        
        Returns:
            Dict包含：
            - screenshot: 当前截图（numpy array）
            - width: 宽度
            - height: 高度
            - timestamp: 时间戳
            - success: 是否成功
            - elements: 界面元素列表（预留）
        """
        state = self.capture.get_state()
        
        if state and state.get('success'):
            # 添加到历史记录
            self._add_to_history(state)
            
            # 转换为RGB格式（OpenCV使用BGR）
            if 'screenshot' in state and state['screenshot'] is not None:
                rgb_screenshot = self._bgr_to_rgb(state['screenshot'])
                state['screenshot'] = rgb_screenshot
            
            return state
        else:
            return {
                'screenshot': None,
                'width': 0,
                'height': 0,
                'timestamp': time.time(),
                'success': False,
                'elements': []
            }
    
    def execute_action(self, action: Dict[str, Any]) -> bool:
        """
        执行AI返回的操作指令
        
        Args:
            action: 操作指令，格式如：
                {
                    'type': 'click',
                    'x': 100,
                    'y': 200
                }
                
        Returns:
            bool: 操作是否成功
        """
        success = self.dispatcher.execute_action(action)
        
        # 记录动作
        self.history.append({
            'action': action,
            'success': success,
            'timestamp': time.time()
        })
        
        if success:
            self.logger.info(f"动作执行成功: {action}")
        else:
            self.logger.warning(f"动作执行失败: {action}")
        
        return success
    
    def execute_sequence(self, actions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        执行动作序列
        
        Args:
            actions: 动作列表
            
        Returns:
            Dict包含执行结果统计
        """
        return self.dispatcher.execute_sequence(actions)
    
    def render(self) -> Optional[np.ndarray]:
        """
        渲染当前画面供AI观察
        
        Returns:
            numpy.ndarray: 当前屏幕的图像数据（RGB格式）
        """
        state = self.get_screen_state()
        
        if state and state.get('success'):
            return state.get('screenshot')
        
        return None
    
    def get_element_at(self, x: int, y: int) -> Optional[Dict[str, Any]]:
        """
        获取指定位置的界面元素
        
        Args:
            x: x坐标
            y: y坐标
            
        Returns:
            Dict包含元素信息，如果该位置没有元素返回None
        """
        screen = self.get_screen_state()
        if screen is None or not hasattr(screen, 'image'):
            return {'type': 'unknown', 'x': x, 'y': y, 'timestamp': time.time()}

        img = screen.image
        h, w = img.shape[:2]
        if x < 0 or x >= w or y < 0 or y >= h:
            return {'type': 'out_of_bounds', 'x': x, 'y': y, 'timestamp': time.time()}

        region = img[max(0, y-8):min(h, y+8), max(0, x-8):min(w, x+8)]
        if region.size == 0:
            return {'type': 'unknown', 'x': x, 'y': y, 'timestamp': time.time()}

        mean_val = float(region.mean())
        std_val = float(region.std())

        edge_ratio = 0.0
        if region.shape[0] > 2 and region.shape[1] > 2:
            edges_h = float(np.abs(np.diff(region.astype(np.float32), axis=0)).mean())
            edges_v = float(np.abs(np.diff(region.astype(np.float32), axis=1)).mean())
            edge_ratio = (edges_h + edges_v) / (std_val + 1.0)

        if std_val < 5:
            element_type = 'blank_area'
        elif edge_ratio > 2.0:
            element_type = 'text_field'
        elif mean_val > 200 and std_val < 30:
            if region.shape[0] >= 10 and region.shape[1] >= 10:
                element_type = 'button'
            else:
                element_type = 'window_title'
        elif std_val > 40:
            element_type = 'image'
        elif h - y < 30:
            element_type = 'scrollbar'
        # ── 增强识别: 条形/矩形 → 进度条/分割线/缩小窗口控件 ──
        elif region.shape[1] > region.shape[0] * 3 and 5 < std_val < 25:
            element_type = 'separator'      # 水平分割线
        elif region.shape[0] > region.shape[1] * 3 and 5 < std_val < 25:
            element_type = 'scrollbar'      # 垂直滚动条
        elif mean_val < 50:
            element_type = 'dark_area'      # 暗色区域(可能是菜单/侧栏)
        else:
            element_type = 'unknown'

        return {
            'type': element_type,
            'x': x, 'y': y,
            'mean': mean_val,
            'std': std_val,
            'edge_ratio': edge_ratio,
            'timestamp': time.time()
        }
    
    def wait_for_change(self, timeout: float = 5.0) -> bool:
        """
        等待屏幕变化
        
        Args:
            timeout: 超时时间（秒）
            
        Returns:
            bool: 是否检测到变化
        """
        start_time = time.time()
        last_state = self.get_screen_state()
        
        if not last_state.get('success'):
            return False
        
        while time.time() - start_time < timeout:
            current_state = self.get_screen_state()
            
            if not current_state.get('success'):
                continue
            
            # 比较截图（简化版本，实际应该用更复杂的方法）
            last_img = last_state.get('screenshot')
            current_img = current_state.get('screenshot')
            
            if last_img is not None and current_img is not None:
                diff = np.mean(np.abs(current_img.astype(float) - last_img.astype(float)))
                
                if diff > 1.0:  # 阈值可以根据实际情况调整
                    self.logger.info(f"检测到屏幕变化 (差异: {diff:.2f})")
                    return True
            
            last_state = current_state
            time.sleep(0.1)
        
        self.logger.info("等待屏幕变化超时")
        return False
    
    def get_history(self) -> List[Dict[str, Any]]:
        """
        获取动作执行历史
        
        Returns:
            List[Dict]: 历史记录列表
        """
        return self.history.copy()
    
    def clear_history(self):
        """清空历史记录"""
        self.history.clear()
    
    def _add_to_history(self, state: Dict[str, Any]):
        """添加状态到历史"""
        self.history.append({
            'type': 'screen_state',
            'state': {
                'width': state.get('width'),
                'height': state.get('height'),
                'timestamp': state.get('timestamp')
            },
            'timestamp': time.time()
        })
        
        # 限制历史长度
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
    
    def _bgr_to_rgb(self, image: np.ndarray) -> np.ndarray:
        """BGR转RGB"""
        if image is not None and len(image.shape) == 3:
            return image[:, :, ::-1]  # BGR -> RGB
        return image
    
    def release(self):
        """释放资源"""
        if self.capture is not None:
            self.capture.release()
        self.logger.info("虚拟屏资源已释放")
    
    def __del__(self):
        """析构函数"""
        self.release()
    
    def __enter__(self):
        """上下文管理器入口"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器退出"""
        self.release()


class VirtualScreenFactory(BaseModule):
    """虚拟屏工厂类"""
    
    @staticmethod
    def create_camera_based(screen_width=1920, screen_height=1080):
        """创建基于摄像头的虚拟屏"""
        return VirtualScreenInterface(
            capture_source='camera',
            action_backend='simulated'  # 改为模拟后端，更稳定
        )
    
    @staticmethod
    def create_screen_based():
        """创建基于桌面的虚拟屏（纯软件模拟，无需硬件依赖）"""
        return VirtualScreenInterface(
            capture_source='screen',
            action_backend='simulated'  # 使用模拟后端
        )
    
    @staticmethod
    def create_window_based(window_title=None):
        """创建基于窗口的虚拟屏"""
        return VirtualScreenInterface(
            capture_source='window',
            action_backend='simulated'  # 改为模拟后端
        )
    
    @staticmethod
    def create_with_backend(capture_source='screen', action_backend='simulated'):
        """自定义创建虚拟屏
        
        Args:
            capture_source: 输入源 ('camera', 'screen', 'window')
            action_backend: 动作后端 ('adb', 'hdc', 'physical', 'simulated')
        """
        return VirtualScreenInterface(
            capture_source=capture_source,
            action_backend=action_backend
        )


def create_virtual_screen(**kwargs) -> VirtualScreenInterface:
    """工厂函数：创建虚拟屏实例"""
    return VirtualScreenInterface(**kwargs)


__all__ = [
    'VirtualScreenInterface',
    'VirtualScreenFactory',
    'create_virtual_screen'
]
