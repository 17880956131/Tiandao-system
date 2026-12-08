# -*- coding: utf-8 -*-
from common.L3_0_base import BaseModule
"""Realtime Demo Tool

Real-time camera capture and visualization:
1. Optical flow visualization
2. Attention blocks
3. Shape detection
4. Motion analysis
"""

import cv2
import numpy as np
import time
from typing import Tuple, List, Dict, Any


from common.L4_0_engines.vision.optical_flow.unified import create_unified_optical_flow
from common.L4_0_engines.vision.attention.flow.integrator import (
    OpticalFlowAttentionIntegrator,
)
from common.L4_0_engines.vision.attention.models import (
    AttentionLevel
)
from common.L4_0_engines.vision.layered_render.shape.recognizer import (
    LayeredShapeRecognizer,
)
from common.L4_0_engines.vision.shape_aggregation.models import (
    ShapeCategory
)
import logging
_logger = logging.getLogger(__name__)


class RealtimeDemo(BaseModule):
    """实时演示类"""

    def __init__(self, camera_index: int = 0, show_fps: bool = True):
        self.camera_index = camera_index
        self.show_fps = show_fps
        self.running = False
        self.cap = None

        # 初始化模块（使用更大的网格提升性能）
        self.optical_flow = create_unified_optical_flow()
        self.attention_integrator = OpticalFlowAttentionIntegrator(
            grid_size=32)  # 增大网格
        self.shape_recognizer = LayeredShapeRecognizer(grid_size=16)  # 增大网格

        # 性能优化参数
        self.frame_scale = 0.75  # 缩小处理尺寸
        self.flow_step = 32  # 光流采样步长

        # 状态
        self.prev_frame = None
        self.prev_gray = None
        self.fps = 0.0
        self.frame_count = 0
        self.last_fps_time = time.time()

        # 分析结果缓存
        self.last_flow_result = None
        self.last_shape_result = None
        self.last_attention_result = None

    def _compute_fps(self):
        """计算帧率"""
        self.frame_count += 1
        current_time = time.time()
        if current_time - self.last_fps_time >= 1.0:
            self.fps = self.frame_count / (current_time - self.last_fps_time)
            self.frame_count = 0
            self.last_fps_time = current_time

    def _draw_flow_visualization(self, frame: np.ndarray, flow: np.ndarray) -> np.ndarray:
        """绘制光流可视化（优化版）"""
        h, w = frame.shape[:2]
        step = self.flow_step  # 使用更大的步长

        # 创建光流可视化图像
        flow_vis = frame.copy()

        # 绘制光流箭头
        for y in range(0, h, step):
            for x in range(0, w, step):
                fx, fy = flow[y, x]
                magnitude = np.sqrt(fx**2 + fy**2)

                if magnitude > 0.5:
                    # 根据速度设置颜色
                    if magnitude < 3:
                        color = (0, 255, 0)  # green
                    elif magnitude < 8:
                        color = (0, 255, 255)  # yellow
                    else:
                        color = (0, 0, 255)  # red

                    # 绘制箭头（更长更明显）
                    end_x = int(x + fx * 3)
                    end_y = int(y + fy * 3)
                    cv2.arrowedLine(
                        flow_vis,
                        (x, y),
                        (end_x, end_y),
                        color,
                        2,
                        tipLength=0.3
                    )

        return flow_vis

    def _draw_attention_blocks(self, frame: np.ndarray, blocks: List) -> np.ndarray:
        """绘制注意力色块"""
        result = frame.copy()

        for block in blocks:
            (x1, y1), (x2, y2), _, _ = block.corners

            # 根据注意力级别设置颜色
            if block.attention_level == AttentionLevel.CRITICAL:
                color = (0, 0, 255)  # 红色 - 关键
                thickness = 3
            elif block.attention_level == AttentionLevel.HIGH:
                color = (0, 255, 0)  # 绿色 - 高关注
                thickness = 2
            elif block.attention_level == AttentionLevel.MEDIUM:
                color = (0, 255, 255)  # 黄色 - 中等
                thickness = 1
            else:
                color = (255, 255, 0)  # 青色 - 低关注
                thickness = 1

            # 绘制色块边界
            cv2.rectangle(result, (x1, y1), (x2, y2), color, thickness)

            # 添加注意力标签
            cv2.putText(result, str(block.weight)[:3], (x1, y1 + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        return result

    def _draw_shapes(self, frame: np.ndarray, shapes: List) -> np.ndarray:
        """绘制识别的形状"""
        result = frame.copy()

        for shape in shapes:
            x1, y1, x2, y2 = shape.bounding_box

            # 根据形状类别设置颜色
            if shape.category == ShapeCategory.CHARACTER:
                color = (255, 0, 0)  # 红色 - 角色
            elif shape.category == ShapeCategory.OBJECT:
                color = (0, 255, 0)  # 绿色 - 物体
            elif shape.category == ShapeCategory.SCENERY:
                color = (0, 0, 255)  # 蓝色 - 场景
            else:
                color = (255, 255, 0)  # 青色 - 其他

            # 绘制边界框
            cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)

            # 添加标签和置信度
            label = f"{shape.label}: {shape.confidence:.2f}"
            cv2.putText(result, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # 绘制中心点
            cx, cy = shape.get_center()
            cv2.circle(result, (int(cx), int(cy)), 5, color, -1)

        return result

    def _draw_info_panel(self, frame: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
        """绘制信息面板（英文避免乱码）"""
        result = frame.copy()
        h, w = frame.shape[:2]

        # 创建半透明背景（更小的面板）
        overlay = result.copy()
        cv2.rectangle(overlay, (0, 0), (200, 150), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, result, 0.3, 0, result)

        # 绘制信息
        y = 25
        line_height = 22

        # FPS
        cv2.putText(result, f"FPS: {self.fps:.1f}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        y += line_height

        # 运动总结
        if 'motion_summary' in info:
            summary = info['motion_summary']
            pattern = summary.get('dominant_motion_pattern', 'N/A')
            cv2.putText(result, f"Pattern: {pattern}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
            y += line_height

            motion_vec = summary.get('average_motion_vector', (0, 0))
            cv2.putText(result, f"Motion: ({motion_vec[0]:.1f}, {motion_vec[1]:.1f})", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
            y += line_height

        # 形状统计
        if 'shape_count' in info:
            cv2.putText(result, f"Shapes: {info['shape_count']}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            y += line_height

        # 注意力统计
        if 'attention_distribution' in info:
            dist = info['attention_distribution']
            high = dist.get('high', 0)
            critical = dist.get('critical', 0)
            cv2.putText(result, f"High: {high} Crit: {critical}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

        return result

    def _process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """处理单帧（优化版）"""
        # 使用更小的尺寸处理以提升性能
        h, w = frame.shape[:2]
        small_h, small_w = int(h * self.frame_scale), int(w * self.frame_scale)
        cv2.resize(frame, (small_w, small_h))

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        info = {}

        # 使用更简单的光流计算（如果模块加载失败时使用）
        flow = None
        if self.prev_gray is not None:
            try:
                # 直接使用OpenCV的Farneback算法（更快更稳定）
                small_gray = cv2.resize(gray, (small_w, small_h))
                small_prev_gray = cv2.resize(
                    self.prev_gray, (small_w, small_h))

                flow = cv2.calcOpticalFlowFarneback(
                    small_prev_gray, small_gray, None,
                    0.5, 2, 10, 2, 3, 1.1, 0
                )

                # 放大回原始尺寸
                flow = cv2.resize(flow, (w, h))
                flow *= (1.0 / self.frame_scale)

                # 计算简单的运动统计
                avg_flow_x = np.mean(flow[:, :, 0])
                avg_flow_y = np.mean(flow[:, :, 1])

                # 尝试使用复杂模块（如果可用）
                try:
                    if self.prev_frame is not None:
                        attention_result = self.attention_integrator.process(
                            self.prev_frame, frame_rgb)
                        self.last_attention_result = attention_result
                        info['motion_summary'] = attention_result.motion_summary
                        info['attention_distribution'] = attention_result.motion_summary.get(
                            'attention_distribution', {})
                except Exception as e:
                    _logger.debug("_process_frame 执行失败: %s", e)
                    # 降级方案：手动构建运动总结
                    info['motion_summary'] = {
                        'dominant_motion_pattern': 'dynamic' if abs(avg_flow_x) + abs(avg_flow_y) > 1 else 'static',
                        'average_motion_vector': (float(avg_flow_x), float(avg_flow_y))
                    }

            except Exception as e:
                flow = None
                print(f"Flow compute error: {e}")
        else:
            flow = None

        # 形状识别（如果可用）
        try:
            shape_result = self.shape_recognizer.process(frame)
            self.last_shape_result = shape_result
            info['shape_count'] = len(shape_result.shapes)

            # 图层统计
            layer_counts = {}
            for layer_type, blocks in shape_result.layers.items():
                layer_counts[layer_type.value] = len(blocks)
            info['layer_counts'] = layer_counts

        except Exception as e:
            _logger.warning("_process_frame 执行失败: %s", e)

        # 更新前一帧
        self.prev_frame = frame_rgb.copy()
        self.prev_gray = gray.copy()

        return flow, info

    def run(self):
        """Run realtime demo"""
        self.running = True
        self.cap = cv2.VideoCapture(self.camera_index)

        if not self.cap.isOpened():
            print("ERROR: Cannot open camera")
            return

        print("=== Realtime Demo Started ===")
        print("Press '1' - Original")
        print("Press '2' - Optical Flow")
        print("Press '3' - Attention Blocks")
        print("Press '4' - Shape Detection")
        print("Press 'q' - Quit")
        print("============================")

        display_mode = 1  # 1: original, 2: flow, 3: attention, 4: shapes

        try:
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    print("ERROR: Cannot read frame")
                    break

                # Resize for better performance
                frame = cv2.resize(frame, (640, 480))

                # Compute FPS
                self._compute_fps()

                # Process frame
                flow, info = self._process_frame(frame)

                # Render based on display mode
                if display_mode == 1:
                    display_frame = frame
                elif display_mode == 2 and flow is not None:
                    display_frame = self._draw_flow_visualization(frame, flow)
                elif display_mode == 3 and self.last_attention_result:
                    display_frame = self._draw_attention_blocks(
                        frame, self.last_attention_result.attention_blocks)
                elif display_mode == 4 and self.last_shape_result:
                    display_frame = self._draw_shapes(
                        frame, self.last_shape_result.shapes)
                else:
                    display_frame = frame

                # Add info panel
                display_frame = self._draw_info_panel(display_frame, info)

                # Show
                cv2.imshow('Optical Flow World Model', display_frame)

                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    self.running = False
                elif key in [ord('1'), ord('2'), ord('3'), ord('4')]:
                    display_mode = int(chr(key))
                    mode_names = {1: 'Original', 2: 'Flow',
                                  3: 'Attention', 4: 'Shapes'}
                    print(
                        f"Mode: {mode_names.get(display_mode, str(display_mode))}")
        finally:
            # Cleanup
            self.cap.release()
            cv2.destroyAllWindows()
            print("=== Demo Stopped ===")


def run_realtime_demo():
    """Run realtime demo"""
    try:
        demo = RealtimeDemo(camera_index=0)
        demo.run()
    except Exception as e:
        print(f"Demo error: {e}")
        import traceback
        traceback.print_exc()


# ============ 虚拟屏接口扩展 ============

def get_screen_state(camera_index: int = 0) -> dict:
    """
    获取屏幕状态（供AI观察）
    
    Args:
        camera_index: 摄像头索引
        
    Returns:
        包含屏幕状态的字典
    """
    import cv2
    import time
    
    cap = None
    try:
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            return {
                'screenshot': None,
                'width': 0,
                'height': 0,
                'timestamp': time.time(),
                'success': False,
                'error': 'Cannot open camera'
            }
        
        ret, frame = cap.read()
        if not ret:
            return {
                'screenshot': None,
                'width': 0,
                'height': 0,
                'timestamp': time.time(),
                'success': False,
                'error': 'Cannot read frame'
            }
        
        # 转换为RGB格式
        frame_rgb = frame[:, :, ::-1]
        h, w = frame_rgb.shape[:2]
        
        return {
            'screenshot': frame_rgb,
            'width': w,
            'height': h,
            'timestamp': time.time(),
            'success': True,
            'elements': []  # 预留：界面元素识别
        }
        
    finally:
        if cap is not None:
            cap.release()


def get_single_frame(camera_index: int = 0):
    """
    获取单帧图像（简化版）
    
    Args:
        camera_index: 摄像头索引
        
    Returns:
        图像数据（numpy array）或 None
    """
    state = get_screen_state(camera_index)
    if state.get('success'):
        return state.get('screenshot')
    return None


if __name__ == "__main__":
    run_realtime_demo()
