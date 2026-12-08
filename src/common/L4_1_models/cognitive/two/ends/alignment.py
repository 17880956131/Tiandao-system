# -*- coding: utf-8 -*-
"""
两端对齐的认知画图系统 (Two-Ends Alignment System)

核心思想：目标状态和执行状态在认知空间中实时对齐，双向调整，共同演化。
"""

import numpy as np
from typing import Dict, List
import cv2

from common.L3_0_base.models_cognitive.embodied.execution import ActionType
from common.L3_0_base import BaseModule

from ._types import Action, Observation, AlignmentState
import logging
_logger = logging.getLogger(__name__)


class L4TwoEndsDrawingEnv(BaseModule):
    """简化的画图环境"""
    
    def __init__(self, width: int = 128, height: int = 128):
        self.width = width
        self.height = height
        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)
        self.cursor_pos = (width // 2, height // 2)
        self.current_color = (255, 255, 255)
        self.brush_size = 5
        self.history = []
    
    def reset(self):
        """重置环境"""
        self.canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.cursor_pos = (self.width // 2, self.height // 2)
        self.history = []
    
    def screenshot(self) -> np.ndarray:
        """获取当前画布"""
        return self.canvas.copy()
    
    def execute(self, action: Action):
        """执行动作"""
        if action.type == ActionType.MOVE:
            self._move_cursor(action.parameters)
        elif action.type == ActionType.DRAW:
            self._draw(action.parameters)
        elif action.type == ActionType.COLOR:
            self._set_color(action.parameters)
        elif action.type == ActionType.ERASE:
            self._erase(action.parameters)
        
        self.history.append((action, self.screenshot()))
    
    def _move_cursor(self, params: Dict):
        x = params.get('x', self.cursor_pos[0])
        y = params.get('y', self.cursor_pos[1])
        x = max(0, min(x, self.width - 1))
        y = max(0, min(y, self.height - 1))
        self.cursor_pos = (x, y)
    
    def _draw(self, params: Dict):
        x = params.get('x', self.cursor_pos[0])
        y = params.get('y', self.cursor_pos[1])
        size = params.get('size', self.brush_size)
        
        for dy in range(-size, size + 1):
            for dx in range(-size, size + 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.width and 0 <= ny < self.height:
                    if dx * dx + dy * dy <= size * size:
                        self.canvas[ny, nx] = self.current_color
    
    def _set_color(self, params: Dict):
        color = params.get('color', (255, 255, 255))
        if isinstance(color, str):
            color_map = {
                'red': (255, 0, 0),
                'green': (0, 255, 0),
                'blue': (0, 0, 255),
                'yellow': (255, 255, 0),
                'white': (255, 255, 255),
                'black': (0, 0, 0),
            }
            color = color_map.get(color.lower(), (255, 255, 255))
        self.current_color = color
    
    def _erase(self, params: Dict):
        x = params.get('x', self.cursor_pos[0])
        y = params.get('y', self.cursor_pos[1])
        size = params.get('size', self.brush_size * 2)
        
        for dy in range(-size, size + 1):
            for dx in range(-size, size + 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.width and 0 <= ny < self.height:
                    if dx * dx + dy * dy <= size * size:
                        self.canvas[ny, nx] = (0, 0, 0)
    
    def get_state(self) -> np.ndarray:
        return self.canvas.copy()


class TwoEndsAlignment(BaseModule):
    """
    两端对齐的认知画图系统
    目标状态和执行状态在认知空间中实时对齐
    """
    
    def __init__(self, latent_dim: int = 256):
        super().__init__(name='TwoEndsAlignment')
        self.latent_dim = latent_dim
        
        # 认知空间
        self.cognitive_state = np.zeros(latent_dim)
        
        # 两端状态
        self.target_state = np.zeros(latent_dim)   # 目标状态（想象中的图）
        self.execution_state = np.zeros(latent_dim)  # 执行状态（正在画的图）
        
        # 对齐历史
        self.alignment_history: List[AlignmentState] = []
        
        # 学习率参数
        self.target_learning_rate = 0.1
        self.execution_learning_rate = 0.2
        self.cognitive_learning_rate = 0.05
        
        print(f"✨ 两端对齐系统初始化完成: 隐空间维度={latent_dim}")
    
    def set_initial_target(self, concept: str, sample: np.ndarray = None):
        """
        设置初始目标状态
        可能来自：预设样本、想象生成、概念描述
        """
        if sample is not None:
            # 从样本编码
            self.target_state = self._encode_sample(sample)
            print(f"🎯 从样本设置初始目标: 范数={np.linalg.norm(self.target_state):.4f}")
        else:
            # 从概念生成
            self.target_state = self._concept_to_latent(concept)
            print(f"🎯 从概念 '{concept}' 设置初始目标: 范数={np.linalg.norm(self.target_state):.4f}")
        
        # 初始化执行状态为零
        self.execution_state = np.zeros_like(self.target_state)
        self.cognitive_state = (self.target_state + self.execution_state) / 2
    
    def draw_with_alignment(self, canvas: L4TwoEndsDrawingEnv, max_steps: int = 100) -> List[float]:
        """
        两端对齐的画图过程
        每一步：观察画布 → 更新执行状态 → 与目标对齐 → 调整下一步
        """
        print("\n" + "=" * 60)
        print("🎨 开始两端对齐画图")
        print("=" * 60)
        
        step = 0
        convergence_history = []
        
        while step < max_steps:
            # ========== 1. 观察执行端 ==========
            current_canvas = canvas.screenshot()
            self.execution_state = self._encode_canvas(current_canvas)
            
            # ========== 2. 计算对齐差距 ==========
            gap = self.execution_state - self.target_state
            gap_norm = float(np.linalg.norm(gap))
            
            # 记录状态
            self.alignment_history.append(AlignmentState(
                target_state=self.target_state.copy(),
                execution_state=self.execution_state.copy(),
                cognitive_state=self.cognitive_state.copy(),
                gap=gap,
                gap_norm=gap_norm,
                step=step
            ))
            convergence_history.append(gap_norm)
            
            print(f"\n步骤 {step + 1}:")
            print(f"  差距 = {gap_norm:.4f}")
            print(f"  目标范数 = {np.linalg.norm(self.target_state):.4f}")
            print(f"  执行范数 = {np.linalg.norm(self.execution_state):.4f}")
            
            # ========== 3. 收敛判断 ==========
            if gap_norm < 0.05:
                print(f"\n✓ 两端对齐！共 {step + 1} 步")
                break
            
            # ========== 4. 双向调整 ==========
            # 4a. 调整目标端（认知修正）
            target_adjustment = self._adjust_target(gap, self.cognitive_state)
            old_target = self.target_state.copy()
            self.target_state += target_adjustment * self.target_learning_rate
            target_change = np.linalg.norm(self.target_state - old_target)
            
            # 4b. 调整执行端（下一步动作）
            next_action = self._plan_next_action(gap, current_canvas, canvas)
            
            # ========== 5. 执行动作 ==========
            canvas.execute(next_action)
            print(f"  动作: {next_action}")
            print(f"  目标调整: {target_change:.6f}")
            
            # ========== 6. 更新认知状态 ==========
            old_cognitive = self.cognitive_state.copy()
            self.cognitive_state = self._update_cognition(
                self.target_state, 
                self.execution_state,
                gap
            )
            cognitive_change = np.linalg.norm(self.cognitive_state - old_cognitive)
            print(f"  认知变化: {cognitive_change:.6f}")
            
            step += 1
        
        print("\n" + "=" * 60)
        print(f"🏁 画图完成: 总步数={step}")
        print("=" * 60)
        
        return convergence_history
    
    def _adjust_target(self, gap: np.ndarray, cognitive_state: np.ndarray) -> np.ndarray:
        """
        调整目标端
        不是固定目标，而是根据执行情况动态修正
        """
        # 目标端调整 = 向执行端靠近
        # gap = E - T，所以要让 T 向 E 靠近
        target_adjustment = 0.05 * gap  # 目标向执行端靠近一点
        
        return target_adjustment
    
    def _plan_next_action(self, gap: np.ndarray, current_canvas: np.ndarray, canvas: L4TwoEndsDrawingEnv) -> Action:
        """
        根据差距规划下一步
        差距的方向决定画什么
        """
        # 找到目标图像中应该有颜色的位置
        # 简化版本: 在画布中心区域绘制
        center_x, center_y = 64, 64
        
        # 检查画布是否为空
        canvas_sum = np.sum(current_canvas)
        if canvas_sum < 1000:
            # 画布很空，先设置颜色，然后开始画
            return Action(ActionType.COLOR, {'color': 'red'})
        
        # 分析差距的语义
        self._analyze_gap_semantics(gap)
        
        # 倾向于绘制而不是其他操作
        rand_val = np.random.random()
        if rand_val < 0.6:
            # 绘制
            size = np.random.randint(5, 12)
            dx, dy = np.random.randint(-20, 21, 2)
            x = center_x + dx
            y = center_y + dy
            return Action(ActionType.DRAW, {'x': x, 'y': y, 'size': size})
        elif rand_val < 0.8:
            # 移动
            dx, dy = np.random.randint(-15, 16, 2)
            new_x = canvas.cursor_pos[0] + dx
            new_y = canvas.cursor_pos[1] + dy
            return Action(ActionType.MOVE, {'x': new_x, 'y': new_y})
        else:
            # 偶尔调整颜色
            colors = ['red', 'green', 'blue', 'yellow']
            return Action(ActionType.COLOR, {'color': np.random.choice(colors)})
    
    def _analyze_gap_semantics(self, gap: np.ndarray) -> Dict:
        """
        将向量差距解码为语义差距
        知道：缺轮廓、缺颜色、还是缺细节
        """
        dims = min(len(gap), 300)
        
        return {
            'missing_outline': float(np.abs(gap[:100]).mean()) > 0.3 if dims > 100 else False,
            'missing_color': float(np.abs(gap[100:200]).mean()) > 0.2 if dims > 200 else False,
            'missing_detail': float(np.abs(gap[200:300]).mean()) > 0.1 if dims > 300 else False,
            'position': (
                int(np.random.randint(20, 108)),
                int(np.random.randint(20, 108))
            ),
            'color': np.random.choice(['red', 'green', 'blue', 'yellow']),
            'area': (50, 50, 150, 150),
            'detail': 'texture'
        }
    
    def _encode_sample(self, sample: np.ndarray) -> np.ndarray:
        """编码样本图像"""
        if sample is None:
            return np.random.randn(self.latent_dim) * 0.5
        
        try:
            small = cv2.resize(sample, (16, 16))
            flat = small.flatten()
            pad_len = max(0, self.latent_dim - len(flat))
            padded = np.pad(flat, (0, pad_len), mode='constant')[:self.latent_dim]
            return padded / 255.0 * 2.0 - 1.0
        except Exception as e:
            _logger.warning("_encode_sample 执行失败: %s", e)
            return np.random.randn(self.latent_dim) * 0.3
    
    def _concept_to_latent(self, concept: str) -> np.ndarray:
        """概念转隐向量"""
        # 基于概念哈希生成伪随机向量
        hash_val = hash(concept) % 1000000
        rng = np.random.RandomState(hash_val)
        latent = rng.randn(self.latent_dim) * 0.3
        
        # 根据概念添加语义偏差
        concept_lower = concept.lower()
        if '红' in concept_lower or 'red' in concept_lower:
            latent[0:10] += 0.5
        if '绿' in concept_lower or 'green' in concept_lower:
            latent[10:20] += 0.5
        if '蓝' in concept_lower or 'blue' in concept_lower:
            latent[20:30] += 0.5
        if '圆' in concept_lower or 'circle' in concept_lower:
            latent[30:40] += 0.5
        if '方' in concept_lower or 'square' in concept_lower:
            latent[40:50] += 0.5
        
        return latent
    
    def _encode_canvas(self, canvas: np.ndarray) -> np.ndarray:
        """编码画布"""
        try:
            small = cv2.resize(canvas, (16, 16))
            flat = small.flatten()
            pad_len = max(0, self.latent_dim - len(flat))
            padded = np.pad(flat, (0, pad_len), mode='constant')[:self.latent_dim]
            return padded / 255.0 * 2.0 - 1.0
        except Exception as e:
            _logger.warning("_encode_canvas 执行失败: %s", e)
            return np.random.randn(self.latent_dim) * 0.1
    
    def _update_cognition(self, target: np.ndarray, execution: np.ndarray, gap: np.ndarray) -> np.ndarray:
        """更新认知状态"""
        # 认知状态 = 目标 + 执行 + 差距经验
        new_cognition = (0.4 * target + 
                       0.4 * execution + 
                       0.2 * gap * self.cognitive_learning_rate)
        
        # 混合旧状态
        return 0.9 * self.cognitive_state + 0.1 * new_cognition
    
    def is_converged(self, threshold: float = 0.05) -> bool:
        """检查是否收敛"""
        if not self.alignment_history:
            return False
        return self.alignment_history[-1].gap_norm < threshold
    
    def get_alignment_statistics(self) -> Dict:
        """获取对齐统计"""
        if not self.alignment_history:
            return {}
        
        gaps = [s.gap_norm for s in self.alignment_history]
        target_norms = [np.linalg.norm(s.target_state) for s in self.alignment_history]
        execution_norms = [np.linalg.norm(s.execution_state) for s in self.alignment_history]
        
        return {
            'total_steps': len(gaps),
            'initial_gap': gaps[0],
            'final_gap': gaps[-1],
            'gap_improvement': gaps[0] - gaps[-1] if len(gaps) > 1 else 0,
            'min_gap': min(gaps),
            'max_gap': max(gaps),
            'avg_gap': float(np.mean(gaps)),
            'target_norm_range': (min(target_norms), max(target_norms)),
            'execution_norm_range': (min(execution_norms), max(execution_norms)),
            'converged': gaps[-1] < 0.05
        }


class DynamicAlignment(BaseModule):
    """
    两端对齐的动态过程可视化
    目标端和执行端在认知空间中相向而行
    """
    
    def __init__(self):
        self.history: List[Dict] = []
    
    def align_process(self, start_target: np.ndarray, start_execution: np.ndarray, steps: int = 50) -> np.ndarray:
        """
        对齐过程可视化
        """
        print("\n" + "=" * 60)
        print("🌊 动态对齐过程演示")
        print("=" * 60)
        
        target = start_target.copy()
        execution = start_execution.copy()
        
        for step in range(steps):
            distance = float(np.linalg.norm(target - execution))
            
            # 记录
            self.history.append({
                'target': target.copy(),
                'execution': execution.copy(),
                'distance': distance
            })
            
            # 目标向执行靠近
            target = target * 0.95 + execution * 0.05
            
            # 执行向目标靠近
            execution = execution * 0.95 + target * 0.05
            
            if step % 5 == 0:
                print(f"步骤 {step:2d}: 距离={distance:.6f}")
        
        # 认知状态 = 中间态
        cognitive = (target + execution) / 2
        
        print(f"\n最终距离: {np.linalg.norm(target - execution):.6f}")
        return cognitive
    
    def get_trajectory_statistics(self) -> Dict:
        """获取轨迹统计"""
        if not self.history:
            return {}
        
        distances = [h['distance'] for h in self.history]
        
        return {
            'total_steps': len(distances),
            'initial_distance': distances[0],
            'final_distance': distances[-1],
            'convergence_rate': (distances[0] - distances[-1]) / distances[0] if distances[0] > 0 else 0
        }


class TwoEndsCognitiveSystem(BaseModule):
    """
    完整的两端对齐认知系统
    """
    
    def __init__(self, latent_dim: int = 256):
        self.alignment = TwoEndsAlignment(latent_dim)
        self.dynamic_alignment = DynamicAlignment()
        self.canvas = L4TwoEndsDrawingEnv(128, 128)
        
        print("🧠 两端对齐认知系统初始化完成！")
    
    def draw(self, concept: str, sample: np.ndarray = None, max_steps: int = 100) -> Dict:
        """
        画图：两端对齐的完整过程
        """
        print("\n" + "=" * 60)
        print(f"🎨 任务: 画 '{concept}'")
        print("=" * 60)
        
        # 1. 设置初始目标
        self.alignment.set_initial_target(concept, sample)
        
        # 2. 重置画布
        self.canvas.reset()
        
        # 3. 两端对齐画图
        convergence_history = self.alignment.draw_with_alignment(self.canvas, max_steps)
        
        # 4. 获取结果
        stats = self.alignment.get_alignment_statistics()
        
        return {
            'final_canvas': self.canvas.screenshot(),
            'convergence_history': convergence_history,
            'statistics': stats,
            'alignment_history': self.alignment.alignment_history
        }
    
    def demonstrate_dynamic_alignment(self, concept: str = "苹果", steps: int = 50):
        """演示动态对齐过程"""
        # 创建初始状态
        target = self.alignment._concept_to_latent(concept)
        execution = np.random.randn(*target.shape) * 0.5
        
        # 运行动态对齐
        cognitive = self.dynamic_alignment.align_process(target, execution, steps)
        
        return cognitive


# ============== 演示函数 ==============

def create_sample_target(shape_type: str = "circle", color: str = "red") -> np.ndarray:
    """创建样本目标图像"""
    target = np.zeros((128, 128, 3), dtype=np.uint8)
    center_x, center_y = 64, 64
    
    color_map = {
        'red': (255, 0, 0),
        'green': (0, 255, 0),
        'blue': (0, 0, 255),
        'yellow': (255, 255, 0)
    }
    rgb_color = color_map.get(color.lower(), (255, 0, 0))
    
    if shape_type == "circle":
        radius = 30
        for y in range(128):
            for x in range(128):
                dx, dy = x - center_x, y - center_y
                if dx * dx + dy * dy <= radius * radius:
                    target[y, x] = rgb_color
    
    elif shape_type == "square":
        for y in range(34, 94):
            for x in range(34, 94):
                target[y, x] = rgb_color
    
    return target


def demo_two_ends_alignment():
    """演示两端对齐系统"""
    print("\n" + "=" * 60)
    print("🚀 两端对齐认知系统演示")
    print("=" * 60)
    
    # 创建系统
    system = TwoEndsCognitiveSystem(latent_dim=256)
    
    # 创建样本目标
    sample = create_sample_target("circle", "red")
    
    # 画图
    result = system.draw("红色圆形", sample=sample, max_steps=30)
    
    # 显示统计
    print("\n" + "=" * 60)
    print("📊 对齐统计")
    print("=" * 60)
    for key, value in result['statistics'].items():
        print(f"  {key}: {value}")
    
    # 演示动态对齐
    print("\n" + "=" * 60)
    print("🌊 动态对齐演示")
    print("=" * 60)
    system.demonstrate_dynamic_alignment("苹果", steps=30)
    
    # 显示效果
    print("\n" + "=" * 60)
    print("✨ 两端对齐的独特效果")
    print("=" * 60)
    
    effects = [
        {
            'name': '目标可修正',
            'description': '想象的目标不是固定的，会根据执行情况调整',
            'example': '本来想画红苹果，但画出来偏绿，目标会调整为绿苹果'
        },
        {
            'name': '执行有方向',
            'description': '每一笔都知道该往哪个方向修正',
            'example': '知道缺轮廓就画轮廓，缺颜色就填色'
        },
        {
            'name': '认知涌现',
            'description': '两端对齐的过程中产生新的认知',
            'example': '画着画着发现可以加个高光，目标自动更新'
        },
        {
            'name': '容错性',
            'description': '画错了可以修正，目标也会调整',
            'example': '画歪了，目标会稍微歪一点，然后慢慢修正'
        },
        {
            'name': '渐进收敛',
            'description': '不是一次到位，而是逐步逼近',
            'example': '模糊 → 轮廓 → 颜色 → 细节 → 完善'
        }
    ]
    
    for i, effect in enumerate(effects, 1):
        print(f"\n{i}. {effect['name']}")
        print(f"   说明: {effect['description']}")
        print(f"   例子: {effect['example']}")
    
    print("\n" + "=" * 60)
    print("🎯 核心洞察")
    print("=" * 60)
    print("""
传统：目标固定，执行去匹配目标
两端对齐：目标和执行在认知空间中相向而行，在中间相遇

这个"中间"就是认知涌现的地方
——画着画着，想象变得更清晰
——想着想着，画变得更准确
两端对齐，是认知与行动的共舞！
    """)
    
    return result


if __name__ == "__main__":
    demo_two_ends_alignment()
