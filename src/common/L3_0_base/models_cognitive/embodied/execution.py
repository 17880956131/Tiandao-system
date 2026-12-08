# -*- coding: utf-8 -*-
"""
具身执行系统 (Embodied Execution System)

模拟认知系统如何通过循环迭代、持续反馈来完成任务，
就像人类操控软件画图一样。

核心概念：
- 执行 → 观察 → 评估 → 决策 → 执行... (循环)
- 每一步都有反馈
- 可以观察、可以干预、可以修正
"""

import numpy as np
import time
from typing import Dict, List, Tuple, Optional, Any
from abc import ABC, abstractmethod

from common.L3_0_base import BaseModule
from ._types import ActionType, Action, Observation, Evaluation


class Environment(ABC):
    """
    环境抽象类
    代表认知系统所处的外部环境（如画图软件、物理世界等）
    """
    
    @abstractmethod
    def reset(self) -> Observation:
        """重置环境到初始状态"""
        pass
    
    @abstractmethod
    def execute(self, action: Action) -> Observation:
        """执行一个动作，返回新的观察"""
        pass
    
    @abstractmethod
    def get_state(self) -> np.ndarray:
        """获取当前状态"""
        pass


class L3EmbodiedDrawingEnv(Environment):
    """
    画图环境
    模拟一个简化的画图软件
    """
    
    def __init__(self, width: int = 128, height: int = 128):
        self.width = width
        self.height = height
        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)
        self.cursor_pos = (width // 2, height // 2)
        self.current_color = (255, 255, 255)  # 白色
        self.brush_size = 5
        
        # 用于记录历史
        self.history: List[Tuple[Action, Observation]] = []
        
    def reset(self) -> Observation:
        """重置画布"""
        self.canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.cursor_pos = (self.width // 2, self.height // 2)
        self.history = []
        
        return self._observe()
    
    def execute(self, action: Action) -> Observation:
        """执行动作"""
        if action.type == ActionType.MOVE:
            self._move_cursor(action.parameters)
        elif action.type == ActionType.DRAW:
            self._draw(action.parameters)
        elif action.type == ActionType.COLOR:
            self._set_color(action.parameters)
        elif action.type == ActionType.ERASE:
            self._erase(action.parameters)
        
        # 记录历史
        observation = self._observe()
        self.history.append((action, observation))
        
        return observation
    
    def _move_cursor(self, params: Dict):
        """移动光标"""
        x = params.get('x', self.cursor_pos[0])
        y = params.get('y', self.cursor_pos[1])
        
        # 边界检查
        x = max(0, min(x, self.width - 1))
        y = max(0, min(y, self.height - 1))
        
        self.cursor_pos = (x, y)
    
    def _draw(self, params: Dict):
        """绘制"""
        # 在当前位置绘制
        x, y = self.cursor_pos
        size = params.get('size', self.brush_size)
        
        # 绘制一个简单的圆
        for dy in range(-size, size + 1):
            for dx in range(-size, size + 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.width and 0 <= ny < self.height:
                    if dx * dx + dy * dy <= size * size:
                        self.canvas[ny, nx] = self.current_color
    
    def _set_color(self, params: Dict):
        """设置颜色"""
        color = params.get('color', (255, 255, 255))
        if isinstance(color, str):
            # 颜色名称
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
        """擦除"""
        x, y = self.cursor_pos
        size = params.get('size', self.brush_size * 2)
        
        for dy in range(-size, size + 1):
            for dx in range(-size, size + 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.width and 0 <= ny < self.height:
                    if dx * dx + dy * dy <= size * size:
                        self.canvas[ny, nx] = (0, 0, 0)
    
    def _observe(self) -> Observation:
        """观察当前状态"""
        from ..lightweight.cognitive_system import TraditionalVision
        
        # 提取特征
        vision = TraditionalVision()
        features = vision.extract(self.canvas)
        
        return Observation(
            state=self.canvas.copy(),
            features=features,
            metadata={
                'cursor_pos': self.cursor_pos,
                'current_color': self.current_color,
                'history_length': len(self.history)
            }
        )
    
    def get_state(self) -> np.ndarray:
        """获取当前画布"""
        return self.canvas.copy()


class Evaluator(ABC):
    """
    评估器抽象类
    评估当前状态与目标的差距
    """
    
    @abstractmethod
    def evaluate(self, observation: Observation, target: Any) -> Evaluation:
        """评估当前观察与目标的差距"""
        pass


class DrawingEvaluator(Evaluator):
    """
    画图评估器
    评估当前画布与目标图像的差距
    """
    
    def evaluate(self, observation: Observation, target: np.ndarray) -> Evaluation:
        """评估当前画布与目标图像的差距"""
        current = observation.state
        
        # 计算像素级差异
        if current.shape != target.shape:
            # 调整大小
            import cv2
            target_resized = cv2.resize(target, (current.shape[1], current.shape[0]))
        else:
            target_resized = target
        
        # 归一化
        current_norm = current.astype(np.float32) / 255.0
        target_norm = target_resized.astype(np.float32) / 255.0
        
        # 计算差距
        pixel_diff = np.mean(np.abs(current_norm - target_norm))
        
        # 颜色分布差异
        current_hist = np.histogram(current_norm.flatten(), bins=20)[0]
        target_hist = np.histogram(target_norm.flatten(), bins=20)[0]
        hist_diff = np.mean(np.abs(current_hist - target_hist) / (np.sum(target_hist) + 1e-6))
        
        # 综合差距
        gap = 0.7 * pixel_diff + 0.3 * hist_diff
        
        # 分析优缺点
        strengths = []
        weaknesses = []
        suggestions = []
        
        if pixel_diff < 0.3:
            strengths.append("整体形状大致正确")
        else:
            weaknesses.append("形状需要调整")
            suggestions.append("继续绘制轮廓")
        
        if hist_diff < 0.3:
            strengths.append("颜色分布合理")
        else:
            weaknesses.append("颜色需要调整")
            suggestions.append("调整颜色填充")
        
        # 检查画布是否为空
        if np.sum(current) < 1000:
            weaknesses.append("画布太空旷")
            suggestions.append("开始绘制主体")
        elif np.sum(current) > 0.9 * 255 * current.size:
            weaknesses.append("画布太满")
            suggestions.append("擦除一些部分")
        
        return Evaluation(
            gap=float(gap),
            strengths=strengths,
            weaknesses=weaknesses,
            suggestions=suggestions,
            confidence=1.0 - gap * 0.5
        )


class DecisionMaker(ABC):
    """
    决策者抽象类
    根据观察和评估决定下一步动作
    """
    
    @abstractmethod
    def decide(self, observation: Observation, evaluation: Evaluation, target: Any) -> Action:
        """决定下一步动作"""
        pass


class HeuristicDecisionMaker(DecisionMaker):
    """
    启发式决策者
    使用简单规则来决策
    """
    
    def __init__(self):
        self.step_count = 0
        self.target_color_set = False
        self.consecutive_moves = 0
    
    def decide(self, observation: Observation, evaluation: Evaluation, target: np.ndarray) -> Action:
        """根据评估决定下一步"""
        self.step_count += 1
        
        # 获取当前状态
        cursor_pos = observation.metadata.get('cursor_pos', (64, 64))
        canvas = observation.state
        
        # 根据评估结果决策
        if evaluation.gap < 0.05:
            # 足够好，完成
            return Action(ActionType.FINISH, {'reason': 'sufficient_quality'})
        
        # 如果连续移动太多，强制绘制
        if self.consecutive_moves > 3:
            self.consecutive_moves = 0
            return self._random_draw_action(cursor_pos)
        
        # 如果画布很空，先设置颜色，然后开始绘制
        if np.sum(canvas) < 1000:
            if not self.target_color_set:
                # 分析目标图像的主要颜色
                self.target_color_set = True
                target_mean = np.mean(target, axis=(0, 1))
                max_idx = np.argmax(target_mean)
                color_map = {0: 'red', 1: 'green', 2: 'blue'}
                # 如果目标有多种颜色，选择一个
                if np.sum(target_mean) > 100:
                    color = color_map.get(max_idx, 'yellow')
                else:
                    color = 'yellow'
                return Action(ActionType.COLOR, {'color': color})
            else:
                # 直接开始绘制，不要只移动
                target_coords = np.argwhere(np.any(target > 10, axis=2))
                if len(target_coords) > 0:
                    # 随机选择一个目标位置并直接绘制
                    idx = np.random.randint(0, len(target_coords))
                    target_y, target_x = target_coords[idx][0], target_coords[idx][1]
                    return self._random_draw_action((target_x, target_y))
                else:
                    return self._random_draw_action(cursor_pos)
        
        # 如果有明显弱点，针对弱点
        if evaluation.weaknesses:
            weakness = evaluation.weaknesses[0]
            
            if "形状" in weakness or "太空旷" in weakness:
                # 需要绘制形状
                target_coords = np.argwhere(np.any(target > 10, axis=2))
                if len(target_coords) > 0:
                    # 随机选择一个目标位置
                    idx = np.random.randint(0, len(target_coords))
                    target_y, target_x = target_coords[idx][0], target_coords[idx][1]
                    # 计算距离
                    dist = np.sqrt((target_x - cursor_pos[0])**2 + (target_y - cursor_pos[1])**2)
                    if dist > 30 and np.random.random() < 0.5:
                        # 距离很远，偶尔移动
                        self.consecutive_moves += 1
                        return Action(ActionType.MOVE, {'x': target_x, 'y': target_y})
                    else:
                        # 距离不远，直接绘制
                        self.consecutive_moves = 0
                        return self._random_draw_action((target_x, target_y))
                else:
                    self.consecutive_moves = 0
                    return self._random_draw_action(cursor_pos)
            
            if "颜色" in weakness:
                # 需要调整颜色
                colors = ['red', 'green', 'blue', 'yellow', 'white']
                new_color = np.random.choice(colors)
                return Action(ActionType.COLOR, {'color': new_color})
        
        # 默认策略：以绘制为主，偶尔移动
        rand_val = np.random.random()
        if rand_val < 0.7:
            # 绘制
            self.consecutive_moves = 0
            return self._random_draw_action(cursor_pos)
        elif rand_val < 0.9:
            # 移动
            self.consecutive_moves += 1
            dx, dy = np.random.randint(-20, 21, 2)
            new_x = cursor_pos[0] + dx
            new_y = cursor_pos[1] + dy
            return Action(ActionType.MOVE, {'x': new_x, 'y': new_y})
        else:
            # 偶尔调整颜色
            self.consecutive_moves = 0
            colors = ['red', 'green', 'blue', 'yellow']
            color = np.random.choice(colors)
            return Action(ActionType.COLOR, {'color': color})
    
    def _random_draw_action(self, cursor_pos: Tuple[int, int]) -> Action:
        """随机绘制动作"""
        # 随机大小
        size = np.random.randint(3, 10)
        
        # 随机微调位置
        dx, dy = np.random.randint(-5, 6, 2)
        x = cursor_pos[0] + dx
        y = cursor_pos[1] + dy
        
        return Action(ActionType.DRAW, {
            'x': x, 'y': y, 'size': size
        })


class FeedbackLoop:
    """
    反馈循环
    执行 → 观察 → 评估 → 决策 → 执行...
    """
    
    def __init__(
        self,
        environment: Environment,
        evaluator: Evaluator,
        decision_maker: DecisionMaker,
        max_steps: int = 100
    ):
        self.environment = environment
        self.evaluator = evaluator
        self.decision_maker = decision_maker
        self.max_steps = max_steps
        
        # 历史记录
        self.history: List[Dict] = []
        
    def run(self, target: Any, initial_action: Optional[Action] = None) -> Dict:
        """
        运行反馈循环直到完成或达到最大步数
        
        返回：
            包含最终状态、历史记录、统计信息的字典
        """
        # 重置环境
        observation = self.environment.reset()
        
        # 如果有初始动作，先执行
        if initial_action is not None:
            observation = self.environment.execute(initial_action)
        
        step = 0
        start_time = time.time()
        
        while step < self.max_steps:
            # 1. 评估
            evaluation = self.evaluator.evaluate(observation, target)
            
            # 记录这一步
            self.history.append({
                'step': step,
                'observation': observation,
                'evaluation': evaluation,
            })
            
            # 2. 检查是否完成
            if evaluation.gap < 0.05:
                print(f"✅ 完成！共 {step} 步，最终差距: {evaluation.gap:.4f}")
                break
            
            # 3. 决策
            action = self.decision_maker.decide(observation, evaluation, target)
            
            if action.type == ActionType.FINISH:
                print(f"🏁 主动结束！共 {step} 步，最终差距: {evaluation.gap:.4f}")
                break
            
            # 4. 执行
            observation = self.environment.execute(action)
            
            # 打印进度
            if step % 10 == 0:
                print(f"Step {step}: gap = {evaluation.gap:.4f}, "
                      f"action = {action}")
            
            step += 1
        
        # 最终评估
        final_evaluation = self.evaluator.evaluate(observation, target)
        
        elapsed = time.time() - start_time
        
        return {
            'final_state': observation.state,
            'final_evaluation': final_evaluation,
            'steps': step,
            'elapsed_time': elapsed,
            'history': self.history,
            'success': final_evaluation.gap < 0.1
        }


class EmbodiedExecutionSystem(BaseModule):
    """
    具身执行系统
    将认知系统与环境、评估、决策整合在一起
    """
    
    def __init__(self):
        super().__init__(name='EmbodiedExecutionSystem')
        # 创建环境
        self.environment = DrawingEnvironment(128, 128)
        
        # 创建评估器
        self.evaluator = DrawingEvaluator()
        
        # 创建决策者
        self.decision_maker = HeuristicDecisionMaker()
        
        # 创建反馈循环
        self.feedback_loop = FeedbackLoop(
            self.environment,
            self.evaluator,
            self.decision_maker,
            max_steps=100
        )
        
        # 集成轻量级认知系统
        try:
            from ..lightweight.cognitive_system import LightweightCognitiveSystem
            self.cognitive_system = LightweightCognitiveSystem()
            self.has_cognitive = True
        except Exception:
            self.has_cognitive = False
    
    def execute_task(self, target_image: np.ndarray) -> Dict:
        """
        执行任务：从空白画布开始，通过反馈循环逐步绘制目标图像
        
        参数：
            target_image: 目标图像
            
        返回：
            执行结果
        """
        print("=" * 60)
        print("🧠 具身执行系统开始")
        print("=" * 60)
        print(f"目标图像形状: {target_image.shape}")
        
        # 运行反馈循环
        result = self.feedback_loop.run(target_image)
        
        # 打印最终结果
        print("\n" + "=" * 60)
        print("📊 执行结果")
        print("=" * 60)
        print(f"总步数: {result['steps']}")
        print(f"总耗时: {result['elapsed_time']:.2f}秒")
        print(f"最终差距: {result['final_evaluation'].gap:.4f}")
        print(f"成功: {'✅' if result['success'] else '❌'}")
        print(f"优点: {result['final_evaluation'].strengths}")
        print(f"缺点: {result['final_evaluation'].weaknesses}")
        print(f"建议: {result['final_evaluation'].suggestions}")
        
        return result
    
    def demonstrate_comparison(self, target_image: np.ndarray):
        """
        演示具身执行与直接生成的对比
        """
        print("\n" + "=" * 60)
        print("🔄 演示：具身执行 vs 直接生成")
        print("=" * 60)
        
        # 1. 具身执行
        print("\n🎨 方式1：具身执行（循环迭代 + 反馈）")
        start_embodied = time.time()
        embodied_result = self.execute_task(target_image)
        time_embodied = time.time() - start_embodied
        
        # 2. 模拟直接生成
        print("\n🖼️  方式2：直接生成（一次完成）")
        start_direct = time.time()
        
        # 模拟直接生成：直接返回目标（理想情况）
        # 在现实中，直接生成可能有各种问题
        direct_result = {
            'final_state': target_image,
            'steps': 1,
            'elapsed_time': 0.1,  # 假设直接生成很快
            'final_evaluation': Evaluation(
                gap=0.0,
                strengths=['完全匹配目标'],
                weaknesses=['无法控制过程', '无法修正', '没有学习'],
                suggestions=['这是理想情况，现实中很难']
            ),
            'success': True
        }
        time_direct = time.time() - start_direct
        
        # 对比
        print("\n" + "=" * 60)
        print("📊 对比分析")
        print("=" * 60)
        print(f"{'维度':<15} {'具身执行':<20} {'直接生成':<20}")
        print("-" * 60)
        print(f"{'步数':<15} {embodied_result['steps']:<20} {direct_result['steps']:<20}")
        print(f"{'耗时':<15} {time_embodied:.2f}s{'':<12} {time_direct:.2f}s{'':<12}")
        print(f"{'最终差距':<15} {embodied_result['final_evaluation'].gap:.4f}{'':<13} {direct_result['final_evaluation'].gap:.4f}{'':<13}")
        print(f"{'反馈循环':<15} {'✅ 有':<20} {'❌ 无':<20}")
        print(f"{'可观察':<15} {'✅ 是':<20} {'❌ 否':<20}")
        print(f"{'可修正':<15} {'✅ 是':<20} {'❌ 否':<20}")
        print(f"{'可控性':<15} {'✅ 高':<20} {'❌ 低':<20}")
        print(f"{'学习机会':<15} {'✅ 每步都有':<20} {'❌ 无':<20}")
        
        print("\n💡 关键差异：")
        print("  - 具身执行：虽然慢，但每一步都是学习的机会，完全可控")
        print("  - 直接生成：虽然快，但过程不可控，无法修正，没有学习")


# 简单演示
def simple_demo():
    """简单演示"""
    print("🎨 具身执行系统演示")
    print("=" * 60)
    
    # 创建系统
    system = EmbodiedExecutionSystem()
    
    # 生成一个简单的目标（红色圆）
    target = np.zeros((128, 128, 3), dtype=np.uint8)
    center_x, center_y = 64, 64
    radius = 30
    
    for y in range(128):
        for x in range(128):
            dx, dy = x - center_x, y - center_y
            if dx * dx + dy * dy <= radius * radius:
                target[y, x] = (255, 0, 0)  # 红色
    
    # 执行任务
    system.demonstrate_comparison(target)


if __name__ == "__main__":
    simple_demo()
