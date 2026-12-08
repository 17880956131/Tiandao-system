# -*- coding: utf-8 -*-
"""
pde_world_engine.py
PDE引擎 - 偏微分方程驱动的世界模型
处理连续场物理现象：流体、热传导、波动、扩散等
"""

import numpy as np
import time
from typing import Dict, Tuple, List
from dataclasses import dataclass
from enum import Enum


# ==================== 1. PDE求解器基类 ====================

from common.L3_0_base import BaseModule
class PDESolver(BaseModule):
    """PDE求解器基类"""
    
    def __init__(self, nx: int = 64, ny: int = 64, dx: float = 1.0, dt: float = 0.01):
        self.nx = nx
        self.ny = ny
        self.dx = dx
        self.dt = dt
        self.u = np.zeros((nx, ny))  # 当前状态场
        self.v = np.zeros((nx, ny))  # 速度场（可选）
        
    def step(self, force: np.ndarray = None) -> np.ndarray:
        """单步演化"""
        raise NotImplementedError
    
    def set_initial(self, u0: np.ndarray):
        """设置初始条件"""
        self.u = u0.copy()
    
    def get_state(self) -> np.ndarray:
        """获取当前状态"""
        return self.u.copy()


# ==================== 2. 各类PDE求解器 ====================

class HeatEquationSolver(PDESolver):
    """
    热传导方程
    ∂u/∂t = α ∇²u
    用于：温度扩散、热量传播、颜色混合
    """
    
    def __init__(self, nx: int = 64, ny: int = 64, alpha: float = 0.1, **kwargs):
        super().__init__(nx, ny, **kwargs)
        self.alpha = alpha
        
    def step(self, source: np.ndarray = None) -> np.ndarray:
        """
        显式欧拉求解热方程
        """
        # 拉普拉斯算子（五点差分）
        laplacian = np.zeros_like(self.u)
        laplacian[1:-1, 1:-1] = (
            self.u[2:, 1:-1] + self.u[:-2, 1:-1] +
            self.u[1:-1, 2:] + self.u[1:-1, :-2] -
            4 * self.u[1:-1, 1:-1]
        ) / (self.dx * self.dx)
        
        # 热扩散
        self.u += self.alpha * self.dt * laplacian
        
        # 添加热源
        if source is not None:
            self.u += self.dt * source
        
        # 边界条件（零通量）
        self.u[0, :] = self.u[1, :]
        self.u[-1, :] = self.u[-2, :]
        self.u[:, 0] = self.u[:, 1]
        self.u[:, -1] = self.u[:, -2]
        
        return self.u


class WaveEquationSolver(PDESolver):
    """
    波动方程
    ∂²u/∂t² = c² ∇²u
    用于：水波、声波、振动传播
    """
    
    def __init__(self, nx: int = 64, ny: int = 64, c: float = 1.0, **kwargs):
        super().__init__(nx, ny, **kwargs)
        self.c = c
        self.u_prev = np.zeros((nx, ny))  # 上一时刻状态
        
    def step(self, source: np.ndarray = None) -> np.ndarray:
        """
        求解波动方程（二阶中心差分）
        """
        # 拉普拉斯算子
        laplacian = np.zeros_like(self.u)
        laplacian[1:-1, 1:-1] = (
            self.u[2:, 1:-1] + self.u[:-2, 1:-1] +
            self.u[1:-1, 2:] + self.u[1:-1, :-2] -
            4 * self.u[1:-1, 1:-1]
        ) / (self.dx * self.dx)
        
        # 波动方程更新
        u_new = 2 * self.u - self.u_prev + (self.c * self.dt)**2 * laplacian
        
        if source is not None:
            u_new += self.dt**2 * source
        
        # 边界吸收（防止反射）
        u_new[0, :] *= 0.95
        u_new[-1, :] *= 0.95
        u_new[:, 0] *= 0.95
        u_new[:, -1] *= 0.95
        
        self.u_prev = self.u
        self.u = u_new
        
        return self.u


class NavierStokesSolver(PDESolver):
    """
    纳维-斯托克斯方程（简化）
    ∂u/∂t + (u·∇)u = -∇p + ν∇²u + f
    ∇·u = 0
    用于：流体模拟、烟雾、云、水流
    """
    
    def __init__(self, nx: int = 64, ny: int = 64, nu: float = 0.01, **kwargs):
        super().__init__(nx, ny, **kwargs)
        self.nu = nu  # 粘性系数
        self.v = np.zeros((nx, ny))  # 速度场y分量
        self.p = np.zeros((nx, ny))  # 压力场
        
    def step(self, force_x: np.ndarray = None, force_y: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        求解不可压缩NS方程（投影法）
        """
        # 1. 计算非线性项 (u·∇)u
        ux = self._advect(self.u, self.u, self.v)
        uy = self._advect(self.v, self.u, self.v)
        
        # 2. 粘性项
        laplacian_u = self._laplacian(self.u)
        laplacian_v = self._laplacian(self.v)
        
        # 3. 外力项
        fx = force_x if force_x is not None else np.zeros_like(self.u)
        fy = force_y if force_y is not None else np.zeros_like(self.v)
        
        # 4. 预测步
        u_star = self.u + self.dt * (-ux + self.nu * laplacian_u + fx)
        v_star = self.v + self.dt * (-uy + self.nu * laplacian_v + fy)
        
        # 5. 压力泊松方程求解
        div = self._divergence(u_star, v_star)
        p = self._solve_poisson(div)
        
        # 6. 修正步
        grad_px, grad_py = self._gradient(p)
        self.u = u_star - self.dt * grad_px
        self.v = v_star - self.dt * grad_py
        
        return self.u, self.v
    
    def _advect(self, q: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """半拉格朗日平流"""
        q_new = q.copy()
        for i in range(1, self.nx - 1):
            for j in range(1, self.ny - 1):
                x_back = i - u[i, j] * self.dt / self.dx
                y_back = j - v[i, j] * self.dt / self.dx
                q_new[i, j] = self._bilinear_interp(q, x_back, y_back)
        return q_new
    
    def _laplacian(self, f: np.ndarray) -> np.ndarray:
        """拉普拉斯算子"""
        lap = np.zeros_like(f)
        lap[1:-1, 1:-1] = (
            f[2:, 1:-1] + f[:-2, 1:-1] +
            f[1:-1, 2:] + f[1:-1, :-2] -
            4 * f[1:-1, 1:-1]
        ) / (self.dx * self.dx)
        return lap
    
    def _divergence(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """散度"""
        div = np.zeros_like(u)
        div[1:-1, 1:-1] = (
            (u[2:, 1:-1] - u[:-2, 1:-1]) + 
            (v[1:-1, 2:] - v[1:-1, :-2])
        ) / (2 * self.dx)
        return div
    
    def _gradient(self, p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """梯度"""
        grad_x = np.zeros_like(p)
        grad_y = np.zeros_like(p)
        grad_x[1:-1, 1:-1] = (p[2:, 1:-1] - p[:-2, 1:-1]) / (2 * self.dx)
        grad_y[1:-1, 1:-1] = (p[1:-1, 2:] - p[1:-1, :-2]) / (2 * self.dx)
        return grad_x, grad_y
    
    def _solve_poisson(self, div: np.ndarray) -> np.ndarray:
        """求解压力泊松方程（快速求解）"""
        # 简化：雅可比迭代
        p = np.zeros_like(div)
        for _ in range(100):
            p_new = np.zeros_like(p)
            p_new[1:-1, 1:-1] = (
                p[2:, 1:-1] + p[:-2, 1:-1] +
                p[1:-1, 2:] + p[1:-1, :-2] -
                self.dx**2 * div[1:-1, 1:-1]
            ) / 4
            p = p_new
        return p
    
    def _bilinear_interp(self, q: np.ndarray, x: float, y: float) -> float:
        """双线性插值"""
        x0, x1 = int(x), int(x) + 1
        y0, y1 = int(y), int(y) + 1
        x0 = max(1, min(x0, self.nx - 2))
        x1 = max(1, min(x1, self.nx - 2))
        y0 = max(1, min(y0, self.ny - 2))
        y1 = max(1, min(y1, self.ny - 2))
        
        wx = x - x0
        wy = y - y0
        
        return (1-wx)*(1-wy)*q[x0, y0] + wx*(1-wy)*q[x1, y0] + \
               (1-wx)*wy*q[x0, y1] + wx*wy*q[x1, y1]


class DiffusionReactionSolver(PDESolver):
    """
    反应-扩散方程（图灵模式）
    ∂u/∂t = Du ∇²u + f(u,v)
    ∂v/∂t = Dv ∇²v + g(u,v)
    用于：斑图形成、生物纹路、化学振荡
    """
    
    def __init__(self, nx: int = 64, ny: int = 64, 
                 du: float = 0.1, dv: float = 0.05, **kwargs):
        super().__init__(nx, ny, **kwargs)
        self.du = du
        self.dv = dv
        self.v = np.random.rand(nx, ny) * 0.1  # 第二物种
        
    def step(self, source: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        格雷-斯科特模型
        """
        # 拉普拉斯算子
        lap_u = self._laplacian(self.u)
        lap_v = self._laplacian(self.v)
        
        # 反应项（格雷-斯科特）
        u2 = self.u * self.u
        reaction_u = -u2 * self.v + 0.04 * (1 - self.u)
        reaction_v = u2 * self.v - 0.09 * self.v
        
        # 更新
        self.u += self.dt * (self.du * lap_u + reaction_u)
        self.v += self.dt * (self.dv * lap_v + reaction_v)
        
        # 裁剪
        self.u = np.clip(self.u, 0, 1)
        self.v = np.clip(self.v, 0, 1)
        
        return self.u, self.v
    
    def _laplacian(self, f: np.ndarray) -> np.ndarray:
        lap = np.zeros_like(f)
        lap[1:-1, 1:-1] = (
            f[2:, 1:-1] + f[:-2, 1:-1] +
            f[1:-1, 2:] + f[1:-1, :-2] -
            4 * f[1:-1, 1:-1]
        ) / (self.dx * self.dx)
        return lap


# ==================== 3. PDE世界模型（集成到你的架构） ====================

class PDEWorldModelPDE(BaseModule):
    """
    PDE驱动的世界模型
    可集成到你现有的世界模型架构中
    """
    
    def __init__(self, grid_size: Tuple[int, int] = (64, 64)):
        self.nx, self.ny = grid_size
        
        # 多种PDE求解器（用于不同物理现象）
        self.solvers = {
            'heat': HeatEquationSolver(self.nx, self.ny, alpha=0.1),
            'wave': WaveEquationSolver(self.nx, self.ny, c=1.0),
            'fluid': NavierStokesSolver(self.nx, self.ny, nu=0.01),
            'pattern': DiffusionReactionSolver(self.nx, self.ny, du=0.1, dv=0.05)
        }
        
        # 当前活跃的求解器
        self.active_solver = 'fluid'
        
        # 耦合场
        self.coupled_fields = {
            'temperature': np.zeros((self.nx, self.ny)),
            'density': np.ones((self.nx, self.ny)),
            'velocity_x': np.zeros((self.nx, self.ny)),
            'velocity_y': np.zeros((self.nx, self.ny))
        }
        
        # 历史
        self.history = []
        
    def set_solver(self, solver_name: str):
        """切换求解器"""
        if solver_name in self.solvers:
            self.active_solver = solver_name
            print(f"PDE求解器切换为: {solver_name}")
    
    def step(self, external_forces: Dict = None) -> Dict:
        """
        世界演化一步
        """
        solver = self.solvers[self.active_solver]
        
        # 准备外力
        force = None
        force_x, force_y = None, None
        if external_forces:
            if self.active_solver == 'heat':
                force = external_forces.get('heat_source')
            elif self.active_solver == 'wave':
                force = external_forces.get('wave_source')
            elif self.active_solver == 'fluid':
                force_x = external_forces.get('force_x')
                force_y = external_forces.get('force_y')
        
        # 执行PDE演化
        if self.active_solver == 'fluid':
            u, v = solver.step(force_x, force_y)
            self.coupled_fields['velocity_x'] = u
            self.coupled_fields['velocity_y'] = v
            state = np.sqrt(u**2 + v**2)  # 速度幅值作为状态
        elif self.active_solver == 'pattern':
            u, v = solver.step()
            state = u  # 浓度场作为状态
            self.coupled_fields['density'] = u
        else:
            state = solver.step(force)
        
        # 更新耦合场
        self.coupled_fields['temperature'] = state
        
        # 记录历史
        self.history.append({
            'state': state.copy(),
            'time': time.time(),
            'solver': self.active_solver
        })
        
        return {
            'state': state,
            'coupled_fields': self.coupled_fields,
            'solver': self.active_solver
        }
    
    def add_obstacle(self, x: int, y: int, radius: int, value: float = 0):
        """添加障碍物"""
        solver = self.solvers[self.active_solver]
        for i in range(max(0, x-radius), min(self.nx, x+radius)):
            for j in range(max(0, y-radius), min(self.ny, y+radius)):
                if (i-x)**2 + (j-y)**2 <= radius**2:
                    if self.active_solver == 'fluid':
                        solver.u[i, j] = value
                        solver.v[i, j] = value
                    else:
                        solver.u[i, j] = value
    
    def visualize(self, figsize=(10, 8)):
        """可视化当前状态（简化版）"""
        return {
            'state': self.coupled_fields['temperature'],
            'coupled_fields': self.coupled_fields,
            'active_solver': self.active_solver
        }


# ==================== 4. 集成到你的认知系统 ====================

class CognitiveSystemWithPDE(BaseModule):
    """
    集成PDE引擎的认知系统
    """
    
    def __init__(self, grid_size=(64, 64)):
        # PDE世界模型
        self.world = PDEWorldModelPDE(grid_size)
        
        # 认知矩阵
        self.cognitive_matrix = np.zeros((64, 128, 64, 240))
        
        # 状态
        self.current_frame = None
        self.predicted_future = None
        
        print("🧠 PDE驱动的认知系统初始化完成")
        print("   可用的PDE求解器:", list(self.world.solvers.keys()))
    
    def perceive(self, frame: np.ndarray = None) -> Dict:
        """
        感知：将视觉输入映射到PDE状态
        """
        if frame is None:
            # 随机生成一个模拟帧
            frame = np.random.rand(self.world.nx, self.world.ny, 3)
        
        # 1. 将图像降采样到PDE网格
        frame_small = self._resize_to_grid(frame)
        
        # 2. 提取关键特征作为PDE初始条件
        # 例如：亮度作为温度场，光流作为速度场
        gray = np.mean(frame_small, axis=2) / 255.0 if frame_small.ndim == 3 else frame_small / 255.0
        
        # 3. 设置PDE初始状态
        self.world.solvers['heat'].set_initial(gray)
        
        return {
            'initial_state': gray,
            'visual_features': self._extract_features(frame)
        }
    
    def predict(self, steps: int = 10) -> List[np.ndarray]:
        """
        预测未来状态（使用PDE推演）
        """
        predictions = []
        
        for _ in range(steps):
            result = self.world.step()
            predictions.append(result['state'].copy())
        
        self.predicted_future = predictions
        return predictions
    
    def update_cognitive_matrix(self, prediction: np.ndarray):
        """
        将PDE预测结果更新到认知矩阵
        """
        # 将2D预测场展平并更新到认知矩阵
        flattened = prediction.flatten()
        # 调整大小以匹配认知矩阵
        target_size = 64 * 32 * 128
        if len(flattened) > target_size:
            flattened = flattened[:target_size]
        elif len(flattened) < target_size:
            flattened = np.pad(flattened, (0, target_size - len(flattened)), mode='constant')
        
        self.cognitive_matrix = np.roll(self.cognitive_matrix, shift=1, axis=0)
        self.cognitive_matrix[0] = flattened.reshape(64, 32, 128)
    
    def _resize_to_grid(self, frame: np.ndarray) -> np.ndarray:
        """缩放到PDE网格大小"""
        if frame.shape[:2] == (self.world.nx, self.world.ny):
            return frame
        # 简单的缩放（不依赖cv2）
        from scipy.ndimage import zoom
        if frame.ndim == 3:
            return zoom(frame, (self.world.nx/frame.shape[0], self.world.ny/frame.shape[1], 1))
        else:
            return zoom(frame, (self.world.nx/frame.shape[0], self.world.ny/frame.shape[1]))
    
    def _extract_features(self, frame: np.ndarray) -> np.ndarray:
        """提取视觉特征"""
        # 简化：返回颜色直方图
        if frame.ndim == 3:
            hist, _ = np.histogram(frame.flatten(), bins=64, range=(0, 256))
            return hist / np.sum(hist)
        return np.zeros(64)
    
    def run_cycle(self, frame: np.ndarray = None, steps: int = 5):
        """
        主循环
        """
        # 1. 感知
        perception = self.perceive(frame)
        
        # 2. PDE推演预测
        predictions = self.predict(steps=steps)
        
        # 3. 更新认知矩阵
        for pred in predictions:
            self.update_cognitive_matrix(pred)
        
        return {
            'perception': perception,
            'predictions': predictions,
            'cognitive_state': self.cognitive_matrix
        }


# ==================== 5. 保持向后兼容的旧版类 ====================

# 为了保持向后兼容，保留旧版类名的别名
PDEType = Enum('PDEType', {'DIFFUSION': 'diffusion', 'WAVE': 'wave', 'HEAT': 'heat',
                          'NAVIER_STOKES': 'navier_stokes', 'SCHRODINGER': 'schrodinger',
                          'POISSON': 'poisson', 'BURGERS': 'burgers'})

BoundaryCondition = Enum('BoundaryCondition', {'DIRICHLET': 'dirichlet', 'NEUMANN': 'neumann',
                                              'PERIODIC': 'periodic', 'ROBIN': 'robin'})

class FieldState(BaseModule):
    """场状态（向后兼容）"""
    def __init__(self, field=None, timestamp=None, metadata=None):
        self.field = field if field is not None else np.zeros((64, 64))
        self.timestamp = timestamp if timestamp is not None else time.time()
        self.metadata = metadata if metadata is not None else {}

class PDEEngine(PDEWorldModelPDE):
    """(P37 审计：项目共约100个Engine类。PDEEngine当前仅pass存根，标记为向后兼容别名。建议评估是否可删除或合并到MultiFieldPDEEngine。)
    PDE引擎（向后兼容别名）"""
    pass

class MultiFieldPDEEngine(PDEWorldModelPDE):
    """(P37 审计：项目共约100个Engine类。MultiFieldPDEEngine当前仅pass存根，标记为向后兼容别名。建议评估是否可删除。)
    多场PDE引擎（向后兼容别名）"""
    pass


# ==================== 6. 使用示例 ====================

if __name__ == "__main__":
    print("=" * 70)
    print("PDE引擎 - 偏微分方程驱动的世界模型")
    print("=" * 70)
    
    # 创建PDE世界模型
    world = PDEWorldModelPDE()
    
    # 测试不同求解器
    print("\n1. 热传导方程演示:")
    world.set_solver('heat')
    world.solvers['heat'].set_initial(np.zeros((64, 64)))
    world.solvers['heat'].u[32, 32] = 1.0  # 点热源
    
    for i in range(100):
        state = world.step()['state']
        if i % 20 == 0:
            print(f"   步骤 {i}: 最大温度 = {np.max(state):.4f}")
    
    print("\n2. 流体模拟:")
    world.set_solver('fluid')
    world.add_obstacle(32, 32, 10, 0)  # 添加障碍物
    
    for i in range(50):
        force_x = np.zeros((64, 64))
        force_x[16:48, 16:48] = 0.1  # 区域外力
        result = world.step({'force_x': force_x})
    
    print("\n3. 反应-扩散（图灵斑图）:")
    world.set_solver('pattern')
    # 随机初始条件
    world.solvers['pattern'].u = np.random.rand(64, 64)
    world.solvers['pattern'].v = np.random.rand(64, 64)
    
    for i in range(200):
        state = world.step()['state']
        if i % 50 == 0:
            print(f"   步骤 {i}: 斑图复杂度 = {np.std(state):.4f}")
    
    print("\n4. 集成认知系统演示:")
    cognitive = CognitiveSystemWithPDE(grid_size=(64, 64))
    
    # 运行一个周期
    result = cognitive.run_cycle(steps=5)
    print(f"   感知完成: 状态形状 = {result['perception']['initial_state'].shape}")
    print(f"   预测完成: 步数 = {len(result['predictions'])}")
    print(f"   认知矩阵更新: 形状 = {result['cognitive_state'].shape}")
    
    print("\n✅ PDE引擎测试完成")