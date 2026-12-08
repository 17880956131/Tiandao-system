# -*- coding: utf-8 -*-
"""
Koopman 模型预测控制 v1.0 — 替换 ExecutionGuard 固定 PID

LERL 启示: 在升维线性空间中预测未来状态 → 滚动优化 → 最优控制
这里:   执行状态 → Koopman升维 → 线性预测 → MPC滚动优化 → 自适应控制

替换: ExecutionGuard 的固定 PID (Kp/Ki/Kd 常量)
收益: 自适应增益, 预测性修正, 从执行日志中在线学习 K, B 算子
"""
import numpy as np
from typing import Tuple, Optional, Deque
from collections import deque


from common.L3_0_base import BaseModule
import logging
_logger = logging.getLogger(__name__)
class KoopmanMPC(BaseModule):
    """
    执行守卫的 Koopman 模型预测控制

    数学:
      状态升维: g_t = lift(state_t)                     ∈ ℝ^{N_OBS}
      线性预测: g_{t+1} = K @ g_t + B @ u_t              ∈ ℝ^{N_OBS}
      滚动优化: min_u Σ‖g_pred - g_target‖² + λ‖u‖²
      解析解:   u* = -(B^T B + λI)^{-1} B^T (K g - g_target)

      K, B 从执行日志中在线学习 (动态模式分解 DMD)
    """

    def __init__(self, state_dim: int = 6, n_obs: int = 36,
                 action_dim: int = 4, horizon: int = 5,
                 learning_rate: float = 0.02):
        self.state_dim = state_dim
        self.n_obs = n_obs
        self.action_dim = action_dim
        self.horizon = horizon
        self.lr = learning_rate

        # ── Koopman 算子 ──
        self.K = np.eye(n_obs) * 0.9           # 状态转移 (可学习)
        self.B = np.random.randn(n_obs, action_dim) * 0.02  # 控制矩阵 (可学习)

        # ── PID 后备 ──
        self.Kp = np.ones(action_dim) * 0.5
        self.Ki = np.ones(action_dim) * 0.1
        self.Kd = np.ones(action_dim) * 0.05
        self._integral = np.zeros(action_dim)
        self._prev_error = np.zeros(action_dim)

        # ── 历史 (用于 DMD 学习) ──
        self._g_hist: Deque = deque(maxlen=500)
        self._u_hist: Deque = deque(maxlen=500)
        self._g_next_hist: Deque = deque(maxlen=500)
        self._reward_hist: Deque = deque(maxlen=500)

        # ── 正则化 ──
        self.reg_lambda = 0.1

        # ── 模式 ──
        self.use_koopman = True  # True=Koopman MPC, False=后备PID

    def lift(self, state: np.ndarray) -> np.ndarray:
        """
        执行状态 → Koopman 可观测空间

        输入: state [state_dim] = [误差, 误差速度, 力/力矩, 目标距离, 稳定度]
        输出: g     [n_obs]     = 升维可观测向量
        """
        s = np.asarray(state, dtype=np.float64).ravel()

        parts = [s[:self.state_dim]]

        # 多项式特征
        if len(s) >= 4:
            parts.append(s[:4] ** 2)
            parts.append(np.tanh(s[:4]))

        # 交叉项
        if len(s) >= 4:
            cross = np.outer(s[:4], s[:4])
            parts.append(cross.ravel()[:self.state_dim])

        # 时序特征: 首项模拟速度
        if len(s) >= 2:
            speed = s[1] - s[0] if len(s) > 1 else 0.0
            parts.append(np.array([speed, abs(speed), speed ** 2]))

        g = np.concatenate(parts)
        if len(g) > self.n_obs:
            g = g[:self.n_obs]
        elif len(g) < self.n_obs:
            g = np.pad(g, (0, self.n_obs - len(g)))
        return g / (np.linalg.norm(g) + 1e-12)

    def predict_forward(self, g_current: np.ndarray,
                        u_sequence: np.ndarray) -> np.ndarray:
        """
        前向预测: 在给定控制序列下, 预测未来状态轨迹

        输入:  g_current [n_obs]
               u_sequence [horizon, action_dim]
        输出: g_pred     [horizon, n_obs]
        """
        H = min(len(u_sequence), self.horizon)
        g_pred = np.zeros((H, self.n_obs))
        g = g_current.copy()

        for h in range(H):
            g = self.K @ g + self.B @ u_sequence[h]
            g_pred[h] = g

        return g_pred

    def compute_action(self, state: np.ndarray, target: np.ndarray,
                       dt: float = 0.02) -> np.ndarray:
        """
        计算最优控制动作

        输入: state  [state_dim] 当前执行状态
              target [state_dim] 目标状态
              dt     时间步长

        输出: action [action_dim] 控制信号
        """
        g_current = self.lift(state)
        g_target = self.lift(target)

        if not self.use_koopman:
            return self._pid_control(state, target, dt)

        # ── Koopman MPC: 解析解 ──
        # u* = -(B^T B + λI)^{-1} B^T (K g - g_target)
        residue = self.K @ g_current - g_target

        BTB = self.B.T @ self.B
        BTB_reg = BTB + np.eye(self.action_dim) * self.reg_lambda

        try:
            u_opt = -np.linalg.solve(BTB_reg, self.B.T @ residue)
        except np.linalg.LinAlgError as e:
            _logger.warning("compute_action 执行失败: %s", e)
            return self._pid_control(state, target, dt)

        # 限制动作幅度
        u_opt = np.clip(u_opt, -2.0, 2.0)

        return u_opt

    def _pid_control(self, state: np.ndarray, target: np.ndarray,
                     dt: float = 0.02) -> np.ndarray:
        """后备 PID"""
        error = target - state
        if error.shape[-1] != self.action_dim:
            # [P45] 状态误差投影到控制维（state_dim 可能 > action_dim）
            # 此前直接累积导致 _integral(4,) += error(6,) 广播崩溃
            error = error[..., :self.action_dim]
        self._integral += error * dt
        derivative = (error - self._prev_error) / (dt + 1e-6)
        self._prev_error = error.copy()

        return self.Kp * error + self.Ki * self._integral + self.Kd * derivative

    def learn_dmd(self):
        """
        从执行日志中学习 Koopman 算子 K 和 B

        DMD (动态模式分解):
          收集 (g_t, u_t, g_{t+1}) 三元组
          最小二乘拟合: [K, B] = argmin Σ‖g_{t+1} - K g_t - B u_t‖²

          每个成功/失败的执行都产生一个轨迹段
          成功段给出正样本 (好的K, B)
          失败段给出负样本 (不好的K, B) → 降低权重
        """
        if len(self._g_hist) < 20:
            return

        G = np.array(self._g_hist)
        U = np.array(self._u_hist)
        G_next = np.array(self._g_next_hist)
        R = np.array(self._reward_hist)

        # 加权最小二乘
        weights = np.exp(R - np.max(R))
        weights /= np.sum(weights) + 1e-12
        W = np.diag(weights)

        # 增广矩阵 X = [G|U] ∈ ℝ^{N × (n_obs + action_dim)}
        X = np.hstack([G, U])

        try:
            XtWX = X.T @ W @ X
            XtWX += np.eye(XtWX.shape[0]) * 0.01
            XtWY = X.T @ W @ G_next
            KB = np.linalg.solve(XtWX, XtWY).T

            K_new = KB[:, :self.n_obs]
            B_new = KB[:, self.n_obs:self.n_obs + self.action_dim]

            # 平滑更新
            self.K = 0.7 * self.K + 0.3 * K_new
            self.B = 0.7 * self.B + 0.3 * B_new

        except np.linalg.LinAlgError as e:
            _logger.warning("learn_dmd 执行失败: %s", e)

    def log_execution_step(self, state: np.ndarray, action: np.ndarray,
                           next_state: np.ndarray, reward: float):
        """记录一步执行"""
        g = self.lift(state)
        g_next = self.lift(next_state)

        self._g_hist.append(g)
        self._u_hist.append(action)
        self._g_next_hist.append(g_next)
        self._reward_hist.append(reward)


# ═══ 基准 ═══
def benchmark():
    print("═══ Koopman MPC 基准 ═══\n")

    mpc = KoopmanMPC(state_dim=6, n_obs=36, action_dim=4, horizon=5)
    import time

    # 模拟执行任务: 抓取物体
    # 状态: [位置误差x, 位置误差y, 力, 速度, 目标距离, 稳定度]
    state = np.array([0.5, -0.3, 0.0, 0.1, 0.8, 0.0])
    target = np.array([0.0, 0.0, 0.2, 0.0, 0.0, 1.0])

    # 速度对比
    t_pid = []
    t_mpc = []
    for _ in range(500):
        mpc.use_koopman = False
        t0 = time.time()
        u_pid = mpc.compute_action(state, target, dt=0.02)
        t_pid.append((time.time() - t0) * 1e6)

        mpc.use_koopman = True
        t0 = time.time()
        u_mpc = mpc.compute_action(state, target, dt=0.02)
        t_mpc.append((time.time() - t0) * 1e6)

    print(f"  PID:  {np.mean(t_pid):.0f}μs")

    # 模拟100步执行 → 在线学习
    track = []
    s = state.copy()
    for step in range(100):
        mpc.use_koopman = True
        u = mpc.compute_action(s, target)
        # 模拟动力学 (简单的阻尼)
        s_next = s + np.array([-0.1*s[0], -0.1*s[1], 0.05*u[2], 0.02*u[3], -0.05, 0.02])
        s_next = np.clip(s_next, -2, 2)
        reward = -np.linalg.norm(s_next - target)
        mpc.log_execution_step(s, u, s_next, reward)
        s = s_next
        track.append(float(np.linalg.norm(s - target)))

        if step % 20 == 0 and step > 0:
            mpc.learn_dmd()

    print(f"  误差(初始→最终): {track[0]:.3f} → {track[-1]:.3f}")
    print(f"  收敛: {'✅ 已收敛' if track[-1] < 0.15 else '→ 收敛中'}")

    # 比较: 固定PID的效果
    mpc.use_koopman = False
    s = state.copy()
    track_pid = []
    for step in range(100):
        u = mpc.compute_action(s, target)
        s = s + np.array([-0.1*s[0], -0.1*s[1], 0.05*u[2], 0.02*u[3], -0.05, 0.02])
        s = np.clip(s, -2, 2)
        track_pid.append(float(np.linalg.norm(s - target)))

    print(f"\n  Koopman MPC vs 固定PID (100步):")
    print(f"    PID:      误差{track_pid[0]:.3f}→{track_pid[-1]:.3f}")
    print(f"    Koopman:  误差{track[0]:.3f}→{track[-1]:.3f}")
    print(f"    {'✅ Koopman自适应控制优于固定PID' if track[-1] < track_pid[-1] else '→ PID更好(Koopman未充分训练)'}")

    # 学习后的 K 矩阵特征分析
    eigenvalues = np.linalg.eigvals(mpc.K)
    print(f"\n  Koopman K 谱分析:")
    print(f"    最大特征值: {np.max(np.abs(eigenvalues)):.4f} ({'稳定' if np.max(np.abs(eigenvalues)) < 1.0 else '不稳定'})")
    print(f"    主导模态数: {np.sum(np.abs(eigenvalues) > 0.5)}")

    print(f"\n  ✅ Koopman MPC — 在线学习, 自适应控制")


if __name__ == "__main__":
    benchmark()
