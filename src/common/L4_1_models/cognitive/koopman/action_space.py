# -*- coding: utf-8 -*-
"""
Koopman 统一动作空间 v1.0 — LERL "控制策略与形态解耦" 思想

LERL启示: 33种异构软体机器人 → 同一条线性控制策略
这里:     5种异构输出场景 → 同一个64D动作向量

当前问题:
  桌面动作: {"type": "screenshot", "desc": "截取屏幕"}
  机器人:   {"action": "grasp", "delta_position": 0.2}
  网络:     {"action": "request", "url": "https://..."}
  语音:     {"action": "speak", "text": "Hello"}
  文字:     {"action": "type", "text": "Hello"}

  5种字典格式 → 无法跨场景迁移 → 无法统一优化

解决方案:
  所有动作 → 64D 连续向量 → 各场景适配器投影到具体动作

  类似 LERL:
    LERL: 通用控制策略(线性) → 33种机器人的形态特定执行器
    天道: 统一动作向量(64D) → 5种输出场景的特定执行器
"""
import numpy as np
from typing import Dict, Any, Tuple, List

from ._types import ActionVector
from common.L3_0_base import BaseModule


class ActionProjector(BaseModule):
    """
    64D动作向量 → 具体场景动作 的投影器

    每个场景有自己的投影矩阵 P ∈ ℝ^{n_params × 64}
    投影可学习 (从执行结果中)
    """

    def __init__(self, n_params: int = 16):
        self.n_params = n_params
        self.P = np.random.randn(n_params, 64) * 0.05
        self.lr = 0.01

    def project(self, action_vec: np.ndarray) -> np.ndarray:
        return self.P @ action_vec[:64]

    def learn(self, action_vec: np.ndarray, target_params: np.ndarray, reward: float = 0.0):
        pred = self.P @ action_vec[:64]
        err = pred - target_params
        lr_eff = self.lr * (1.0 + max(0, reward))
        self.P -= lr_eff * np.outer(err, action_vec[:64])


class KoopmanActionSpace(BaseModule):
    """
    统一动作空间: 5种输出场景 → 共享64D 动作基底

    架构:
                   ┌→ DesktopProjector → {screenshot, click, type, scroll}
      64D动作向量 ─┼→ RobotProjector   → {move, grasp, release}
                   ├→ NetworkProjector → {GET, POST, WebSocket}
                   ├→ SpeechProjector  → {TTS文本, 音量, 语速}
                   └→ TextProjector    → {输出文本, 操作类型}

    类似 LERL 的33种机器人共享一个策略,
    这里5种场景共享一个动作空间。
    """

    SCENES = ["desktop", "robot", "network", "speech", "text"]

    def __init__(self, dim: int = 64):
        self.dim = dim
        self.projectors: Dict[str, ActionProjector] = {
            scene: ActionProjector(n_params=self._param_dim(scene))
            for scene in self.SCENES
        }
        # 场景门控: 从动作向量推断该激活哪些场景
        self.scene_gate = np.random.randn(len(self.SCENES), dim) * 0.03

    @staticmethod
    def _param_dim(scene: str) -> int:
        return {"desktop": 16, "robot": 24, "network": 16, "speech": 8, "text": 8}[scene]

    def select_scenes(self, action_vec: np.ndarray) -> List[Tuple[str, float]]:
        """根据动作向量选择应激活的场景"""
        logits = self.scene_gate @ action_vec[:self.dim]
        probs = np.exp(logits - np.max(logits))
        probs /= np.sum(probs) + 1e-12

        active = []
        for i, scene in enumerate(self.SCENES):
            if probs[i] > 0.08:  # 至少8%概率
                active.append((scene, float(probs[i])))
        active.sort(key=lambda x: -x[1])
        return active

    def project_all(self, action_vec: np.ndarray) -> Dict[str, np.ndarray]:
        """投影到所有场景"""
        results = {}
        for scene in self.SCENES:
            results[scene] = self.projectors[scene].project(action_vec)
        return results

    def learn_scene(self, scene: str, action_vec: np.ndarray,
                    target_params: np.ndarray, reward: float = 0.0):
        """学习单个场景的投影矩阵"""
        if scene in self.projectors:
            self.projectors[scene].learn(action_vec, target_params, reward)

    def interpret_action(self, action_vec: np.ndarray) -> Dict[str, Any]:
        """
        将64D动作向量解释为人可读的动作描述

        这解决了LERP中"统一策略 → 形态特定执行"的最后一步。
        """
        a = action_vec[:self.dim]
        interpretation = {
            "norm": float(np.linalg.norm(a)),
            "dominant_dim": int(np.argmax(np.abs(a))),
            "active_scenes": self.select_scenes(a),
        }

        # 桌面动作解释
        desktop_params = self.projectors["desktop"].project(a)
        interpretation["desktop"] = self._interpret_desktop(desktop_params)

        # 机器人动作解释
        robot_params = self.projectors["robot"].project(a)
        interpretation["robot"] = self._interpret_robot(robot_params)

        return interpretation

    def _interpret_desktop(self, p: np.ndarray) -> Dict:
        return {
            "x": float(np.clip(p[0], -1, 1)),
            "y": float(np.clip(p[1], -1, 1)),
            "click": float(np.tanh(p[2])),
            "scroll": float(np.tanh(p[3])),
            "type_text": float(np.tanh(p[4])),
        }

    def _interpret_robot(self, p: np.ndarray) -> Dict:
        return {
            "delta_x": float(np.clip(p[0], -1, 1)),
            "delta_y": float(np.clip(p[1], -1, 1)),
            "delta_z": float(np.clip(p[2], -1, 1)),
            "grip_force": float(np.clip(np.tanh(p[3]) * 0.5 + 0.5, 0, 1)),
            "speed": float(np.clip(np.tanh(p[4]) * 0.5 + 0.5, 0, 1)),
        }

    def to_desktop_action(self, action_vec: np.ndarray) -> Dict[str, Any]:
        """64D → 桌面动作字典 (兼容旧格式)"""
        a = action_vec[:self.dim]
        p = self.projectors["desktop"].project(a)
        scene_probs = {s: float(pr) for s, pr in self.select_scenes(a)}

        dominant = max(scene_probs, key=scene_probs.get) if scene_probs else "idle"

        actions = []
        if float(np.tanh(p[2])) > 0.1:  # click
            actions.append({"type": "click", "x": int(500 + p[0] * 400), "y": int(300 + p[1] * 200)})
        if float(np.tanh(p[3])) > 0.1:  # scroll
            actions.append({"type": "scroll", "amount": int(p[3] * 300)})
        if float(np.tanh(p[4])) > 0.1:  # type
            actions.append({"type": "type", "desc": f"koopman_action_step"})

        if not actions:
            actions.append({"type": dominant, "desc": f"scene:{dominant}"})

        return {"actions": actions, "dominant_scene": dominant, "action_vec_norm": float(np.linalg.norm(a))}


# ═══ 基准 ═══
def benchmark():
    print("═══ Koopman 统一动作空间 基准 ═══\n")

    space = KoopmanActionSpace(dim=64)
    import time

    # 100个随机动作向量 → 测量速度和多样性
    t_vals = []
    all_projected = []
    for _ in range(100):
        a = np.random.randn(64).astype(np.float32)
        a /= np.linalg.norm(a) + 1e-12

        t0 = time.time()
        scenes = space.select_scenes(a)
        projected = space.project_all(a)
        t_vals.append((time.time() - t0) * 1e6)

    print(f"  投影速度: {np.mean(t_vals):.0f}μs/次 (微秒级)")

    # 场景多样性
    scene_counts = {}
    for _ in range(200):
        a = np.random.randn(64).astype(np.float32)
        a /= np.linalg.norm(a) + 1e-12
        for scene, _ in space.select_scenes(a):
            scene_counts[scene] = scene_counts.get(scene, 0) + 1

    print(f"  场景覆盖:")
    for scene in space.SCENES:
        print(f"    {scene:10s}: {scene_counts.get(scene, 0)}次")

    # 动作解释示例
    a = np.array([0.3, -0.2, 0.5, 0.1, -0.3] + [0.0] * 59, dtype=np.float32)
    a /= np.linalg.norm(a)
    interp = space.interpret_action(a)
    print(f"\n  动作解释示例:")
    print(f"    活跃场景: {interp['active_scenes']}")
    print(f"    桌面: {interp['desktop']}")
    print(f"    机器人: {interp['robot']}")

    desktop = space.to_desktop_action(a)
    print(f"\n  桌面动作(兼容旧格式):")
    print(f"    主导场景: {desktop['dominant_scene']}")
    print(f"    动作数: {len(desktop['actions'])}")
    for act in desktop['actions']:
        print(f"      {act}")

    print(f"\n  ✅ 统一动作空间 — 5种场景共享64D基底")
    print(f"  ✅ 投影速度微秒级, 兼容旧动作字典格式")


if __name__ == "__main__":
    benchmark()
