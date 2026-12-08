# -*- coding: utf-8 -*-
"""
世界模型 KAN 可解释预测后端 — Phase 10-补丁24-落点1（KAN 方案转正）

KAN 方案落点1（最有价值，与语言质量解耦）：把世界模型"状态→下一状态"的转移
从硬编码规则/黑盒 JEPA 升级为**可解释样条预测函数**——每条状态维度的转移规律
用样条曲线表达，可读"什么状态下动作导致什么变化"。

复用不重造：
  - KANLayer（脑干专项自实现最小 B-spline 样条层，纯 numpy 零依赖）——每输出维
    一条样条函数（in_dim = 状态维 + 动作编码维）
  - 动作归一化复用 _RuleWorldModel._normalize_action 语义（int/str/dict → 动作 id）

设计：
  - predict_next(state, action) → next_state (state_dim,)：8 维小状态 = KAN 舒适区
  - fit(states, actions, next_states)：轻量梯度下降拟合转移对（数据可来自规则转移
    生成/真实物理帧对）
  - explain()：每输出维×每输入维的样条控制点曲线 = 可解释转移规律

L8：输入异常/未拟合 → 返回 None 或原样，不 crash。
L13：get_activation_report 报告状态/训练统计/样条可解释输出。
补丁方法论：本文件为新补丁模块；WorldModelGateway 接线 ≤5 行（配置驱动 kan_backend）。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from common.L2_0_tools.modeling.kan_layer import KANLayer

logger = logging.getLogger("KanWorldModelBackend")

# 动作类型（与 _RuleWorldModel._normalize_action 语义对齐，KAN 用归一化标量编码）
_ACTION_TYPES = ("tap", "move", "drag", "type", "wait", "look", "think")


def _normalize_action(action: Any) -> float:
    """动作 → [0,1] 标量编码（未知动作 → 0.0，L8 不 crash）"""
    if isinstance(action, (int, np.integer)):
        return float(action) / 10.0
    if isinstance(action, (float, np.floating)):
        return float(action)
    if isinstance(action, str):
        a = action.lower().strip()
        for i, name in enumerate(_ACTION_TYPES):
            if name in a:
                return (i + 1) / float(len(_ACTION_TYPES))
        return 0.0
    if isinstance(action, dict):
        for i, name in enumerate(_ACTION_TYPES):
            if action.get("action") == name or action.get("type") == name:
                return (i + 1) / float(len(_ACTION_TYPES))
        return 0.0
    return 0.0


class KanWorldModelBackend:
    """世界模型 KAN 可解释预测后端（每输出维一条样条函数）"""

    def __init__(self, state_dim: int = 8, n_grid: int = 8,
                 seed: int = 42) -> None:
        self.state_dim = max(2, int(state_dim))
        self.n_grid = max(3, int(n_grid))
        self.in_dim = self.state_dim + 1  # 状态 + 动作编码
        self.layers: List[KANLayer] = [
            KANLayer(in_dim=self.in_dim, n_grid=self.n_grid, seed=seed + i)
            for i in range(self.state_dim)
        ]
        self._fitted = False
        self._fit_report: Optional[Dict[str, float]] = None
        logger.info("世界模型 KAN 后端激活: state_dim=%d n_grid=%d (每输出维一条样条)",
                    self.state_dim, self.n_grid)

    def _encode(self, state: Any, action: Any) -> np.ndarray:
        """状态 (N,state_dim) + 动作 → 输入特征 (N, state_dim+1)"""
        s = np.asarray(state, dtype=np.float64)
        if s.ndim == 1:
            s = s.reshape(1, -1)
        s = np.clip(s, 0.0, 1.0)[:, : self.state_dim]
        if s.shape[1] < self.state_dim:  # 补零对齐（L8 宽容输入）
            pad = np.zeros((s.shape[0], self.state_dim - s.shape[1]))
            s = np.concatenate([s, pad], axis=1)
        a = np.full((s.shape[0], 1), _normalize_action(action))
        return np.concatenate([s, a], axis=1)

    def predict_next(self, state: Any, action: Any) -> Optional[np.ndarray]:
        """预测下一状态 (state_dim,)；输入异常 → None（L8）"""
        try:
            x = self._encode(state, action)  # (N, in_dim)
            outs = [layer.predict(x) for layer in self.layers]  # 各 (N,)
            return np.clip(np.stack(outs, axis=-1), 0.0, 1.0)[0]  # (state_dim,)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("世界模型 KAN 预测失败(降级): %s", e)
            return None

    def fit(self, states: Any, actions: Any, next_states: Any,
            lr: float = 0.05, iters: int = 200) -> Dict[str, float]:
        """轻量拟合转移对：每输出维独立拟合其样条函数

        数据可来自规则转移生成（模拟对，标注）或真实物理帧对（补丁10 数据流）。
        actions 支持 list（逐个归一化）或单值——与 predict 编码一致（关键）。
        """
        import numpy as np
        s = np.asarray(states, dtype=np.float64)
        n = np.asarray(next_states, dtype=np.float64)
        if s.ndim == 1:
            s = s.reshape(1, -1)
            n = n.reshape(1, -1)
        s = np.clip(s, 0.0, 1.0)[:, : self.state_dim]
        if isinstance(actions, (list, tuple)) and len(actions) == len(s):
            a_vec = np.array([_normalize_action(a) for a in actions])
        else:
            a_vec = np.full(len(s), _normalize_action(actions))
        x = np.concatenate([s, a_vec[:, None]], axis=1)  # (N, in_dim)
        losses: List[float] = []
        for i, layer in enumerate(self.layers):
            rep = layer.fit(x, n[:, i], lr=lr, iters=iters)
            losses.append(rep["loss_last"])
        self._fitted = True
        self._fit_report = {"loss_mean_last": float(np.mean(losses)),
                            "n_samples": int(len(s))}
        return self._fit_report

    def explain(self) -> Dict[str, Any]:
        """可解释输出：每输出维×每输入维的样条控制点曲线"""
        return {
            "state_dim": self.state_dim,
            "in_dim": self.in_dim,
            "per_output_dim": [layer.explain() for layer in self.layers],
            "fitted": self._fitted,
            "fit_report": self._fit_report,
        }

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "KanWorldModelBackend (Phase 10-补丁24-落点1)",
            "ok": True,
            "state_dim": self.state_dim,
            "n_grid": self.n_grid,
            "fitted": self._fitted,
            "fit_report": self._fit_report,
        }


def build_kan_backend(cfg: Dict[str, Any]) -> Optional[KanWorldModelBackend]:
    """配置驱动工厂（WorldModelGateway 接线入口，L8 失败返回 None）"""
    try:
        kcfg = (cfg or {}).get("kan_backend", {}) or {}
        if not bool(kcfg.get("enabled", False)):
            return None
        return KanWorldModelBackend(state_dim=int(kcfg.get("state_dim", 8)),
                                    n_grid=int(kcfg.get("grid", 8)),
                                    seed=int(kcfg.get("seed", 42)))
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("世界模型 KAN 后端构建失败(降级): %s", e)
        return None


__all__ = ["KanWorldModelBackend", "build_kan_backend"]
