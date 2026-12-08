# -*- coding: utf-8 -*-
"""P278 §6.4 步骤② — 工具调用轨迹记录：交互轨迹落盘可审计 + 可验证奖励回灌

文档依据（docs/validation/P278_工具调用与智能体优化双端专项文档.md）：
  - §6.4 步骤②「构造工具调用轨迹数据 → SFT → 以任务完成度为可验证奖励做 RLVR」
    ——本模块完成其中"构造工具调用轨迹数据"与"采集可验证奖励信号"两步的
    代码层落点（SFT / RLVR 训练本身仍走 §6.4 训练链路，不在此自动执行）。
  - §七 外部交互轨迹 = (state, thought, action=tool_call(参数), observation) × N
    ——本模块即该"喂给模型的账本"的落盘实现。

数据流（旁路，绝不改变工具桥接行为）：
  工具桥接（tool_call_patch / tool_script_patch）执行每步工具后
    → record_tool_call_step(state, thought, action, observation)
    → 轻量截断 → append tool_trajectory.jsonl（可审计）
    → UtilitySignal.record(reward, source="tool_outcome")（可验证奖励回灌）

硬约束（对齐 P278 §8.5「配置驱动、默认关、零回归」）：
  - 默认关：configs/model/cognitive/tool_trajectory_recorder.yaml enabled=false → 记录为纯空操作
  - 配置驱动：开关/落盘路径/截断上限/信号源名全部走配置，不硬编码
  - L8：任何异常不阻塞生成链路（record_tool_call_step 恒不抛，恒返回 bool）
  - 复用不重造：奖励信号复用 UtilitySignal（自然选择目标函数涌现专项）；
    落盘/单例/配置加载复用 ExperienceRecorder 既有范式
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import hashlib
import json
import logging
import os
import time
from typing import Any, Dict, Optional

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("ToolTrajectoryRecorder")

try:
    import yaml  # 配置驱动（L8：缺 yaml 用缺省）
except Exception as e:  # noqa: BLE001
    logger.warning("tool_trajectory_recorder 执行失败: %s", e)
    yaml = None

_DEFAULT_PATH = path_canon.canonicalize("data/cache/tool_trajectory.jsonl")


def _load_config() -> Dict[str, Any]:
    try:
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))
        path = os.path.join(root, "configs", "tool_trajectory_recorder.yaml")
        # P327: 优先走配置路由（配置文件已迁移到 configs/cognitive/）；
        # 路由不可用时用根目录降级路径（L8 自护，不崩）。
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            _routed = _get_cfg("tool_trajectory_recorder", required=False)
            if _routed:
                path = _routed
        except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
            logger.debug("_load_config 执行失败: %s", e)
        if os.path.exists(path) and yaml is not None:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("tool_trajectory_recorder", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("工具轨迹配置加载失败(用缺省): %s", e)
    return {}


def _bounded(value: Any, limit: int) -> Any:
    """轻量截断：未超限则原样保留；超限则存预览（防大结果撑爆轨迹文件）"""
    try:
        s = json.dumps(value, ensure_ascii=False, default=str)
    except Exception as e:  # noqa: BLE001
        logger.warning("_bounded 执行失败: %s", e)
        s = str(value)
    if len(s) <= limit:
        return value
    return {"truncated": True, "preview": s[:limit]}


def _obs_ok(observation: Any) -> bool:
    """可验证结果判定：工具执行结果无 error 标记 → 成功（环境可验证，非人工常数）"""
    if isinstance(observation, dict):
        return "error" not in observation
    return True


class ToolTrajectoryRecorder(BaseSingleton):
    """工具调用交互轨迹：(state, thought, action, observation) → 落盘 + 奖励回灌"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = bool(cfg.get("enabled", False))
        rel = cfg.get("path", _DEFAULT_PATH)
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))
        self.path = rel if os.path.isabs(rel) else os.path.join(root, rel)
        self.signal_source = str(cfg.get("signal_source", "tool_outcome"))
        self.max_state = int(cfg.get("max_state", 200))
        self.max_thought = int(cfg.get("max_thought", 500))
        self.max_obs = int(cfg.get("max_obs", 500))
        self._stats: Dict[str, int] = {
            "recorded": 0, "signal_failed": 0, "record_failed": 0,
        }

    # ── 主接口 ──

    def record_step(self, source: str, state: str, thought: str,
                    tool_name: str, args: Any, observation: Any,
                    round_index: int = 0,
                    reward: Optional[float] = None) -> bool:
        """记录一步工具调用轨迹

        L8：任何异常不阻塞调用方（返回 False 即视为未记录）。
        Returns: 是否成功落盘
        """
        if not self.ok or not tool_name:
            return False
        ok = _obs_ok(observation)
        if reward is None:
            reward = 1.0 if ok else 0.0
        reward = max(0.0, min(1.0, float(reward)))
        # [自然选择目标函数涌现专项] 可验证奖励回灌：复用 UtilitySignal 信号池
        # （失败不影响落盘；source 由配置驱动，默认 tool_outcome）
        try:
            from common.L4_0_engines.cognitive.utility_signal import UtilitySignal
            _us = UtilitySignal.get_instance()
            if _us is not None:
                _us.record(reward, source=self.signal_source)
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["signal_failed"] += 1
            logger.debug("工具轨迹奖励回灌失败(跳过): %s", str(e)[:80])
        record = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": str(source or ""),
            "round": int(round_index),
            "state": str(state or "")[:self.max_state],
            "thought": str(thought or "")[:self.max_thought],
            "action": {"tool": str(tool_name), "args": _bounded(args, self.max_obs)},
            "observation": _bounded(observation, self.max_obs),
            "reward": reward,
            "ok": ok,
            "id": hashlib.md5(
                (f"{source}|{tool_name}|{round_index}|"
                 f"{str(state)[:200]}|{str(observation)[:200]}").encode("utf-8")
            ).hexdigest()[:12],
        }
        if self._append_disk(record):
            self._stats["recorded"] += 1
            return True
        self._stats["record_failed"] += 1
        return False

    def _append_disk(self, record: Dict[str, Any]) -> bool:
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            return True
        except Exception as e:  # noqa: BLE001 — L8 落盘失败不阻塞
            logger.debug("工具轨迹落盘失败(继续): %s", str(e)[:80])
            return False

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "ToolTrajectoryRecorder (P278 §6.4 工具调用轨迹)",
            "activation": {"ok": self.ok, "error": None},
            "config": {"enabled": self.ok, "path": self.path,
                       "signal_source": self.signal_source},
            "stats": dict(self._stats),
        }


def record_tool_call_step(source: str, state: str, thought: str,
                          tool_name: str, args: Any, observation: Any,
                          round_index: int = 0,
                          reward: Optional[float] = None) -> bool:
    """工具桥接旁路钩子：恒不抛（L8），默认关时为零成本空操作

    供 tool_call_patch / tool_script_patch 在每步工具执行后调用。
    """
    try:
        rec = ToolTrajectoryRecorder.get_instance()
        if rec is None:
            return False
        return rec.record_step(source=source, state=state, thought=thought,
                               tool_name=tool_name, args=args,
                               observation=observation, round_index=round_index,
                               reward=reward)
    except Exception as e:  # noqa: BLE001 — L8
        logger.debug("工具轨迹记录跳过: %s", str(e)[:80])
        return False


__all__ = ["ToolTrajectoryRecorder", "record_tool_call_step"]

