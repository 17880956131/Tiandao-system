# -*- coding: utf-8 -*-
"""P278 §6.4 步骤② — 工具调用轨迹语料读取端：把只写账本变为可采样的训练数据源

文档依据（docs/validation/P278_工具调用与智能体优化双端专项文档.md）：
  - §6.4 步骤②「构造工具调用轨迹数据 → SFT → 以任务完成度为可验证奖励做 RLVR」
    ——`ToolTrajectoryRecorder` 已落地**写端**（轨迹落盘 + 可验证奖励回灌）；
    本模块补**读端**，闭合「只写不读」的数据前置回路：账本 → 门控池 → 可采样
    (state/thought/action/observation/reward) 训练样本。SFT / RLVR 训练本身仍走
    §6.4 训练链路，**不在此自动执行**。
  - §七 外部交互轨迹 = (state, thought, action=tool_call(参数), observation) × N
    ——本模块即该账本的读取/采样实现。

数据流（只读，绝不修改账本，亦不干预任何生成/训练链路）：
  data/training_cache/tool_trajectory.jsonl（ToolTrajectoryRecorder 写）
    → 逐行解析 → 去重(id) → 奖励/成功门控 → 有界语料池
    → sample() / sample_sft() / reward_stats()（供离线构造 SFT 样本与 RLVR 奖励统计）

硬约束（对齐 P278 §8.5「配置驱动、默认关、零回归」）：
  - 默认关：configs/model/cognitive/tool_trajectory_corpus.yaml enabled=false → 不读盘、不采样（零成本）
  - 配置驱动：开关/账本路径/池上限/奖励门/成功门全部走配置，不硬编码
  - L8：账本缺失/损坏/解析失败 → 空池启动，绝不抛异常
  - 诚实边界：只读消费，不改账本、不跑训练（训练仍由 §6.4 链路负责）
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import json
import logging
import os
import random
from typing import Any, Dict, Iterator, List, Optional

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("ToolTrajectoryCorpus")

try:
    import yaml  # 配置驱动（L8：缺 yaml 用缺省）
except Exception as e:  # noqa: BLE001
    logger.warning("tool_trajectory_corpus 执行失败: %s", e)
    yaml = None

_DEFAULT_PATH = path_canon.canonicalize("data/cache/tool_trajectory.jsonl")


def _load_config() -> Dict[str, Any]:
    try:
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))
        path = os.path.join(root, "configs", "tool_trajectory_corpus.yaml")
        # P327: 优先走配置路由（配置文件已迁移到 configs/cognitive/）；
        # 路由不可用时用根目录降级路径（L8 自护，不崩）。
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            _routed = _get_cfg("tool_trajectory_corpus", required=False)
            if _routed:
                path = _routed
        except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
            logger.debug("_load_config 执行失败: %s", e)
        if os.path.exists(path) and yaml is not None:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("tool_trajectory_corpus", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("工具轨迹语料配置加载失败(用缺省): %s", e)
    return {}


class ToolTrajectoryCorpus(BaseSingleton):
    """工具调用轨迹账本（ToolTrajectoryRecorder 写）→ 有界可采样语料池

    读端与写端同构：`ToolTrajectoryRecorder` 落盘的四元 + 可验证奖励，
    在此被读回、门控、采样，供 §6.4 离线构造 SFT 样本与 RLVR 奖励统计。
    """

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = bool(cfg.get("enabled", False))
        rel = cfg.get("path", _DEFAULT_PATH)
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))
        self.path = rel if os.path.isabs(rel) else os.path.join(root, rel)
        self.max_pool = int(cfg.get("max_pool", 5000))
        # 奖励门：只保留 reward >= min_reward 的轨迹（默认 0.0 = 全收）
        self.min_reward = float(cfg.get("min_reward", 0.0))
        # 成功门：true 时只保留 ok=True 的轨迹（默认 false）
        self.success_only = bool(cfg.get("success_only", False))
        self._pool: List[Dict[str, Any]] = []
        self._seen: set = set()
        self._stats: Dict[str, int] = {
            "load": 0, "skipped_bad": 0, "rejected_reward": 0,
            "rejected_ok": 0, "rejected_dup": 0, "samples": 0,
        }
        self._load_pool()

    def _load_pool(self) -> None:
        """账本 → 门控语料池（L8：任何异常 → 空池启动，绝不抛）"""
        if not self.ok:
            return
        try:
            if not os.path.exists(self.path):
                logger.info("工具轨迹账本不存在(空池启动): %s", self.path)
                return
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError as e:
                        logger.warning("_load_pool 执行失败: %s", e)
                        self._stats["skipped_bad"] += 1
                        continue
                    if not isinstance(obj, dict):
                        self._stats["skipped_bad"] += 1
                        continue
                    rid = str(obj.get("id", "")).strip()
                    if rid and rid in self._seen:
                        self._stats["rejected_dup"] += 1
                        continue
                    try:
                        reward = float(obj.get("reward", 0.0))
                    except (TypeError, ValueError) as e:
                        logger.warning("_load_pool 执行失败: %s", e)
                        reward = 0.0
                    if reward < self.min_reward:
                        self._stats["rejected_reward"] += 1
                        continue
                    if self.success_only and not bool(obj.get("ok", False)):
                        self._stats["rejected_ok"] += 1
                        continue
                    if rid:
                        self._seen.add(rid)
                    self._pool.append(obj)
            # 池上限：超限丢最旧（与自生成语料池一致）
            if len(self._pool) > self.max_pool:
                self._pool = self._pool[-self.max_pool:]
            self._stats["load"] = len(self._pool)
            logger.info("工具轨迹语料池加载: %d 条 (%s)", len(self._pool), self.path)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("工具轨迹语料池加载失败(空池启动): %s", str(e)[:80])

    # ── 采样接口 ──

    def sample(self) -> Optional[Dict[str, Any]]:
        """随机取一条轨迹记录（原始四元 + 奖励）；池空/关 → None（L8）"""
        if not self.ok or not self._pool:
            return None
        self._stats["samples"] += 1
        return random.choice(self._pool)

    def sample_sft(self) -> Optional[Dict[str, Any]]:
        """取一条 SFT 形状样本（context → tool_call 目标），供离线构造训练对

        形状：{"context": state, "thought": thought,
               "target": '{"tool": ..., "args": ...}',
               "reward": r, "ok": bool, "id": ...}
        池空/关 → None（L8）。目标渲染为工具调用 JSON（args 若为截断预览则原样保留，
        保持与写端落盘形态诚实一致）。
        """
        rec = self.sample()
        if not rec:
            return None
        act = rec.get("action") if isinstance(rec.get("action"), dict) else {}
        tool = str(act.get("tool", ""))
        args = act.get("args", {})
        try:
            target = json.dumps({"tool": tool, "args": args}, ensure_ascii=False)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("sample_sft 执行失败: %s", e)
            target = str({"tool": tool, "args": args})
        return {
            "context": str(rec.get("state", "")),
            "thought": str(rec.get("thought", "")),
            "target": target,
            "reward": rec.get("reward", 0.0),
            "ok": bool(rec.get("ok", False)),
            "id": str(rec.get("id", "")),
        }

    def iter_records(self) -> Iterator[Dict[str, Any]]:
        """遍历当前池内轨迹（离线构造数据集用，只读快照）"""
        return iter(list(self._pool))

    # ── 统计 / 审计 ──

    def reward_stats(self) -> Dict[str, Any]:
        """可验证奖励统计（RLVR 奖励整形与账本审计读回）

        count/mean/success_rate + 按工具、按来源分布。池空 → 零值（L8）。
        """
        n = len(self._pool)
        if n == 0:
            return {"count": 0, "mean": None, "success_rate": None,
                    "by_tool": {}, "by_source": {}}
        total = 0.0
        ok_cnt = 0
        by_tool: Dict[str, int] = {}
        by_source: Dict[str, int] = {}
        for r in self._pool:
            try:
                total += float(r.get("reward", 0.0))
            except (TypeError, ValueError) as e:
                logger.warning("reward_stats 执行失败: %s", e)
            if r.get("ok"):
                ok_cnt += 1
            act = r.get("action") if isinstance(r.get("action"), dict) else {}
            tool = str(act.get("tool", ""))
            if tool:
                by_tool[tool] = by_tool.get(tool, 0) + 1
            src = str(r.get("source", ""))
            by_source[src] = by_source.get(src, 0) + 1
        return {
            "count": n,
            "mean": round(total / n, 6),
            "success_rate": round(ok_cnt / n, 6),
            "by_tool": by_tool,
            "by_source": by_source,
        }

    @property
    def size(self) -> int:
        return len(self._pool)

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "ToolTrajectoryCorpus (P278 §6.4 工具轨迹语料读端)",
            "activation": {"ok": self.ok, "error": None},
            "config": {
                "enabled": self.ok, "path": self.path, "max_pool": self.max_pool,
                "min_reward": self.min_reward, "success_only": self.success_only,
            },
            "pool_size": len(self._pool),
            "reward_stats": self.reward_stats(),
            "stats": dict(self._stats),
        }


__all__ = ["ToolTrajectoryCorpus"]

