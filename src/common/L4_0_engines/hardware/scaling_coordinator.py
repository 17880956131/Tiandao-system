# -*- coding: utf-8 -*-
"""P511 Phase 4 —— 算力增加→自动扩容协调器

单一协调器统一产出扩容决策并分发三个目标：
  ① 模型侧维度/层数目标倍率（dim_growth_ratio）——供下次装配/训练读取
  ② 脑区运行时激活率目标（activation_rate）
  ③ 脑区组队率目标（team_up_rate，装配期，联动 P502 组队/显存预算）

设计约束（P372/P145/P363）：
  - 系统层（configs/systems/adaptive_device.yaml 的 scaling 段）存档位阈值与每档幅度；
  - 本模块（L4_0_engines/hardware/）只做档位判定、扩容决策、目标分发、状态落盘；
  - 不直接改模型代码、不触发训练/推理，产物是 data/state/scaling_decision.json，
    由装配期/训练期读取（未来服务器扩容预置），不在运行中突变已加载权重。

复用 Phase 1 机制：调用方（scripts/adaptive_watchdog.py）已完成版本 diff 与能力门，
本协调器接收 old/new 能力快照（dict），做档位判定与 diff，不重写探测逻辑。
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

logger = logging.getLogger("P511-scal")

# 统一日志前缀（真实日志实证锚点）
LOG_TAG = "[P511-scal]"


@dataclass
class CapabilitySnapshot:
    """硬件能力快照（轻量、无 torch 依赖，由调用方在隔离子进程中探测后注入）。"""
    vram_gb: float = 0.0          # 单卡总显存（GB）
    gpu_count: int = 0           # 可见计算卡数量
    device_type: str = "unknown"  # xpu / cuda / cpu
    probed_at: float = field(default_factory=time.time)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "CapabilitySnapshot":
        d = d or {}
        return cls(
            vram_gb=float(d.get("vram_gb", 0.0) or 0.0),
            gpu_count=int(d.get("gpu_count", 0) or 0),
            device_type=str(d.get("device_type", "unknown") or "unknown"),
            probed_at=float(d.get("probed_at", time.time()) or time.time()),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ScalingDecision:
    """扩容决策产物（落盘到 data/state/scaling_decision.json）。"""
    old_tier: str
    new_tier: str
    tier_rose: bool
    targets: Dict[str, float]      # dim_growth_ratio / activation_rate / team_up_rate
    old_snapshot: Dict[str, Any]
    new_snapshot: Dict[str, Any]
    decided_at: float = field(default_factory=time.time)
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ScalingCoordinator:
    """算力扩容协调器（单一入口，P511 Phase 4）。

    用法（通常由 watchdog/main 装配期调用）：
        coord = ScalingCoordinator()
        decision = coord.run(old_snapshot_dict, new_snapshot_dict)
        # decision is None 表示档位未上升（不扩容）
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None,
                 project_root: Optional[str] = None):
        # P363：配置走 config_router；允许注入 config（测试/独立调用）
        self._cfg = config
        self._root = project_root or self._detect_root()
        if self._cfg is None:
            self._cfg = self._load_config()

        scaling = self._cfg or {}
        self._enabled = bool(scaling.get("enabled", True))
        self._tiers: List[Dict[str, Any]] = list(scaling.get("tiers", []) or [])
        self._targets: Dict[str, Dict[str, float]] = dict(
            scaling.get("targets", {}) or {})
        self._decision_file = scaling.get(
            "decision_file", "data/state/scaling_decision.json")
        self._snapshot_file = scaling.get(
            "snapshot_file", "data/state/scaling_snapshot.json")

    # ── 配置/路径 ──────────────────────────────────────────────
    @staticmethod
    def _detect_root() -> str:
        # scaling_coordinator.py 在 src/common/L4_0_engines/hardware/
        # here = hardware/；向上 4 层即项目根：
        #   hardware → L4_0_engines → common → src → <root>
        here = os.path.dirname(os.path.abspath(__file__))
        return os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.dirname(here))))

    def _load_config(self) -> Dict[str, Any]:
        """P363：走 config_router 加载 adaptive_device.scaling 段。"""
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config("adaptive_device", required=False) or {}
            return (cfg.get("adaptive_device", {}) or {}).get("scaling", {}) or {}
        except Exception as e:  # noqa: BLE001 — 配置缺失不阻断，降级为 disabled
            logger.warning("%s 配置加载失败，扩容链禁用：%s", LOG_TAG, e)
            return {}

    def _canon(self, rel_path: str) -> str:
        """P382：数据路径走 path_canon.canonicalize()。"""
        try:
            from common.L5_0_core.path_canon import path_canon
            return path_canon.canonicalize(rel_path)
        except Exception as e:
            logger.warning("_canon 执行失败: %s", e)
            return rel_path

    def _abs(self, rel_path: str) -> str:
        return os.path.join(self._root, self._canon(rel_path).replace("/", os.sep))

    # ── 档位判定 ──────────────────────────────────────────────
    def assess_tier(self, snap: CapabilitySnapshot) -> str:
        """根据能力快照判定算力档位（取最高命中档）。无命中回退 baseline。"""
        if not self._tiers:
            return "baseline"
        chosen = "baseline"
        best_rank = -1
        for idx, tier in enumerate(self._tiers):
            name = str(tier.get("name", f"tier_{idx}"))
            min_vram = float(tier.get("min_vram_gb", 0.0) or 0.0)
            min_gpu = int(tier.get("min_gpu_count", 1) or 1)
            if snap.vram_gb >= min_vram and snap.gpu_count >= min_gpu:
                if idx > best_rank:
                    best_rank = idx
                    chosen = name
        logger.info("%s 档位判定: vram=%.1fGB gpu=%d → %s",
                    LOG_TAG, snap.vram_gb, snap.gpu_count, chosen)
        return chosen

    def _tier_rank(self, tier_name: str) -> int:
        for idx, t in enumerate(self._tiers):
            if str(t.get("name")) == tier_name:
                return idx
        # 未知档按 0（最低）处理，避免误判扩容
        return 0

    def _targets_for(self, tier_name: str) -> Dict[str, float]:
        t = self._targets.get(tier_name) or self._targets.get("baseline") or {}
        return {
            "dim_growth_ratio": float(t.get("dim_growth_ratio", 1.0) or 1.0),
            "activation_rate": float(t.get("activation_rate", 0.5) or 0.5),
            "team_up_rate": float(t.get("team_up_rate", 0.3) or 0.3),
        }

    # ── 主流程 ──────────────────────────────────────────────
    def run(self, old_snapshot: Optional[Dict[str, Any]],
            new_snapshot: Optional[Dict[str, Any]]) -> Optional[ScalingDecision]:
        """探测 → 档位 → 决策 → 分发 → 落盘。档位未上升返回 None。"""
        if not self._enabled:
            logger.info("%s scaling.enabled=false，跳过扩容链", LOG_TAG)
            return None

        old_snap = CapabilitySnapshot.from_dict(old_snapshot)
        new_snap = CapabilitySnapshot.from_dict(new_snapshot)

        logger.info("%s 探测: old(vram=%.1fGB,gpu=%d) new(vram=%.1fGB,gpu=%d)",
                    LOG_TAG, old_snap.vram_gb, old_snap.gpu_count,
                    new_snap.vram_gb, new_snap.gpu_count)

        old_tier = self.assess_tier(old_snap)
        new_tier = self.assess_tier(new_snap)
        tier_rose = self._tier_rank(new_tier) > self._tier_rank(old_tier)

        if not tier_rose:
            logger.info("%s 档位未上升（%s→%s），不扩容", LOG_TAG, old_tier, new_tier)
            # 仍把新快照落盘（下次 diff 的基线）
            self._save_snapshot(new_snap)
            return None

        targets = self._targets_for(new_tier)
        decision = ScalingDecision(
            old_tier=old_tier,
            new_tier=new_tier,
            tier_rose=True,
            targets=targets,
            old_snapshot=old_snap.to_dict(),
            new_snapshot=new_snap.to_dict(),
            note=("算力提升触发扩容：模型侧维度/层数目标 ×"
                  f"{targets['dim_growth_ratio']:.2f}；"
                  f"脑区激活率目标 {targets['activation_rate']:.2f}；"
                  f"组队率目标 {targets['team_up_rate']:.2f}（装配期生效）"),
        )
        logger.info("%s 决策: %s→%s | dim_growth=%.2f act=%.2f team=%.2f",
                    LOG_TAG, old_tier, new_tier,
                    targets["dim_growth_ratio"], targets["activation_rate"],
                    targets["team_up_rate"])
        self._save_decision(decision)
        self._save_snapshot(new_snap)
        return decision

    # ── 状态落盘 ──────────────────────────────────────────────
    def _save_decision(self, decision: ScalingDecision) -> str:
        path = self._abs(self._decision_file)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(decision.to_dict(), f, ensure_ascii=False, indent=2)
        logger.info("%s 决策落盘 → %s", LOG_TAG, path)
        return path

    def _save_snapshot(self, snap: CapabilitySnapshot) -> str:
        path = self._abs(self._snapshot_file)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(snap.to_dict(), f, ensure_ascii=False, indent=2)
        return path

    def load_last_snapshot(self) -> Optional[Dict[str, Any]]:
        """读取上次能力快照（供调用方作为 old_snapshot 传入）。"""
        path = self._abs(self._snapshot_file)
        if not os.path.exists(path):
            return None
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning("load_last_snapshot 执行失败: %s", e)
            return None

    def load_last_decision(self) -> Optional[Dict[str, Any]]:
        """读取上次扩容决策（装配/模型侧消费入口）。"""
        path = self._abs(self._decision_file)
        if not os.path.exists(path):
            return None
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning("load_last_decision 执行失败: %s", e)
            return None


def run_scaling_chain(old_snapshot: Optional[Dict[str, Any]],
                      new_snapshot: Optional[Dict[str, Any]],
                      config: Optional[Dict[str, Any]] = None
                      ) -> Optional[Dict[str, Any]]:
    """便捷入口：scripts/adaptive_watchdog.py 一行调用。

    返回 decision dict（无扩容返回 None）；异常被吞掉不影响看门狗主流程。
    """
    try:
        coord = ScalingCoordinator(config=config)
        d = coord.run(old_snapshot, new_snapshot)
        return d.to_dict() if d is not None else None
    except Exception as e:  # noqa: BLE001 — 扩容链失败不阻断看门狗
        logger.warning("%s 扩容链异常（不阻断主流程）：%s", LOG_TAG, e)
        return None
