# -*- coding: utf-8 -*-
"""
自主循环配额门控（P73）— 魄侧动作级预算 + 门控链 + 证据复盘

参考 loopx（MIT，services/third_party/loopx-main/）"配额+门控+证据"三要素思想，
**不移植整体**（200+ 文件 CLI 体系与天道 30s 后台循环不匹配），只取轻量状态内核：
  - LoopQuota：动作级记账（daily_action_cap / goal_max_actions / goal_max_failures /
    network_req_cap / network_bytes_cap），spend/void/remaining + 每日重置
  - LoopGate：决策分类枚举 proceed / quota_exhausted / no_progress / health_blocked /
    user_gate（判定顺序：先安全后配额）
  - Ledger：每次 decided/门控阻断结构化证据 jsonl 落盘 + ledger_view 复盘

与 P74 分工：P74 ResourceMeter = 资源级总账（电能/流量/算力，含系统级观测与 5GB
防断网护栏）；本模块 = 动作级预算（目标/动作/失败次数），网络配额默认 0 不限（
交给 P74 资源级管），P74 network_gate_blocked 在 gate() 中联动检查。

L16：记账 + 阈值判断（bandit-lite），不新建训练框架。
L8：配置缺失/损坏 → 零回归（enabled=false 全 proceed），不 crash。
硬约束：配置驱动 / 补丁方法论（autonomous_loop.py 仅 ≤5 行接线）/ L13 报告 /
用户意图优先（user_gate 不拦用户主动操作）。
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import json
import logging
import os
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional

import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("LoopQuotaGate")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))

# [P327] 意识态决策配置默认路径（已迁入 cognitive/ 子目录）
_DEFAULT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "configs",
                                    "cognitive", "consciousness_decision.yaml")
# P327: 优先走配置路由（配置文件可能已迁移到子目录）；
# 路由不可用时降级为默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import (
        get_config_path as _get_cfg)
    _CONFIG_PATH = _get_cfg("consciousness_decision", required=False) or _DEFAULT_CONFIG_PATH
except Exception:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH

# 决策分类（GateDecision 枚举）
PROCEED = "proceed"
QUOTA_EXHAUSTED = "quota_exhausted"
NO_PROGRESS = "no_progress"
HEALTH_BLOCKED = "health_blocked"
USER_GATE = "user_gate"


def _load_quota_config() -> Dict[str, Any]:
    """从 consciousness_decision.yaml 的 autonomous_loop.quota 段加载（L8 缺省空）"""
    try:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            al = data.get("autonomous_loop", {}) or {}
            return (al.get("quota", {}) or {})
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("配额门控配置加载失败（用缺省）: %s", str(e)[:100])
    return {}


class LoopQuotaGate(BaseSingleton):
    """自主循环配额门控（魄侧单例：配额记账 + 门控链 + 证据复盘）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_quota_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", False))

        # 配额参数（0 = 不限，配置驱动）
        self.daily_action_cap = int(cfg.get("daily_action_cap", 0) or 0)
        self.goal_max_actions = int(cfg.get("goal_max_actions", 0) or 0)
        self.goal_max_failures = int(cfg.get("goal_max_failures", 0) or 0)
        self.network_req_cap = int(cfg.get("network_req_cap", 0) or 0)
        self.network_bytes_cap = float(cfg.get("network_bytes_cap", 0) or 0)
        self.reset_at = str(cfg.get("reset_at", "00:00") or "00:00")
        lp = cfg.get("ledger_path", "data/cache/loop_quota_ledger.jsonl")
        self._ledger_path = (lp if os.path.isabs(lp)
                             else os.path.join(_PROJECT_ROOT, lp))
        # [P986 L1] 意识态→资源分配调制（默认关零回归；开=清醒稳定放宽预算/混乱收紧）
        # 因果方向：意识态量(coherence/stability)→配额系数 k→有效配额上限→放行/阻断。
        self._consc_mod = dict(cfg.get("consciousness_mod") or {})

        # 运行态
        self._daily_actions = 0
        self._goal_actions: Dict[str, int] = defaultdict(int)
        self._failures: Dict[str, int] = defaultdict(int)
        self._network_req = 0
        self._network_bytes = 0.0
        self._ledger: List[Dict[str, Any]] = []
        self._call_stats: Dict[str, int] = {
            "gate": 0, "spend": 0, "void": 0, "blocked": 0,
            "reset": 0, "ledger": 0,
        }
        self._last_reset_date = time.strftime("%Y-%m-%d")

        if not self.enabled:
            self.failed_reason = "autonomous_loop.quota.enabled=false（默认关，零回归）"
            logger.warning("自主循环配额门控未启用（配置关闭）")
            return

        self._load_ledger()
        self.ok = True
        logger.info("自主循环配额门控激活: daily=%d goal_act=%d goal_fail=%d "
                    "network_req=%d reset=%s",
                    self.daily_action_cap, self.goal_max_actions,
                    self.goal_max_failures, self.network_req_cap, self.reset_at)

    # ── 持久化 ──

    def _load_ledger(self) -> None:
        """恢复账本（跨会话 daily/goal 计数 + 证据）"""
        try:
            if not os.path.exists(self._ledger_path):
                return
            with open(self._ledger_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        e = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(e, dict):
                        continue
                    kind = e.get("kind", "ledger")
                    if kind == "snapshot":
                        self._daily_actions = int(e.get("daily_actions", 0) or 0)
                        self._network_req = int(e.get("network_req", 0) or 0)
                        self._network_bytes = float(e.get("network_bytes", 0) or 0)
                        self._last_reset_date = str(e.get("date", self._last_reset_date))
                    else:
                        self._ledger.append(e)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("配额账本加载失败（从零起算）: %s", str(e)[:100])

    def _append_ledger_entry(self, entry: Dict[str, Any]) -> None:
        try:
            os.makedirs(os.path.dirname(self._ledger_path), exist_ok=True)
            with open(self._ledger_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("配额账本写入失败: %s", str(e)[:100])

    def _snapshot_ledger(self) -> None:
        """落盘记账快照（每日重置/每 50 次记账）"""
        self._append_ledger_entry({
            "kind": "snapshot", "date": self._last_reset_date,
            "daily_actions": self._daily_actions,
            "network_req": self._network_req,
            "network_bytes": round(self._network_bytes, 2),
        })

    # ── 每日重置 ──

    def reset_if_due(self) -> bool:
        """到达 reset_at（日级）→ 清零 daily/network 计数；goal 级计数不重置"""
        self._call_stats["reset"] += 1
        today = time.strftime("%Y-%m-%d")
        if today == self._last_reset_date:
            return False
        try:
            hh, mm = (self.reset_at or "00:00").split(":")
            now = time.strptime(time.strftime("%H:%M"), "%H:%M")
            at = time.strptime(f"{int(hh):02d}:{int(mm):02d}", "%H:%M")
            if time.mktime(now) >= time.mktime(at):
                self._daily_actions = 0
                self._network_req = 0
                self._network_bytes = 0.0
                self._last_reset_date = today
                self._snapshot_ledger()
                logger.info("配额门控日重置完成: %s", today)
                return True
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("配额日重置失败: %s", str(e)[:100])
        return False

    # ── [P986 L1] 意识态→资源分配调制 ──

    def _consc_quota_factor(self) -> float:
        """意识态量 → 动作配额系数 k（因果方向：意识态→资源分配，非反向）。

        公式（单调可测）：
            norm_coh    = clip((coherence - coh_lo)/(coh_hi - coh_lo), 0, 1)
            stab_clear  = 1 - clip(stability/stab_ref, 0, 1)
            clarity     = w_coh*norm_coh + w_stab*stab_clear
            k           = k_min + (k_max - k_min)*clarity
        关闭或意识态不可读 → k=1.0（零回归：有效配额=配置配额，与改动前逐位一致）。
        单调性：coherence↑ / stability↓ → clarity↑ → k↑ → 有效配额上限↑。
        """
        cm = self._consc_mod
        if not cm.get("enabled", False):
            return 1.0
        try:
            from common.L4_0_engines.cognitive.consciousness_decision import (
                ConsciousnessDecisionGateway)
            gw = ConsciousnessDecisionGateway.get_instance()
            if gw is None:
                return 1.0
            m = gw._metrics()
            if not isinstance(m, dict) or not m.get("ok", False):
                return 1.0
            coherence = float(m.get("coherence", -1.0))
            stability = float(m.get("stability", 0.0))
            if coherence < 0:
                return 1.0
        except Exception:  # noqa: BLE001 — L8 意识态不可读 → 系数 1.0 零回归
            return 1.0
        coh_lo = float(cm.get("coh_lo", 0.1))
        coh_hi = float(cm.get("coh_hi", 0.6))
        stab_ref = float(cm.get("stab_ref", 1.0))
        w_coh = float(cm.get("weight_coherence", 0.5))
        w_stab = float(cm.get("weight_stability", 0.5))
        k_min = float(cm.get("k_min", 0.5))
        k_max = float(cm.get("k_max", 1.5))
        denom = (coh_hi - coh_lo) if coh_hi > coh_lo else 0.0
        norm_coh = (min(1.0, max(0.0, (coherence - coh_lo) / denom))
                    if denom > 0 else 0.0)
        stab_norm = (min(1.0, max(0.0, stability / stab_ref))
                     if stab_ref > 0 else 0.0)
        clarity = w_coh * norm_coh + w_stab * (1.0 - stab_norm)
        return k_min + (k_max - k_min) * clarity

    # ── 门控链（GateDecision） ──

    def gate(self, goal: str = "explore") -> Dict[str, Any]:
        """目标级门控评估（decide 前调用）：先安全后配额 → 决策分类

        判定顺序：user_gate（魄侧已提前处理，此处兜底）→ health_blocked →
        quota_exhausted（daily/goal/network）→ no_progress（连续失败）→ proceed。
        P74 防断网护栏联动：资源级流量超限 → 视为 quota_exhausted（停自主动作）。
        """
        self._call_stats["gate"] += 1
        if not self.enabled:
            return {"decision": PROCEED, "reason": "quota disabled（零回归）"}
        self.reset_if_due()

        # [P986 L1] 意识态→配额调制：k=1.0（关闭/不可读）时与改动前逐位一致
        k = self._consc_quota_factor()
        eff_daily = self.daily_action_cap * k
        eff_goal = self.goal_max_actions * k
        eff_net_req = self.network_req_cap * k
        eff_net_bytes = self.network_bytes_cap * k

        # 健康阻断（账本异常）
        if not self.ok:
            return {"decision": HEALTH_BLOCKED, "reason": self.failed_reason or "账本异常"}

        # 配额耗尽
        if self.daily_action_cap > 0 and self._daily_actions >= eff_daily:
            self._call_stats["blocked"] += 1
            return {"decision": QUOTA_EXHAUSTED,
                    "reason": f"今日动作 {self._daily_actions} ≥ 有效上限 {eff_daily:.1f}"
                              f"（配置 {self.daily_action_cap}×意识系数 {k:.2f}）"}
        if self.goal_max_actions > 0 and self._goal_actions[goal] >= eff_goal:
            self._call_stats["blocked"] += 1
            return {"decision": QUOTA_EXHAUSTED,
                    "reason": f"目标[{goal}]动作 {self._goal_actions[goal]} ≥ 有效上限 "
                              f"{eff_goal:.1f}（配置 {self.goal_max_actions}×意识系数 {k:.2f}）"}
        if self.network_req_cap > 0 and self._network_req >= eff_net_req:
            self._call_stats["blocked"] += 1
            return {"decision": QUOTA_EXHAUSTED,
                    "reason": f"网络请求 {self._network_req} ≥ 有效上限 {eff_net_req:.1f}"
                              f"（配置 {self.network_req_cap}×意识系数 {k:.2f}）"}
        if self.network_bytes_cap > 0 and self._network_bytes >= eff_net_bytes:
            self._call_stats["blocked"] += 1
            return {"decision": QUOTA_EXHAUSTED,
                    "reason": f"网络流量 {self._network_bytes:.1f}B ≥ 有效上限 {eff_net_bytes:.0f}B"
                              f"（配置 {self.network_bytes_cap:.0f}×意识系数 {k:.2f}）"}

        # [P74 联动] 资源级防断网护栏（流量超 5GB → 停自主动作；L8 计量不可用跳过）
        try:
            from common.L4_0_engines.cognitive.resource_meter import ResourceMeter
            _rm = ResourceMeter.get_instance()
            if _rm is not None and getattr(_rm, "ok", False):
                _g = _rm.network_gate_blocked()
                if _g.get("blocked") and _g.get("stop_autonomous"):
                    self._call_stats["blocked"] += 1
                    return {"decision": QUOTA_EXHAUSTED,
                            "reason": f"[P74 资源护栏] {_g.get('reason', '流量超限')}"}
        except Exception as e:
            logger.debug("gate 操作失败: %s", e)

        # 无进展（连续失败）
        if self.goal_max_failures > 0 and self._failures[goal] >= self.goal_max_failures:
            self._call_stats["blocked"] += 1
            return {"decision": NO_PROGRESS,
                    "reason": f"目标[{goal}]连续失败 {self._failures[goal]} ≥ {self.goal_max_failures}"}

        return {"decision": PROCEED, "reason": "配额充足"}

    # ── 配额记账 ──

    def spend(self, goal: str, action: str, ok: bool = True,
              reward: float = 0.0, network_bytes: float = 0.0) -> Dict[str, Any]:
        """动作记账：daily/goal 计数 + 失败计数 + 网络字节（decide 后调用）"""
        self._call_stats["spend"] += 1
        if not self.enabled:
            return {"ok": False, "reason": "quota disabled"}
        self.reset_if_due()
        self._daily_actions += 1
        self._goal_actions[goal] += 1
        if not ok:
            self._failures[goal] += 1
        else:
            self._failures[goal] = 0
        if network_bytes > 0:
            self._network_req += 1
            self._network_bytes += network_bytes
        entry = {"kind": "ledger", "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "goal": goal, "action": action, "decision": PROCEED,
                 "ok": bool(ok), "reward": round(float(reward), 4),
                 "evidence": self.remaining(goal)}
        self._ledger.append(entry)
        if len(self._ledger) > 500:
            self._ledger = self._ledger[-500:]
        self._append_ledger_entry(entry)
        self._call_stats["ledger"] += 1
        if self._call_stats["spend"] % 50 == 0:
            self._snapshot_ledger()
        return {"ok": True, "remaining": self.remaining(goal)}

    def void(self, goal: str, action: str) -> Dict[str, Any]:
        """回滚最近一次记账（防误记，可审计）"""
        self._call_stats["void"] += 1
        if not self.enabled or self._daily_actions <= 0:
            return {"ok": False, "reason": "无可回滚"}
        self._daily_actions = max(0, self._daily_actions - 1)
        self._goal_actions[goal] = max(0, self._goal_actions[goal] - 1)
        self._append_ledger_entry({
            "kind": "void", "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "goal": goal, "action": action,
        })
        return {"ok": True, "remaining": self.remaining(goal)}

    def remaining(self, goal: str = "explore") -> Dict[str, Any]:
        """剩余配额视图（复盘/展示）"""
        return {
            "daily_actions_left": max(0, self.daily_action_cap - self._daily_actions)
            if self.daily_action_cap > 0 else -1,
            "goal_actions_left": max(0, self.goal_max_actions - self._goal_actions[goal])
            if self.goal_max_actions > 0 else -1,
            "failures": self._failures[goal],
            "goal_max_failures": self.goal_max_failures,
            "network_req_left": max(0, self.network_req_cap - self._network_req)
            if self.network_req_cap > 0 else -1,
        }

    # ── 证据复盘 ──

    def ledger_append(self, goal: str, action: str, decision: str,
                      reward: float = 0.0, reason: str = "") -> None:
        """门控阻断/关键事件证据（供复盘）"""
        if not self.enabled:
            return
        entry = {"kind": "ledger", "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "goal": goal, "action": action, "decision": decision,
                 "reward": round(float(reward), 4), "reason": reason,
                 "evidence": self.remaining(goal)}
        self._ledger.append(entry)
        if len(self._ledger) > 500:
            self._ledger = self._ledger[-500:]
        self._append_ledger_entry(entry)
        self._call_stats["ledger"] += 1

    def ledger_view(self, goal: Optional[str] = None, n: int = 20) -> List[Dict[str, Any]]:
        """复盘查询：最近 n 条证据（可按目标过滤）"""
        items = self._ledger if goal is None else \
            [e for e in self._ledger if e.get("goal") == goal]
        return items[-n:]

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "LoopQuotaGate (P73 自主循环配额门控, 魄侧)",
            "ok": self.ok,
            "enabled": self.enabled,
            "failed_reason": self.failed_reason,
            "quota": {"daily_action_cap": self.daily_action_cap,
                      "goal_max_actions": self.goal_max_actions,
                      "goal_max_failures": self.goal_max_failures,
                      "network_req_cap": self.network_req_cap},
            "state": {"daily_actions": self._daily_actions,
                      "network_req": self._network_req,
                      "network_bytes": round(self._network_bytes, 2),
                      "last_reset_date": self._last_reset_date},
            "call_stats": dict(self._call_stats),
            "ledger_count": len(self._ledger),
        }


__all__ = ["LoopQuotaGate"]

