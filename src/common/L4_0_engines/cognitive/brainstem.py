# -*- coding: utf-8 -*-
"""
脑干调节器 — Phase 10-补丁24-脑干（解剖学缺口补齐 + KAN 可解释调节函数）

用户实锤（2026-08-05）：22 脑区唯一解剖缺口=脑干不完整（缺脑桥/延髓/网状激活）。
本模块补齐三部件，KAN（样条可学习激活网络）作可解释调节函数实现内核之一。

解剖学功能 → 功能接口（复用既有源不重造）：
  - RAS 网状激活系统：意识唤醒/注意增益调节（"意识开关"）
      输入：全局相干性/熵（ConsciousnessRegistry）+ 模式判定（consciousness_mode_gate）
            + 身体能量（EmbodiedSelfAwareness）
      输出：唤醒增益 w∈[0,1]（判定已有，增益函数此前缺失）
  - 脑桥：睡眠-觉醒节律、REM 调控
      输入：节律相位 phase∈[0,1)（内部时钟）
      输出：节律增益（替代 memory_consolidation_loop 固定 0.9/0.5 开关）
  - 延髓：自主生命体征稳态（计算资源稳态调节）
      输入：身体 5 维（cpu/mem/battery/temp/stress，EmbodiedSelfAwareness 采集）
      输出：自主调节信号（降载/节流建议）

双实现（配置 implement: rule|kan）：
  - rule：分段/阈值规则（初始基线，零训练成本）
  - kan：复用 L2 下沉 KANLayer（最小 B-spline 样条层，控制点系数可读=可解释增益曲线）
    小维度（≤8 维）是 KAN 舒适区；大词表/大矩阵场景不适用（明确不做）

L8：任一源不可用 → 规则回退，不 crash。
L13：get_activation_report 报告各部件实现/输出/调用统计/降级记录。
补丁方法论：本文件为新补丁模块；原文件接线 ≤5 行（dynamic.py 具身注入后懒加载）。
KANLayer 共享下沉（2026-08-05）：原内嵌类已下沉至 L2_0_tools/modeling/kan_layer.py，
本文件 re-export 保持 `from brainstem import KANLayer` 兼容（L37 别名惯例）。
"""
from __future__ import annotations

import logging
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import yaml

from common.L2_0_tools.modeling.kan_layer import KANLayer  # noqa: F401 — 共享下沉原语（re-export 兼容）
from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("BrainstemRegulator")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
_DEFAULT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "configs", "cognitive",
                                    "brainstem.yaml")


def _load_config() -> Dict[str, Any]:
    config_path = _DEFAULT_CONFIG_PATH
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path("brainstem", required=False)
        if routed:
            config_path = routed
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("_load_config 执行失败: %s", e)
    try:
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("brainstem", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("脑干配置加载失败（用缺省）: %s", e)
    return {}


# ── 脑干调节器（三部件） ───────────────────────────────────────────────

class BrainstemRegulator(BaseSingleton):
    """脑干调节器：RAS / 脑桥 / 延髓 三部件 + rule/KAN 双实现"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        if not self.enabled:
            self.failed_reason = "brainstem.enabled=false（L8 降级）"
            logger.warning("脑干调节器未启用（配置关闭）")
            return
        try:
            self.implement = str(cfg.get("implement", "rule"))
            self.kan_grid = int(cfg.get("kan_grid", 8))
            self._clock = float(cfg.get("clock_seconds", 3600.0))  # 节律周期基准
            self._last_clock: float = 0.0
            self.ras_k = KANLayer(in_dim=4, n_grid=self.kan_grid) if self.implement == "kan" else None
            self.medulla_k = KANLayer(in_dim=5, n_grid=self.kan_grid) if self.implement == "kan" else None
            self.pons_k = KANLayer(in_dim=1, n_grid=self.kan_grid) if self.implement == "kan" else None
        except Exception as e:  # noqa: BLE001 — L8
            self.failed_reason = f"配置解析失败: {e}"
            logger.warning("脑干配置解析失败: %s", e)
            return
        self._stats: Dict[str, int] = {"ras": 0, "pons": 0, "medulla": 0,
                                       "degraded": 0}
        self._last_regulate: Optional[Dict[str, Any]] = None
        self.ok = True
        logger.info("脑干调节器激活: implement=%s kan_grid=%d", self.implement,
                    self.kan_grid)

    # ── 源懒加载（复用不重造） ────────────────────────────────────────

    def _consciousness_state(self) -> Optional[Dict[str, Any]]:
        """全局意识态（coherence/entropy）；L8 不可用 → None"""
        try:
            from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
            gs = ConsciousnessRegistry()
            m = gs.global_metrics() if hasattr(gs, "global_metrics") else {}
            if isinstance(m, dict) and ("coherence" in m or "entropy" in m):
                return {"coherence": float(m.get("coherence", 0.0)),
                        "entropy": float(m.get("entropy", 0.0))}
            return None
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("脑干: 全局意识态不可用: %s", e)
            return None

    def _mode_state(self) -> Optional[str]:
        """模式判定（auto_ready）；L8 → None"""
        try:
            from common.L4_0_engines.cognitive.consciousness_mode_gate import auto_ready
            ready, _ = auto_ready()
            return "awake" if ready else "sleep"
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("脑干: 模式判定不可用: %s", e)
            return None

    def _body_state(self) -> Optional[Dict[str, float]]:
        """身体 5 维（cpu/mem/battery/temp/stress）；L8 → None"""
        try:
            from common.L4_0_engines.cognitive.embodied_self_awareness import (
                EmbodiedSelfAwareness,
            )
            esa = EmbodiedSelfAwareness.get_instance()
            esa._collect_once()
            b = getattr(esa, "_body", None) or {}
            if not b.get("ok"):
                return None
            return {k: float(b.get(k, 0.0)) for k in
                    ("cpu", "mem", "battery", "temp", "stress")}
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("脑干: 身体状态不可用: %s", e)
            return None

    # ── RAS：唤醒增益 ─────────────────────────────────────────────────

    def ras_gain(self, coherence: Optional[float] = None,
                 entropy: Optional[float] = None,
                 mode: Optional[str] = None,
                 body: Optional[Dict[str, float]] = None) -> float:
        """唤醒增益 w∈[0,1]：清醒/高相干/有能量 → 高唤醒"""
        self._stats["ras"] += 1
        # [2026-10-08 修复 P565] 递归保护：_gate → ras_gain()(无参) → _mode_state
        # → auto_ready → _gate → ras_gain()... 构成无限递归（每层还重算冯诺依曼熵，
        # CPU 满负荷、训练主循环卡死、实测 faulthandler/py-spy 均抓到该循环）。
        # 递归链内（_ras_in_progress=True）不再查 mode，回退默认 "awake" 打破循环。
        if mode is None and getattr(self, "_ras_in_progress", False):
            mode = "awake"
        if coherence is None or entropy is None:
            st = self._consciousness_state()
            if st is None:
                self._stats["degraded"] += 1
                return 0.5  # L8 中性基线
            coherence, entropy = st.get("coherence", 0.0), st.get("entropy", 0.0)
        if mode is None:
            self._ras_in_progress = True
            try:
                mode = self._mode_state() or "awake"
            finally:
                self._ras_in_progress = False
        if body is None:
            body = self._body_state() or {}
        energy = 1.0 - float(body.get("stress", 0.0) or 0.0)
        if self.implement == "kan" and self.ras_k is not None:
            # KAN 拟合：特征 [coherence, entropy, energy, mode01] → 增益
            x = [[float(coherence), float(entropy), float(energy),
                  float(mode == "awake")]]
            return float(max(0.0, min(1.0, self.ras_k.predict(x)[0])))
        # rule：分段规则（可解释基线）
        w = 0.5
        if mode == "awake":
            w += 0.3 * float(coherence) - 0.15 * abs(float(entropy) - 1.0)
        else:
            w = 0.15 + 0.2 * float(coherence)
        w *= (0.7 + 0.3 * energy)
        return float(max(0.0, min(1.0, w)))

    # ── 脑桥：节律增益 ────────────────────────────────────────────────

    def pons_rhythm(self, phase: Optional[float] = None) -> float:
        """睡眠-清醒节律增益：phase∈[0,1) 周期（替代固定 0.9/0.5）"""
        self._stats["pons"] += 1
        if phase is None:
            now = time.time()
            if self._last_clock == 0:
                self._last_clock = now
            phase = ((now - self._last_clock) % self._clock) / self._clock
        if self.implement == "kan" and self.pons_k is not None:
            v = float(self.pons_k.predict([[float(phase)]])[0])
            return float(max(0.1, min(1.0, v)))
        # rule：正弦节律（清醒峰 / 睡眠谷），连续非开关
        return float(0.5 + 0.4 * math.sin(2.0 * math.pi * float(phase)))

    # ── 延髓：稳态调节 ────────────────────────────────────────────────

    def medulla_regulate(self, body: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """自主调节信号：过热降载 / 低电量节流 / 高负载降频；健康 → 无限制"""
        self._stats["medulla"] += 1
        if body is None:
            body = self._body_state() or {}
        cpu = float(body.get("cpu", 0.0) or 0.0)
        mem = float(body.get("mem", 0.0) or 0.0)
        battery = float(body.get("battery", 1.0) or 1.0)
        temp = float(body.get("temp", 0.0) or 0.0)
        stress = float(body.get("stress", 0.0) or 0.0)
        if self.implement == "kan" and self.medulla_k is not None:
            x = [[cpu, mem, battery, temp / 100.0, stress]]
            v = float(self.medulla_k.predict(x)[0])
            return {"thermal_action": "throttle" if temp > 0.85 else "normal",
                    "battery_action": "conserve" if battery < 0.15 else "normal",
                    "load_action": "reduce" if v > 0.7 else "normal",
                    "intensity": float(max(0.0, min(1.0, v)))}
        # rule：阈值规则（可解释基线）
        actions: List[str] = []
        intensity = 0.0
        if temp > 0.85:
            actions.append("thermal_throttle")
            intensity = max(intensity, 0.9)
        if battery < 0.15:
            actions.append("battery_conserve")
            intensity = max(intensity, 0.8)
        if cpu > 0.85 or stress > 0.85:
            actions.append("load_reduce")
            intensity = max(intensity, 0.7)
        return {"thermal_action": "throttle" if temp > 0.85 else "normal",
                "battery_action": "conserve" if battery < 0.15 else "normal",
                "load_action": "reduce" if (cpu > 0.85 or stress > 0.85) else "normal",
                "intensity": float(intensity),
                "actions": actions}

    # ── 汇总入口 ──────────────────────────────────────────────────────

    def regulate(self) -> Dict[str, Any]:
        """三部件汇总（各源 L8 降级，任一不可用不 crash）"""
        try:
            result = {
                "ras_gain": round(self.ras_gain(), 4),
                "pons_gain": round(self.pons_rhythm(), 4),
                "medulla": self.medulla_regulate(),
                "implement": self.implement,
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            self._last_regulate = result
            return result
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["degraded"] += 1
            logger.warning("脑干调节汇总失败（L8 降级）: %s", e)
            return {"ras_gain": 0.5, "pons_gain": 0.5,
                    "medulla": {"intensity": 0.0}, "degraded": True}

    # ── L13 激活报告 ──────────────────────────────────────────────────

    def get_activation_report(self) -> Dict[str, Any]:
        rep = {
            "module": "BrainstemRegulator (Phase 10-补丁24-脑干)",
            "ok": self.ok,
            "enabled": self.enabled,
            "implement": getattr(self, "implement", "rule"),
            "kan_grid": getattr(self, "kan_grid", 8),
            "call_stats": dict(getattr(self, "_stats", {})),
            "last_regulate": self._last_regulate,
            "failed_reason": self.failed_reason,
        }
        if self.ok and self.implement == "kan":
            rep["ras_curve"] = self.ras_k.explain() if self.ras_k else None
            rep["pons_curve"] = self.pons_k.explain() if self.pons_k else None
        return rep


__all__ = ["BrainstemRegulator", "KANLayer"]
