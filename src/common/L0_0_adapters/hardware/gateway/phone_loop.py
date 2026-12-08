# -*- coding: utf-8 -*-
"""
手机操作闭环编排（PhoneOperationLoop）— GuiUnderstanding 接入全脑推理路径的完整闭环

链路（专项《手机硬件网关与设备控制链路专项记录》§8.5/§8.6 → 全脑接入）：
  ① 屏幕感知：GuiUnderstanding.scan()+screen_text() → 屏幕文本化描述
  ② 决策：
     - 全脑路径（装配可用）：generate_with_intent(指令, perception={"screen": 屏幕描述})
       → 屏幕描述经 PerceptionHud.translate → screen_hint → _hud_enhanced_semantic
       融合进全脑感知语义 → 全脑输出操作决策文本
     - 规则降级（全脑未装配/异常）：指令文本直接文本匹配（GuiUnderstanding.decide）
  ③ 匹配执行：decide → gateway.control("phone","tap") 经网关门控
  ④ 验证：截屏 md5 前后对比（行动后果）
  ⑤ 数据回流：ExperienceRecorder.capture（屏幕描述 context + 操作 output + 结果
     → P85 自生成池 → P87 条件化训练）

L8：任一步失败 → 记录降级原因，返回当前阶段结果（不 crash）。
"""
import logging
import time
from typing import Any, Dict, Optional

logger = logging.getLogger("phone_operation_loop")


class PhoneOperationLoop:
    """手机操作闭环：屏幕感知 → 全脑/规则决策 → 执行 → 验证 → 回流"""

    def __init__(self, config: Optional[Dict[str, Any]] = None,
                 gateway: Any = None, gui: Any = None,
                 bridge: Any = None, core: Any = None):
        self._cfg = config or {}
        self._gateway = gateway            # HardwareGateway（phone 通道）
        self._gui = gui                    # GuiUnderstanding
        self._bridge = bridge              # E2ELanguageBridge（全脑，可选）
        self._core = core                  # CognitiveMatrixCore（全脑，可选）
        self._stats: Dict[str, int] = {"loops": 0, "screen_ok": 0,
                                       "decision_brain": 0, "decision_rule": 0,
                                       "act_ok": 0, "act_fail": 0,
                                       "sink_ok": 0, "sink_fail": 0}

    # ── 全脑可用性（L8：装配缺失/异常 → 规则降级）──

    def _brain_available(self) -> bool:
        try:
            if self._bridge is None or self._core is None:
                return False
            return bool(getattr(self._bridge, "_enabled", False)
                        and getattr(self._bridge, "_four_head", None) is not None)
        except Exception:  # noqa: BLE001 — L8
            return False

    def _brain_decide(self, instruction: str, screen: str) -> Optional[str]:
        """全脑决策：屏幕描述经感知转译注入 → 全脑生成操作决策文本"""
        try:
            r = self._bridge.generate_with_intent(
                self._core, instruction, max_len=32, temperature=0.7,
                perception={"screen": screen})
            if r and r.get("text"):
                return r["text"].strip()[:60]
        except Exception as e:  # noqa: BLE001 — L8 降级规则
            logger.warning("全脑决策失败(降级规则): %s", str(e)[:80])
        return None

    # ── 主闭环 ──

    def run(self, instruction: str) -> Dict[str, Any]:
        """执行一次手机操作闭环

        Returns: {ok, stage, screen, decision_source, decision_text,
                  act_result, verified, sank, reason, ...}
        """
        self._stats["loops"] += 1
        report: Dict[str, Any] = {"instruction": instruction, "ok": False}

        # ① 屏幕感知（UI 树文本化）
        screen = ""
        try:
            if self._gui is not None:
                self._gui.scan()
                screen = self._gui.screen_text(12)
                self._stats["screen_ok"] += 1
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("屏幕感知失败: %s", str(e)[:80])
        report["screen"] = screen

        # ② 决策（全脑优先，规则降级）
        decision_text = instruction
        source = "rule"
        if self._brain_available() and screen:
            brain_out = self._brain_decide(instruction, screen)
            if brain_out:
                decision_text = brain_out
                source = "brain"
        self._stats[f"decision_{source}"] += 1
        report["decision_source"] = source
        report["decision_text"] = decision_text

        # ③ 匹配执行（经网关门控；匹配不到诚实不硬点）
        act = {"ok": False, "reason": "gateway/gui 不可用"}
        try:
            if self._gui is not None and self._gateway is not None:
                d = self._gui.decide(decision_text)
                if d.get("ok"):
                    act = self._gateway.control(
                        "phone", "tap", {"x": d["x"], "y": d["y"]})
                    act["element"] = d.get("element")
                    act["action"] = "tap"
                    self._stats["act_ok" if act.get("ok") else "act_fail"] += 1
                else:
                    act = d  # 匹配不到（诚实拒绝）
                    self._stats["act_fail"] += 1
        except Exception as e:  # noqa: BLE001 — L8
            act = {"ok": False, "reason": str(e)[:80]}
            self._stats["act_fail"] += 1
        report["act_result"] = act

        # ④ 验证（行动后果：截屏变化）
        verified = None
        try:
            if self._gateway is not None:
                c1 = self._gateway.read_sensor("phone")
                time.sleep(0.6)
                c2 = self._gateway.read_sensor("phone")
                if c1 and c2 and c1.get("ok") and c2.get("ok"):
                    verified = c1.get("md5") != c2.get("md5")
        except Exception:  # noqa: BLE001 — L8
            verified = None
        report["verified"] = verified

        # ⑤ 数据回流（经验三元组：屏幕描述 context + 操作 output + 结果）
        sank = False
        try:
            if act.get("ok") and screen:
                from common.L4_0_engines.cognitive.experience_recorder import (
                    ExperienceRecorder)
                rec = ExperienceRecorder.get_instance()
                if rec is not None and getattr(rec, "ok", False):
                    sank = rec.capture(
                        input_text=instruction,
                        output_text=(f"{act.get('action')} "
                                     f"{act.get('element', {}).get('text', '')} "
                                     f"@{act.get('x')},{act.get('y')}"),
                        perception={"screen": screen,
                                    "_hud": {"screen_hint": screen[:200]}},
                        monitor={"consistent": bool(verified)},
                        result={"verified": verified})
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("经验回流失败: %s", str(e)[:80])
        report["sank"] = sank
        self._stats["sink_ok" if sank else "sink_fail"] += 1

        report["ok"] = bool(act.get("ok"))
        return report

    def get_activation_report(self) -> Dict[str, Any]:
        return {"module": "PhoneOperationLoop (手机操作闭环，全脑接入)",
                "activation": {"ok": True,
                               "brain_available": self._brain_available()},
                "stats": dict(self._stats)}
