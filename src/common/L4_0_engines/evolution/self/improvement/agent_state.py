# -*- coding: utf-8 -*-
"""
数字人可见状态 + 主动行动闭环（P734）

功能：
    1. AgentStateAggregator：从已实证管道聚合"数字人当前状态"——离屏工作区活动
       （P733 Hub）、操作轨迹（P726 RTD corpus）、情感倾向（P731/P732 amygdala vad，
       可选注入）、用户前台占用（P728 非侵入检查）——不新建感知，状态源=现有管道。
    2. 可见状态表达：文本状态摘要（summarize）+ HTML 状态卡片（render_state_card——
       可渲染到离屏工作区，"数字人现在在做什么"可见）。
    3. StateActionLoop：状态 + 规则触发 → 主动行动（离屏动作 Hub.execute_action /
       汇报状态卡片）——"感知状态→决策→主动行动"闭环。
    4. AutonomousTrigger.state_condition_trigger 扩展（autonomous.py）：状态条件机触发
       （interval 定时表已有，状态条件触发新增；确定性机械，非内驱决策）。

创建时间：2026-10-16
所属包：common.L4_0_engines.evolution.self.improvement
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class AgentStateAggregator:
    """状态感知聚合器——聚合数字人当前状态（不新建感知）。

    状态维度：
        offscreen:   离屏工作区活动（{id, started, frame_mean}）——P733 Hub
        operation:   最近操作文本（RTD corpus source="operation"）——P726
        emotion:     amygdala vad 三元组（需外部注入实例，可选）——P731/P732
        user_can_act: 用户前台判定（P728 非侵入检查——True=前台允许/空闲）
        timestamp:   聚合时间
    """

    def __init__(
        self,
        hub: Optional[Any] = None,
        rtd: Optional[Any] = None,
        amygdala: Optional[Any] = None,
    ):
        self._hub = hub
        self._rtd = rtd
        self._amygdala = amygdala

    def collect_state(self) -> Dict[str, Any]:
        """聚合当前状态（各维度独立降级：单维失败不影响整体）。"""
        state: Dict[str, Any] = {
            "offscreen": None,
            "operation": None,
            "emotion": None,
            "user_can_act": True,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        # ① 离屏工作区活动（P733）
        try:
            hub = self._hub
            if hub is None:
                from common.L4_0_engines.vision.visual.virtual_screen.offscreen_workspace import (
                    get_offscreen_hub)
                hub = get_offscreen_hub()
                self._hub = hub
            if hub is not None and hub.has_active():
                ws = hub.get_active()
                frame = ws.capture_frame()
                state["offscreen"] = {
                    "id": hub._active_id,
                    "started": ws._started,
                    "frame_mean": float(frame.mean()),
                }
        except Exception as _e:
            logger.debug("[P734] 离屏状态聚合失败: %s", str(_e)[:80])
        # ② 操作轨迹（P726 RTD corpus）
        try:
            rtd = self._rtd
            if rtd is None:
                from common.L4_0_engines.cognitive.realtime_training_data import RealtimeTrainingData
                rtd = RealtimeTrainingData.get_instance()
                self._rtd = rtd
            _ops = rtd.corpus_batch_multi(n=1, min_len=1)
            if _ops is not None:
                _txt = _ops.get("texts") or _ops.get("input_ids")
                if _txt is not None:
                    _first = _txt[0] if isinstance(_txt, (list, tuple)) else _txt
                    state["operation"] = str(_first)[:80]
        except Exception as _e:
            logger.debug("[P734] 操作轨迹聚合失败: %s", str(_e)[:80])
        # ③ 情感倾向（[P735] 真实读取——amygdala 单例 + 状态输入 → VAD；P734 边界闭合）
        state["emotion"] = self._collect_emotion(state)
        # ④ 用户前台判定（P728 非侵入检查——True=前台允许/空闲，False=用户占用）
        try:
            from common.L0_0_adapters.hardware.backend.variants.simulated import _nonintrusive_allowed
            state["user_can_act"] = bool(_nonintrusive_allowed())
        except Exception as e:
            logger.warning("collect_state 执行失败: %s", e)
            state["user_can_act"] = True
        return state

    def _collect_emotion(self, state: Dict[str, Any]):
        """[P735] 情感维度真实读取——amygdala 单例 + 当前状态输入 → VAD 三元组。

        输入优先操作文本（语义级编码——P735 encode_semantic_hidden，回退字符级）；
        无文本则用离屏帧视觉特征；均无→None（诚实降级）。
        """
        try:
            import torch
            from common.L4_1_models.emotion.amygdala import get_amygdala_instance
            amy = get_amygdala_instance()
            amy.eval()
            feat = None
            if state.get("operation"):
                from common.L4_1_models.integrations.unified_multimodal_encoder import (
                    UnifiedMultimodalEncoder)
                _enc = self._get_encoder()
                _t = _enc.encode_semantic_hidden(str(state["operation"]))
                feat = _t.unsqueeze(0)  # (1, latent_dim)
            elif state.get("offscreen"):
                from common.L4_1_models.integrations.unified_multimodal_encoder import (
                    UnifiedMultimodalEncoder)
                _enc = self._get_encoder()
                hub = self._hub or get_offscreen_hub()
                _img = hub.capture_active_batch(out_size=64)  # (1,3,64,64)
                if _img is not None:
                    _np = _img.permute(0, 2, 3, 1).cpu().numpy()[0]  # (64,64,3)
                    _feat = _enc.encode_vision(_np)  # (latent_dim,)
                    feat = torch.from_numpy(_feat).float().unsqueeze(0)
            if feat is None:
                return None
            with torch.no_grad():
                _out = amy.forward(feat)  # 形状：标量 / (3,) / (1,3) 均适配
            if _out.ndim == 0:
                return [float(_out)]
            if _out.ndim == 1:
                return [float(x) for x in _out]
            return [float(x) for x in _out[0]]
        except Exception as _e:
            logger.debug("[P735] 情感维度读取失败: %s", str(_e)[:80])
            return None

    _ENC_CACHE = None

    def _get_encoder(self):
        """懒加载 UnifiedMultimodalEncoder（复用实例，避免反复实例化）"""
        if AgentStateAggregator._ENC_CACHE is None:
            from common.L4_1_models.integrations.unified_multimodal_encoder import (
                get_unified_encoder)
            AgentStateAggregator._ENC_CACHE = get_unified_encoder(latent_dim=128)
        return AgentStateAggregator._ENC_CACHE

    # ------------------------------------------------------------------ #
    # 可见状态表达
    # ------------------------------------------------------------------ #
    def summarize(self, state: Dict[str, Any]) -> str:
        """文本状态摘要——"数字人现在在做什么"一句话表达。"""
        parts = []
        if state.get("offscreen"):
            _o = state["offscreen"]
            parts.append(f"正在离屏工作区 [{_o['id']}] 活动（帧均值 {_o['frame_mean']:.1f}）")
        else:
            parts.append("离屏工作区空闲")
        if state.get("operation"):
            parts.append(f"最近操作：{state['operation']}")
        else:
            parts.append("无操作轨迹")
        if state.get("emotion"):
            parts.append("情感维度已接入")
        if state.get("user_can_act"):
            parts.append("前台允许主动行动")
        else:
            parts.append("前台被用户占用——仅汇报不打扰")
        # [P743] 状态聚合读长期记忆（P740 设计三·3 消费端②——inbox_merge.enabled 且 consume.state_aggregator
        #   时——读唯一事实源 long_term.json 最近条目——状态摘要含"长期记忆"段）
        try:
            from common.L2_0_tools.config.config_router import load_yaml_config
            _im_cfg = load_yaml_config("inbox_merge") or {}
            if _im_cfg.get("enabled") and (_im_cfg.get("consume") or {}).get("state_aggregator", True):
                from common.L5_2_services.memory.inbox_merge_service import get_inbox_merge_service
                _lt = get_inbox_merge_service().get_long_term_summary(limit=3)
                if _lt:
                    _recent = "；".join(
                        str(e.get("content", {}).get("text", e.get("id", "?")))
                        if isinstance(e.get("content"), dict) else str(e.get("id", "?"))
                        for e in _lt
                    )
                    parts.append(f"长期记忆 {len(_lt)} 条（最近：{_recent}）")
        except Exception as _e742:
            import logging as _lg742
            _lg742.getLogger(__name__).debug("[P743] 状态聚合读长期记忆跳过: %s", str(_e742)[:100])
        # [P746] 系统健康度段（读最近 os_state 条目——CPU 利用率/内存可用/磁盘剩余→
        #   健康度评述——数字人知道电脑自身状态；配置 aggregator_health 门控）
        try:
            from common.L5_2_services.perception.os_state_service import (
                get_os_state_service)
            _oss = get_os_state_service()
            if _oss.enabled and _oss.aggregator_health:
                _recent_os = _oss.get_recent_entries(limit=1)
                if _recent_os:
                    _e0 = _recent_os[-1]
                    _cpu = float(_e0.get("cpu_usage_percent", 0.0))
                    _mem_avail = float(_e0.get("memory_available_gb", 0.0))
                    _mem_pct = float(_e0.get("memory_used_percent", 0.0))
                    _disk_free = float(_e0.get("disk_free_gb", 0.0))
                    _disk_total = float(_e0.get("disk_total_gb", 0.0))
                    _disk_pct = (100.0 * (1.0 - _disk_free / _disk_total)
                                 if _disk_total > 0 else 0.0)
                    _flags = []
                    if _cpu >= 80.0:
                        _flags.append(f"CPU高负载{_cpu:.0f}%")
                    if _mem_pct >= 85.0:
                        _flags.append(f"内存紧张{_mem_pct:.0f}%")
                    if 0.0 < _disk_pct >= 90.0:
                        _flags.append(f"磁盘告急{_disk_pct:.0f}%已用")
                    _verdict = "；".join(_flags) if _flags else "资源充裕"
                    parts.append(
                        f"本机健康：CPU {_cpu:.0f}%，内存可用 {_mem_avail:.1f}GB"
                        f"（{_mem_pct:.0f}%已用），磁盘 {_disk_free:.0f}GB 剩余——{_verdict}")
        except Exception as _e746:
            logger.debug("[P746] 状态聚合系统健康度段跳过: %s", str(_e746)[:100])
        return "数字人状态：\n  · " + "\n  · ".join(parts)

    def render_state_card(self, state: Dict[str, Any]) -> str:
        """HTML 状态卡片——可渲染到离屏工作区（状态可见）。"""
        _o = state.get("offscreen")
        _op = state.get("operation") or "无操作轨迹"
        _emo = state.get("emotion") or "未注入"
        _u = "✅ 前台允许主动行动" if state.get("user_can_act") else "⛔ 用户占用——仅汇报"
        _ws = f"工作区 {_o['id']}（帧均值 {_o['frame_mean']:.1f}）" if _o else "无活动"
        return f"""<!DOCTYPE html><html><body style="background:#1a1a2e;color:#eee;font-family:sans-serif;
padding:24px">
<h2 style="color:#00d4ff">🤖 数字人状态卡片</h2>
<div style="background:#16213e;padding:16px;border-radius:8px;margin:8px 0">
  <b>正在做什么：</b>{_ws}<br>
  <b>最近操作：</b>{_op}<br>
  <b>情感倾向：</b>{_emo}<br>
  <b>行动权限：</b>{_u}<br>
  <small>更新于 {state.get('timestamp', '')}</small>
</div></body></html>"""


class StateActionLoop:
    """主动行动闭环——状态 + 规则触发 → 主动行动（离屏动作 / 汇报）。

    默认规则：
        R1 离屏活动 + 有操作轨迹 → 汇报状态卡片（主动汇报）
        R2 状态帧均值变化超过阈值 → 主动下一步（离屏动作）
        R3 用户空闲（user_can_act）+ 有活动工作区 → 主动导航/动作（数字人干活）
    规则可在实例化时覆盖（rules 列表，每项 callable(state, last_state) -> Optional[dict]）。
    """

    FRAME_CHANGE_THRESHOLD = 1.0

    def __init__(
        self,
        aggregator: AgentStateAggregator,
        hub: Optional[Any] = None,
        rules: Optional[List[Any]] = None,
    ):
        self._agg = aggregator
        self._hub = hub
        self._rules = rules or [
            self._rule_report_active,
            self._rule_frame_changed,
            self._rule_user_free_action,
        ]
        self._last_state: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------ #
    # 默认规则
    # ------------------------------------------------------------------ #
    def _rule_report_active(self, state: Dict[str, Any], last: Optional[Dict[str, Any]]) -> Optional[dict]:
        """R1：离屏活动 + 有操作轨迹 → 主动汇报（状态卡片渲染）。"""
        if state.get("offscreen") and state.get("operation"):
            return {"kind": "report", "reason": "R1 离屏活动+操作轨迹→主动汇报",
                    "report": self._agg.summarize(state)}
        return None

    def _rule_frame_changed(self, state: Dict[str, Any], last: Optional[Dict[str, Any]]) -> Optional[dict]:
        """R2：状态帧均值变化超阈值 → 主动下一步（离屏动作）。"""
        if last and last.get("offscreen") and state.get("offscreen"):
            _delta = abs(state["offscreen"]["frame_mean"] - last["offscreen"]["frame_mean"])
            if _delta >= self.FRAME_CHANGE_THRESHOLD:
                return {"kind": "act", "reason": f"R2 状态帧均值变化 {_delta:.1f}≥阈值",
                        "action": {"type": "wait", "ms": 300},
                        "report": f"状态变化 {_delta:.1f}——数字人主动跟进"}
        return None

    def _rule_user_free_action(self, state: Dict[str, Any], last: Optional[Dict[str, Any]]) -> Optional[dict]:
        """R3：用户空闲（前台允许）+ 有活动工作区 → 主动动作（数字人干活）。"""
        if state.get("user_can_act") and state.get("offscreen"):
            return {"kind": "act", "reason": "R3 用户空闲→主动动作",
                    "action": {"type": "wait", "ms": 300},
                    "report": "前台允许——数字人主动执行下一步"}
        return None

    # ------------------------------------------------------------------ #
    # 主循环
    # ------------------------------------------------------------------ #
    def tick(self) -> Dict[str, Any]:
        """单轮：聚合状态 → 规则评估 → 主动行动。

        Returns:
            {state, triggered(list), actions(list), report}
        """
        state = self._agg.collect_state()
        triggered = []
        actions = []
        reports = []
        for _rule in self._rules:
            try:
                _hit = _rule(state, self._last_state)
            except Exception as _e:
                _hit = None
                logger.debug("[P734] 规则评估失败: %s", str(_e)[:80])
            if _hit:
                triggered.append(_hit.get("reason", "?"))
                if _hit.get("action") and self._hub is not None:
                    _res = self._hub.execute_action(_hit["action"])
                    actions.append({"action": _hit["action"], "result": _res})
                if _hit.get("report"):
                    reports.append(_hit["report"])
        self._last_state = state
        return {"state": state, "triggered": triggered,
                "actions": actions, "report": "\n".join(reports)}


__all__ = ["AgentStateAggregator", "StateActionLoop"]
