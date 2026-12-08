# -*- coding: utf-8 -*-
"""
动作-环境-感知 具身闭环（ActionLoopback）— Phase 9-MCP P1

背景（缸中之脑分析，2026-08-02）：
  模型有"眼耳身"（输入）但"手脚"只到发声与虚拟屏读帧，无
  "动手改变世界 → 看到结果 → 调整认知"的完整回路。

设计：
  范式 = TTS 声学回路（说→听→纠）同款"动→感"闭环，扩展为任意动作：
    动作意图 → 执行（physical 真实动作 / simulated 模拟动作）
    → 环境回读（屏幕帧差异率） → 动作结果感知注入（_hud["action_result"]，
      与 MCP tool_hint 平行，统一"行动结果回读"通道）

机制：
  1. 执行侧：physical 后端真实无害动作（打开/关闭记事本窗口、写探针文件），
     simulated 后端模拟动作（_simulated=True 标注，L10 合规）；
     adb/hdc 后端预留（ActionDispatcher 四后端，配置驱动后续接入）
  2. 回读侧：复用 VirtualScreenReaderHud 屏幕源直接抓帧（绕过 5s 节流），
     执行前后灰度降采样 L1 差异率 [0,1]
  3. 注入侧：maybe_execute(perception) 读 _action_request → 执行 →
     写 perception["_hud"]["action_result"]（e2e_bridge hint_texts 消费）
  4. L8 降级 + L13 激活报告

依赖: virtual_screen_hud.py（屏幕源）+ OSAL 系统动作（launch_app/close_app），不修改原文件
"""
from __future__ import annotations

import logging
import os
import tempfile
import time
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("ActionLoopback")

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
_DEFAULT_CONFIG_PATH = os.path.join(_ROOT, "configs", "mcp_tools.yaml")
# P327: 优先走配置路由（配置文件已迁移到 configs/cognitive/）；
# 路由不可用时降级为根目录默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _routed = _get_cfg("mcp_tools", required=False)
    if _routed:
        _DEFAULT_CONFIG_PATH = _routed
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("action_loopback 执行失败: %s", e)
_DEFAULT_BACKEND = "physical"   # physical / simulated（用户确认，2026-08-02）


def _load_config() -> Dict[str, Any]:
    try:
        if os.path.exists(_DEFAULT_CONFIG_PATH):
            with open(_DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("mcp", {}) or {}).get("action", {}) or {}
    except Exception as e:
        logger.warning("动作闭环配置加载失败: %s", e)
    return {}


class ActionLoopback(BaseSingleton):
    """动作-环境-感知 具身闭环（单例）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        self._backend = cfg.get("backend", _DEFAULT_BACKEND)
        self._vs_reader: Any = None
        self._action_log: List[Dict[str, Any]] = []
        self._call_stats: Dict[str, Dict[str, Any]] = {}
        self._last_action: Optional[Dict[str, Any]] = None

        if not self.enabled:
            self.failed_reason = "action.enabled=false（L8 降级，动作闭环关闭）"
            return
        try:
            self._init_vs_reader()
            self.ok = True
            logger.info("动作闭环激活: backend=%s", self._backend)
        except Exception as e:
            self.ok = False
            self.failed_reason = f"{type(e).__name__}: {e}"
            logger.warning("动作闭环初始化失败（L8 降级）: %s", e)

    def _init_vs_reader(self) -> None:
        """懒加载虚拟屏（屏幕源，复用"看"通道）"""
        if self._vs_reader is not None:
            return
        try:
            from common.L4_0_engines.cognitive.virtual_screen_hud import (
                VirtualScreenReaderHud,
            )
            self._vs_reader = VirtualScreenReaderHud.get_instance()
        except Exception as e:
            self._vs_reader = None
            logger.warning("虚拟屏源不可用(降级): %s", e)

    # ── 环境回读（屏幕帧差异）──

    def _capture_frame(self) -> Optional[np.ndarray]:
        """抓取当前屏幕帧

        优先 mss 真实抓屏（合成屏 render() 不反映真实桌面变化，无法量化
        "执行→环境"变化）；mss 不可用 → 降级虚拟屏合成屏源（L8）。
        """
        try:
            import mss
            with mss.mss() as sct:
                mon = sct.monitors[1]  # 主显示器
                shot = sct.grab(mon)
                frame = np.asarray(shot)[:, :, :3].astype(np.uint8)
                if frame.size > 0:
                    return frame
        except Exception as e:
            logger.debug("mss 抓屏失败(降级虚拟屏): %s", str(e)[:80])
        self._init_vs_reader()
        if self._vs_reader is None:
            return None
        screen = getattr(self._vs_reader, "_screen", None)
        if screen is None:
            return None
        try:
            frame = screen.render()
            if isinstance(frame, np.ndarray) and frame.size > 0:
                return frame.astype(np.uint8)
        except Exception as e:
            logger.debug("屏幕抓帧失败(降级): %s", str(e)[:80])
        return None

    @staticmethod
    def _frame_diff(a: Optional[np.ndarray],
                    b: Optional[np.ndarray]) -> Optional[float]:
        """灰度降采样 L1 差异率 [0,1]（64x36 网格）"""
        if a is None or b is None:
            return None
        try:
            def _gray(f: np.ndarray) -> np.ndarray:
                g = f.mean(axis=2) if f.ndim == 3 else f
                g = g[::max(1, g.shape[0] // 36), ::max(1, g.shape[1] // 64)]
                return g.astype(np.float32)
            ga, gb = _gray(a), _gray(b)
            min_h, min_w = min(ga.shape[0], gb.shape[0]), min(ga.shape[1], gb.shape[1])
            ga, gb = ga[:min_h, :min_w], gb[:min_h, :min_w]
            return round(float(np.abs(ga - gb).mean() / 255.0), 4)
        except Exception as e:
            logger.warning("_frame_diff 执行失败: %s", e)
            return None

    # ── 执行侧（physical / simulated；adb/hdc 预留）──

    def _do_action(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        backend = spec.get("backend", self._backend)
        if backend == "simulated":
            return self._simulated_action(spec)
        if backend == "physical":
            return self._physical_action(spec)
        return {"ok": False, "error": f"后端未实现: {backend}（支持 physical/simulated）"}

    def _simulated_action(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        """模拟动作（_simulated=True 明确标注，L10 合规）：验证闭环链路用"""
        name = spec.get("name", "simulated_action")
        return {"ok": True, "detail": f"模拟执行 {name}（_simulated=True 标注）"}

    def _physical_action(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        """真实无害动作：改变系统状态 → 屏幕/环境变化 → 可回读

        [P398] 系统动作走 OSAL（launch_app/close_app 跨平台），移除
        subprocess notepad/taskkill 直调。
        """
        name = spec.get("name", "")
        try:
            from common.L3_0_base.os_abstraction import get_os_adapter
            osal = get_os_adapter()
        except Exception as e:
            logger.warning("_physical_action 执行失败: %s", e)
            osal = None
        if name == "open_notepad":
            ok = osal.launch_app("notepad") if osal else False
            time.sleep(1.2)
            return {"ok": ok, "detail": "打开记事本窗口（环境变化：新窗口出现）"}
        if name == "close_notepad":
            ok = osal.close_app("notepad") if osal else False
            time.sleep(0.5)
            return {"ok": ok, "detail": "关闭记事本窗口（环境变化：窗口消失）"}
        if name == "probe_file":
            tmp = os.path.join(tempfile.gettempdir(), "tiandao_action_probe.txt")
            with open(tmp, "a", encoding="utf-8") as f:
                f.write("probe\n")
            return {"ok": True, "detail": "写入探针文件"}
        if name == "notify":
            # [P785] 行动端接通：内核自发判断→OSAL.show_notification→系统 Toast
            # spec 可带 title/message；缺省用默认。非破坏：发一条可自动消失的 Toast。
            title = str(spec.get("title", "天道系统"))
            message = str(spec.get("message", "自我监测"))
            ok = False
            err = ""
            try:
                ok = bool(osal.show_notification(title, message)) if osal else False
            except Exception as e:  # noqa: BLE001 — OSAL 异常不炸闭环
                err = f"{type(e).__name__}: {e}"
            return {"ok": ok, "detail": f"系统通知[{title}] {message}" + (f" | 异常: {err}" if err else "")}
        return {"ok": False, "error": f"未知 physical 动作: {name}"}

    # ── 执行入口（动作 → 环境回读 → 差异）──

    @staticmethod
    def _probe_env_change() -> Dict[str, Any]:
        """环境探针回读：探针文件状态（存在/大小/行数/修改时间）

        作为"动作改变环境→可回读"的确定性实证（视觉帧差异在无头/锁屏
        会话不可用时的可靠替代；两者平行保留）。
        """
        tmp = os.path.join(tempfile.gettempdir(), "tiandao_action_probe.txt")
        try:
            if os.path.exists(tmp):
                st = os.stat(tmp)
                with open(tmp, "r", encoding="utf-8") as f:
                    content = f.read()
                return {"exists": True, "size": st.st_size,
                        "lines": len(content.splitlines()),
                        "mtime": round(st.st_mtime, 6)}
        except Exception as e:
            logger.debug("_probe_env_change 执行失败: %s", e)
        return {"exists": False, "size": 0, "lines": 0, "mtime": None}

    def execute_action(self, action_spec: Dict[str, Any]) -> Dict[str, Any]:
        """执行动作 → 环境回读（屏幕帧差异 + 探针状态变化）→ 动作结果"""
        name = action_spec.get("name", "")
        before = self._capture_frame()
        env_before = self._probe_env_change()
        res = self._do_action(action_spec)
        after = self._capture_frame()
        env_after = self._probe_env_change()
        diff = self._frame_diff(before, after)
        env_changed = False
        if env_before.get("exists") != env_after.get("exists"):
            env_changed = True
        elif env_after.get("exists") and env_after.get("size", 0) > env_before.get("size", 0):
            env_changed = True
        ar = {
            "action": name,
            "ok": bool(res.get("ok")),
            "backend": action_spec.get("backend", self._backend),
            "frame_diff": diff,
            "env_changed": env_changed,
            "env": {"before_size": env_before.get("size"),
                    "after_size": env_after.get("size")},
            "outcome": "成功" if res.get("ok") else f"失败: {res.get('error', '')}",
            "detail": str(res.get("detail", ""))[:200],
        }
        self._action_log.append(ar)
        # [P484-3] 内存治理：_action_log 零 trim 无界增长（每次动作 1 条）——
        # 截断保留最近 1000 条（mock 验证/回看够用）。
        if len(self._action_log) > 1000:
            del self._action_log[: len(self._action_log) - 1000]
        # [P726] 操作感知：操作序列文本直入训练语料（source="operation"）
        # 复用语料清洗/FIFO/落盘（add_corpus_lines API，P725 核证签名），
        # 操作文本作为语料被 _asm_real_texts 读入 text 键 → 语言组件 CE 吃到真实操作序列。
        try:
            from common.L4_0_engines.cognitive.realtime_training_data import RealtimeTrainingData
            _op_line = "动作[{action}]结果:{outcome}→环境变化:{env_changed}".format(
                action=ar.get("action", "?"),
                outcome=ar.get("outcome", "?"),
                env_changed="是" if ar.get("env_changed") else "否")
            RealtimeTrainingData.get_instance().add_corpus_lines(
                [_op_line], source="operation")
        except Exception as e:  # noqa: BLE001 — L8 操作语料注入失败不影响动作闭环
            logger.warning("execute_action 执行失败: %s", e)
        self._last_action = ar
        st = self._call_stats.setdefault(name, {"calls": 0, "ok": 0, "fail": 0})
        st["calls"] += 1
        st["ok" if ar["ok"] else "fail"] += 1
        return ar

    def maybe_execute(self, perception: Any) -> Optional[Dict[str, Any]]:
        """从感知提取动作请求（_action_request）→ 执行 → 写 _hud["action_result"]

        无动作请求 / 闭环不可用 → 返回 None（L8 静默，不干扰原链路）。
        """
        if not isinstance(perception, dict) or not self.ok:
            return None
        spec = perception.get("_action_request")
        if not isinstance(spec, dict) or not spec.get("name"):
            return None
        ar = self.execute_action(spec)
        # [自然选择目标函数涌现专项] 行动后果效用信号（成功/失败）
        try:
            from common.L4_0_engines.cognitive.utility_signal import UtilitySignal
            UtilitySignal.get_instance().record(
                1.0 if ar.get("ok") else 0.0, source="action")
        except Exception as e:  # noqa: BLE001 — L8 效用聚合失败不影响
            logger.warning("maybe_execute 执行失败: %s", e)
        # [2026-08-19 行动后果感知专项] action_outcome 源：环境变化幅度连续量
        # （env_changed→1.0；frame_diff 钳制 0-1；失败→0.0）——物理引擎训练目标源
        try:
            from common.L4_0_engines.cognitive.utility_signal import UtilitySignal
            if ar.get("ok"):
                if ar.get("env_changed"):
                    outcome = 1.0
                else:
                    fd = ar.get("frame_diff")
                    outcome = max(0.0, min(1.0, float(fd))) if fd is not None else 0.0
            else:
                outcome = 0.0
            UtilitySignal.get_instance().record(outcome, source="action_outcome")
        except Exception as e:  # noqa: BLE001 — L8 效用聚合失败不影响
            logger.warning("maybe_execute 执行失败: %s", e)
        hud = perception.setdefault("_hud", {})
        if ar["ok"]:
            parts = [f"动作[{ar['action']}]执行成功: {ar['detail']}"]
            if ar["env_changed"]:
                parts.append(f"环境变化已回读（探针 {ar['env'].get('before_size')}→{ar['env'].get('after_size')} 字节）")
            if ar["frame_diff"] is not None:
                parts.append(f"屏幕变化率 {ar['frame_diff']:.2f}")
            hud["action_result"] = "；".join(parts)
        else:
            hud["action_result"] = None
            hud["action_error"] = ar["outcome"]
        return ar

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "ActionLoopback (Phase 9-MCP P1)",
            "ok": self.ok,
            "enabled": self.enabled,
            "backend": self._backend,
            "failed_reason": self.failed_reason,
            "vs_reader_ok": self._vs_reader is not None,
            "action_log_count": len(self._action_log),
            "call_stats": dict(self._call_stats),
            "last_action": self._last_action,
        }


__all__ = ["ActionLoopback"]
