# -*- coding: utf-8 -*-
"""AdaptiveIntervalMixin — 双速间隔调度（P263/P269/P270/P271/P273）

从 WholeBrainTrainingEngine 拆分（2026-09-18），负责慢速机制的间隔管理：
- 硬件能力分 → 静态间隔缩放
- 运行期负载因子 → 动态间隔缩放
- 世代粒度对齐 → checkpoint/consolidate 对齐 epoch
- 步末钩子 → 到期机制触发

依赖主类持有：_intervals / _interval_adapt_cfg / _interval_history /
_global_step / _trainable_components / _get_epoch_steps / _epoch_alignment_cfg
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class AdaptiveIntervalMixin:
    """双速间隔调度 Mixin

    用法：主类继承本 Mixin，即可获得自适应间隔调度能力。
    依赖主类持有 _intervals / _interval_adapt_cfg 等实例属性。
    """

    # [P263] 统一计算图·双速间隔调度 --------------------------------------------
    def _hardware_score(self, hw=None) -> float:
        """[P270] 硬件能力分：ram_gb*weight_ram + logical_cores*weight_cores
        + gpu_bonus + npu_bonus（权重/加成来自 unified_training.yaml
        unified_engine.interval_adapt，配置驱动）。hw 为 OSAL scan_hardware()
        结果（HardwareCapability），缺省时现场扫描，失败返回 0。
        """
        try:
            if hw is None:
                from common.L3_0_base.hardware.capabilities import scan_hardware
                hw = scan_hardware()
            _cfg = getattr(self, "_interval_adapt_cfg", {}) or {}
            _ram = float(getattr(hw, "ram_gb", 0) or 0)
            _cores = float((getattr(hw, "cpu", {}) or {}).get("logical_cores", 0) or 0)
            _gpu = 1 if (getattr(hw, "xpu_available", False)
                         or getattr(hw, "cuda_available", False)
                         or getattr(hw, "openvino_devices", None)) else 0
            _npu = 1 if getattr(hw, "npu_available", False) else 0
            return (_ram * float(_cfg.get("weight_ram", 0.5))
                    + _cores * float(_cfg.get("weight_cores", 2.0))
                    + (_gpu * float(_cfg.get("gpu_bonus", 20)))
                    + (_npu * float(_cfg.get("npu_bonus", 10))))
        except Exception:  # noqa: BLE001 — L8 降级
            return 0.0

    def _runtime_load_factor(self, hw=None) -> float:
        """[P273] 运行期负载因子（0-1）：内存余量比 + CPU 占用率。
        load = mem_weight × ram_available/ram_gb
             + cpu_weight × (1 − cpu_percent/100)
        空闲→趋 1（间隔维持/略长）；吃紧/高占用→趋 0（间隔缩短防积累/OOM）。
        psutil 缺失或采样失败 → 回退纯内存信号；两者皆无 → 0.5（中性）。"""
        try:
            if hw is None:
                from common.L3_0_base.hardware.capabilities import scan_hardware
                hw = scan_hardware()
            _ram = float(getattr(hw, "ram_gb", 0) or 0)
            _avail = float(getattr(hw, "ram_available_gb", 0) or 0)
            _mem_lf = (_avail / _ram) if _ram > 0 else 0.5
            _mem_lf = max(0.0, min(1.0, _mem_lf))
            _rt = (getattr(self, "_interval_adapt_cfg", {}) or {}).get("runtime", {}) or {}
            _mw = float(_rt.get("mem_weight", 0.6) or 0.6)
            _cw = float(_rt.get("cpu_weight", 0.4) or 0.4)
            _cpu_lf = 0.5
            try:
                if os.name == "nt":
                    # [P515 修复] Windows 去 psutil（Job Object 下可触发静默退出/崩溃）；
                    # CPU 负载非进程/内存类，保守 0.5 中性（内存信号已覆盖负载因子）。
                    _cw = 0.0
                else:
                    import psutil  # noqa: WPS433 — 可选依赖，缺失降级
                    _cpu_lf = max(0.0, min(1.0, 1.0 - psutil.cpu_percent(interval=0.05) / 100.0))
            except Exception:  # noqa: BLE001 — L8 降级
                _cw = 0.0
            _lf = max(0.0, min(1.0, _mw * _mem_lf + _cw * _cpu_lf))
            self._last_load_factor = _lf  # [P273] 供日志/审计
            return _lf
        except Exception:  # noqa: BLE001 — L8 降级
            self._last_load_factor = 0.5
            return 0.5

    def adapt_intervals(self, hw=None, runtime: bool = False, scope: Optional[str] = None) -> Dict[str, int]:
        """[P270] 间隔自适应（P263 第 2 条）：按硬件能力分缩放慢速机制间隔。

        scale = clamp(score / base_score, min_scale, max_scale)；
        intervals 各项乘 scale 取整（≥1）；fast_step 恒 1（快速层每步）。
        [P273] runtime=True 时叠加运行期负载：scale 乘
        (idle_weight + load_weight × load_factor)——内存吃紧 → 间隔缩短。
        [P273] 每次自适应在 self._interval_history 记录快照
        （step/scope/scale/load/intervals），供 run json 长时程审计。
        入口：load_config 后自动调用（interval_adapt.enabled），
        也供 SIOF 等模型规模变化方显式调用（on_model_scale_change）。
        返回缩放后的间隔表（原 _intervals 被覆盖，可读可审计）。
        """
        _cfg = getattr(self, "_interval_adapt_cfg", {}) or {}
        _base = float(_cfg.get("base_score", 50) or 50)
        _min = float(_cfg.get("min_scale", 0.5) or 0.5)
        _max = float(_cfg.get("max_scale", 2.0) or 2.0)
        _score = self._hardware_score(hw)
        if _base <= 0:
            return dict(self._intervals)
        _scale = max(_min, min(_max, _score / _base))
        if runtime:
            _rt = (_cfg.get("runtime", {}) or {})
            if bool(_rt.get("enabled", True)):
                _idle = float(_rt.get("idle_weight", 0.6) or 0.6)
                _load = float(_rt.get("load_weight", 0.4) or 0.4)
                _lf = self._runtime_load_factor(hw)
                _scale *= max(_min / _max, (_idle + _load * _lf))
        adapted = {}
        for _k, _v in self._intervals.items():
            if _k == "fast_step":
                adapted[_k] = 1
                continue
            adapted[_k] = max(1, int(round(_v * _scale)))
        self._intervals = adapted
        _scope = scope or ("runtime" if runtime else "static")
        try:
            _hist = getattr(self, "_interval_history", None)
            if _hist is None:
                _hist = []
                self._interval_history = _hist
            _hist.append({
                "step": int(getattr(self, "_global_step", 0) or 0),
                "scope": _scope,
                "scale": round(_scale, 4),
                "load_factor": round(getattr(self, "_last_load_factor", 0.5), 4),
                "intervals": dict(adapted),
            })
        except Exception as e:
            logger.debug("adapt_intervals 操作失败: %s", e)
        _tag = "运行期" if runtime else ("规模" if _scope == "scale" else "")
        print(f"[P270] 间隔自适应{_tag}: 能力分={_score:.1f} 负载={getattr(self,'_last_load_factor',0.5):.2f} "
              f"缩放={_scale:.2f} → {adapted}", flush=True)
        return dict(self._intervals)

    def on_model_scale_change(self, scale_factor: float = 1.0) -> Dict[str, int]:
        """[P270] 模型规模变化联动（SIOF 扩层/扩维时调用）：

        模型参数量增大 → 慢速机制间隔应更长（大模型训练更慢、状态积累更缓）。
        以 scale_factor（参数倍率）直接缩放 intervals（再乘 clamp 到
        [1, max_interval]），并叠加硬件自适应结果。
        返回最终间隔表。SIOF 调用点接入由后续专项完成（接口已就绪）。
        """
        _cfg = getattr(self, "_interval_adapt_cfg", {}) or {}
        _cap = float(_cfg.get("max_scale", 2.0) or 2.0) * 4.0  # 模型缩放上限放宽
        for _k, _v in self._intervals.items():
            if _k == "fast_step":
                continue
            self._intervals[_k] = max(1, min(
                int(round(_v * max(1.0, float(scale_factor)))),
                int(max(1, _v) * _cap)))
        try:
            _hist = getattr(self, "_interval_history", None)
            if _hist is None:
                _hist = []
                self._interval_history = _hist
            _hist.append({
                "step": int(getattr(self, "_global_step", 0) or 0),
                "scope": "scale",
                "scale": round(float(scale_factor), 4),
                "load_factor": round(getattr(self, "_last_load_factor", 0.5), 4),
                "intervals": dict(self._intervals),
            })
        except Exception as e:
            logger.debug("on_model_scale_change 操作失败: %s", e)
        print(f"[P270] 模型规模联动: scale_factor={scale_factor} "
              f"→ {dict(self._intervals)}", flush=True)
        return dict(self._intervals)

    def interval_due(self, name: str, step: int) -> bool:
        """慢速机制是否到期：step % interval == 0（interval 缺省 1=每步）。

        [P269] 修复：__init__ 即初始化 _intervals（类常量默认表），
        不再依赖 load_config 才能生效；异常时保守返回 False
        （防慢速机制在配置异常时每步抖动——此前 except→True 的隐式 bug）。
        """
        try:
            return step % max(1, int(self._intervals.get(name, 1))) == 0
        except Exception:  # noqa: BLE001 — L8 保守不触发
            return False

    def _flush_writeback_all(self) -> None:
        """[P269] writeback 公共执行：遍历注册组件 flush_fast_weights()
        （TTT fast weight pending → Parameter 慢速落盘）。

        训练步末（on_step_end）与推理步末（infer_and_collect）共用，
        禁重复实现；任一组件失败 L8 降级不中断循环。
        """
        try:
            for _comp in self._trainable_components.values():
                _flush = getattr(_comp, "flush_fast_weights", None)
                if callable(_flush):
                    _flush()
        except Exception as e:
            logger.debug("_flush_writeback_all 操作失败: %s", e)

    def _epoch_steps_safe(self) -> int:
        """[P271] 安全获取世代步数（_get_epoch_steps 缺省 100，失败回退 100）。"""
        try:
            _es = int(self._get_epoch_steps() or 100)
            return _es if _es > 0 else 100
        except Exception:  # noqa: BLE001 — L8 降级
            return 100

    def align_intervals_to_epoch(self) -> Dict[str, int]:
        """[P271] 世代粒度对齐（P263 第 4 条）：checkpoint/consolidate 间隔
        取 epoch_steps 的约数（≤ 当前间隔的最大约数）→ 世代末自然到期，
        即"世代落盘 = 一次完整慢速固化"。writeback/compression/governance
        /grad_diag 不强制对齐（迭代机制，与世代无关）。配置驱动：
        epoch_alignment.align_checkpoint / align_consolidate。
        """
        _cfg = getattr(self, "_epoch_alignment_cfg", {}) or {}
        if not bool(_cfg.get("enabled", True)):
            return dict(self._intervals)
        _es = self._epoch_steps_safe()
        _divs = [d for d in range(1, _es + 1) if _es % d == 0]
        _align = {
            "checkpoint": bool(_cfg.get("align_checkpoint", True)),
            "consolidate": bool(_cfg.get("align_consolidate", True)),
        }
        for _name, _flag in _align.items():
            if not _flag:
                continue
            _cur = max(1, int(self._intervals.get(_name, 1)))
            _cand = [d for d in _divs if d <= _cur]
            _new = _cand[-1] if _cand else 1
            if _new != _cur:
                self._intervals[_name] = _new
        print(f"[P271] 世代对齐: epoch_steps={_es} "
              f"→ {dict(self._intervals)}", flush=True)
        return dict(self._intervals)

    def on_step_end(self, step: int) -> List[str]:
        """训练步末周期钩子：收集本步到期的慢速机制并执行其中引擎侧动作。

        触发清单写回 metrics（interval_triggered），供审计/可视化。
        - writeback：遍历注册组件，调用 flush_fast_weights()（TTT fast weight
          pending → Parameter 慢速落盘，防每步 copy_ 持续漂移）；
        - 其余机制（consolidate/compression/governance/checkpoint/grad_diag）
          由组件内部节流或既有钩子负责，此处仅登记到期状态（禁重复实现）。
        """
        fired: List[str] = []
        for _name in ("fast_step", "consolidate", "writeback", "compression",
                      "governance", "checkpoint", "grad_diag"):
            if self.interval_due(_name, step):
                fired.append(_name)
        if self.interval_due("writeback", step):
            self._flush_writeback_all()
        # [P271] 世代末强制固化：世代末（step % epoch_steps == 0）即使
        #   writeback 间隔不整除世代步数，也强制 flush 一次，保证世代边界
        #   权重一致（"世代落盘 = 一次完整慢速固化"）。
        _ea = getattr(self, "_epoch_alignment_cfg", {}) or {}
        if (bool(_ea.get("enabled", True))
                and bool(_ea.get("force_flush_at_epoch_end", True))):
            try:
                _es = self._epoch_steps_safe()
                if _es and step > 0 and step % _es == 0:
                    self._flush_writeback_all()
                    fired.append("epoch_end")
            except Exception as e:
                logger.debug("on_step_end 操作失败: %s", e)
        # [P273] 运行期负载自适应：按 runtime.interval 周期重算间隔表
        #   （内存余量比 → scale 动态缩放；配置驱动，L8 降级）。
        _rt = (getattr(self, "_interval_adapt_cfg", {}) or {}).get("runtime", {}) or {}
        if bool(_rt.get("enabled", True)) and step > 0 and step % max(1, int(_rt.get("interval", 100))) == 0:
            try:
                self.adapt_intervals(runtime=True)
                fired.append("runtime_adapt")
            except Exception as e:
                logger.debug("on_step_end 操作失败: %s", e)
        return fired

    # ── [P354 合并] 用户交互让位 ──────────────────────────────────────
    def record_user_interaction(self):
        """[P354] 记录用户交互事件（服务优先，训练让位）

        用户交互后一段时间内暂停训练，避免抢资源。
        由前端交互入口调用（如 chat 发送、按钮点击等）。
        """
        import time
        self._last_interaction_at = time.time()
        try:
            _logger.debug("用户交互记录，训练让位")
        except Exception as e:
            logger.debug("record_user_interaction 操作失败: %s", e)

    def is_deferred_by_interaction(self) -> bool:
        """[P354] 检查是否因用户交互而训练让位

        Returns:
            True = 最近有交互，训练应让位
            False = 无交互，可以训练
        """
        import time
        defer_s = float(
            (getattr(self, "_interval_adapt_cfg", {}) or {})
            .get("interaction_defer_s", 30.0)
        )
        last = getattr(self, "_last_interaction_at", 0.0) or 0.0
        if last <= 0:
            return False
        elapsed = time.time() - last
        return elapsed < defer_s

    # ── [P354 合并] 反馈缓冲触发训练 ──────────────────────────────────
    def init_feedback_buffer(self, threshold: int = 10):
        """[P354] 初始化反馈缓冲区

        积累用户反馈，达到阈值才触发批量训练，避免碎片化改参数。
        """
        self._feedback_buffer = []
        self._feedback_threshold = int(threshold)

    def add_feedback(self, feedback):
        """[P354] 添加一条反馈到缓冲区"""
        if not hasattr(self, "_feedback_buffer"):
            self.init_feedback_buffer()
        self._feedback_buffer.append(feedback)
        # 上限保护
        if len(self._feedback_buffer) > self._feedback_threshold * 2:
            self._feedback_buffer = self._feedback_buffer[-self._feedback_threshold:]

    def should_trigger_training(self) -> bool:
        """[P354] 判断是否应该触发批量训练

        条件：
        1. 反馈缓冲区满
        2. 没有用户交互让位
        """
        if self.is_deferred_by_interaction():
            return False
        if not hasattr(self, "_feedback_buffer"):
            return False
        return len(self._feedback_buffer) >= self._feedback_threshold

    def consume_feedback(self) -> list:
        """[P354] 消费反馈缓冲区（训练后清空）"""
        if not hasattr(self, "_feedback_buffer"):
            return []
        fb = self._feedback_buffer.copy()
        self._feedback_buffer.clear()
        return fb

    # ── [P437B-优化点7] 运行时资源三态状态机（活跃/节能/空闲） ──
    def _load_resource_state_cfg(self) -> Dict[str, Any]:
        """加载三态配置（unified_training.yaml unified_engine.resource_state）"""
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _ue = (load_yaml_config("unified_training") or {}).get("unified_engine", {}) or {}
            return _ue.get("resource_state", {}) or {}
        except Exception:
            return {}

    def _power_mode_is_battery(self) -> bool:
        """电池供电检测（OSAL get_power_mode；失败按非电池处理）"""
        try:
            from common.L3_0_base.os_abstraction import get_os_adapter
            return get_os_adapter().get_power_mode() == "battery"
        except Exception:
            return False

    def evaluate_resource_state(self, step: int) -> str:
        """[P437B-优化点7] 运行时资源三态评估（活跃/节能/空闲）

        判定（配置驱动 unified_training.yaml unified_engine.resource_state）：
        1. 用户交互让位 → 活跃（训练让位，保持正常间隔）；
        2. 电池 + CPU 低负载（< idle_cpu_threshold） + 无交互 → 空闲；
        3. 电池 + CPU 中低负载（< power_save_cpu_threshold） → 节能；
        4. 否则 → 活跃。
        状态变化记录到 _resource_state_history 供审计。
        返回当前状态名；失败 L8 降级 'active'。
        """
        try:
            cfg = self._load_resource_state_cfg()
            if not bool(cfg.get("enabled", True)):
                return "active"
            cur = getattr(self, "_resource_state", "active")
            triggers = cfg.get("triggers", {}) or {}

            # 1. 用户交互让位 → 活跃
            if self.is_deferred_by_interaction():
                new_state = "active"
            else:
                # _runtime_load_factor 是"空闲度"（高=空闲）→ CPU% = 100 - load*100
                _lf = self._runtime_load_factor()
                cpu = max(0.0, min(100.0, 100.0 - _lf * 100.0))
                battery = self._power_mode_is_battery()
                if bool(triggers.get("battery_required", True)) and not battery:
                    new_state = "active"
                elif cpu < float(triggers.get("idle_cpu_threshold", 5.0)):
                    new_state = "idle"
                elif cpu < float(triggers.get("power_save_cpu_threshold", 15.0)):
                    new_state = "power_save"
                else:
                    new_state = "active"

            # 状态变化审计
            if new_state != cur:
                hist = getattr(self, "_resource_state_history", None)
                if hist is None:
                    hist = []
                    self._resource_state_history = hist
                hist.append({
                    "step": int(step),
                    "from": cur,
                    "to": new_state,
                    "cpu": round(cpu, 1) if "cpu" in locals() else None,
                })
                self._resource_state = new_state

            # 状态 → 间隔缩放（乘到慢速间隔）
            scale = float((cfg.get("states", {}) or {})
                          .get(new_state, {}).get("interval_scale", 1.0))
            for _k in ("consolidate", "writeback", "compression",
                       "governance", "checkpoint", "grad_diag"):
                base = getattr(self, "_intervals", {}).get(_k, 1)
                self._intervals[_k] = max(1, int(round(base * scale)))
            return new_state
        except Exception as e:
            logger.debug("[P437B] 资源三态评估失败(L8): %s", str(e)[:80])
            return "active"

    def resource_state(self) -> str:
        """当前资源状态（查询接口）"""
        return getattr(self, "_resource_state", "active")
