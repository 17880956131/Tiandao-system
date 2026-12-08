# -*- coding: utf-8 -*-
"""
P543 包4a · 装配前内存预算闸门（实例化之前的硬失败门）

口径固定（与 tmp/p543_rootcause/s3_memory_budget.md §三一致）：
    ΔWS_i = P_i × (4 + 4·g_i + 8·g_i) + A_i
          = P_i × 16 B   （g_i=1，全量可训：权重4 + 梯度4 + AdamW m/v 8）
          + A_i           （激活与临时缓冲，保守上界）
    B_avail = cap65 − WS_now − R_reserve
    cap65   = usage_cap_ratio × M_total
    M_total 运行时读 psutil.virtual_memory().total，禁止写死成本机常量。

设计要点：
- 闸门在 nn.Module.__init__ 之前调用，实例化一旦发生权重已分配，事后拒绝等于白加载。
- pinned 组件先占位：预算计算前先把 pinned 的 ΔWS 扣掉，剩余再给非 pinned。
- 超限硬失败：抛 memory_budget_exceeded，禁止降级为 skip/warning/continue。
- 与 P484/P866 offload/reclaim 不冲突：本闸门是"实例化之前"的门，不替代运行时回收。

配置归属：第一层系统级（configs/systems/，规则〇点七）。
"""
from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("memory_budget_gate")

# 日志 tag：每个插入点一行结构化日志
_LOG_TAG = "[MEMBUDGET]"


class memory_budget_exceeded(RuntimeError):
    """装配前内存预算不足，硬失败。禁止在调用方 catch 后降级为 skip。

    必带三要素：component / need / avail。
    """

    def __init__(self, component: str, need_bytes: float, avail_bytes: float,
                 site: str = "", reason: str = ""):
        self.component = component
        self.need_bytes = float(need_bytes)
        self.avail_bytes = float(avail_bytes)
        self.site = site
        self.reason = reason
        super().__init__(
            f"[MEMBUDGET] memory_budget_exceeded: component={component} "
            f"need={need_bytes/1048576:.1f}MB avail={avail_bytes/1048576:.1f}MB "
            f"site={site} reason={reason}"
        )


@dataclass
class _GateConfig:
    enabled: bool = True
    usage_cap_ratio: float = 0.65          # 规则W：训练 WS ≤ 65% 总内存
    pinned: List[str] = field(default_factory=lambda: ["auditory_encoder"])
    reserve_bytes: int = 1_073_741_824      # R_reserve = 1.0 GiB（推导见模块 docstring/报告）
    activation_mb_per_m_param: float = 2.0 # A_i 保守上界：2 MB / 百万参数
    bytes_per_param_trainable: int = 16    # 权重4 + 梯度4 + AdamW m/v 8（g_i=1）
    bytes_per_param_frozen: int = 4         # 冻结组件：只占权重
    params_estimate: Dict[str, int] = field(default_factory=dict)
    unknown_params_estimate: int = 2_000_000  # 未知组件默认按 2M 参估（保守）
    hard_fail: bool = True                 # 超限是否抛异常（false=仅日志，仅调试用）
    log_to_file: bool = True
    log_file: str = "logs/memory_gate.jsonl"


class MemoryBudgetGate:
    """装配前内存预算闸门（进程内单例）。

    用法：
        gate = MemoryBudgetGate.get_instance()
        gate.assert_room(site="whole_brain_component_mixin:512",
                        component_id="vision_encoder",
                        params=2_000_000,
                        trainable=True)
        # 之后才执行 comp_class(**init_kwargs)
    """

    _instance: Optional["MemoryBudgetGate"] = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._cfg = self._load_config()
        self._pinned_loaded: set = set()
        self._pinned_remaining_reserved: Dict[str, int] = {}
        self._checked_count = 0
        self._denied_count = 0
        # 初始化时先把 pinned 的预算占位算好
        self._pre_reserve_pinned()

    @classmethod
    def get_instance(cls) -> "MemoryBudgetGate":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_for_test(cls) -> None:
        """测试后重置单例（仅 tmp/ 脚本用）。"""
        with cls._lock:
            cls._instance = None

    # ── 配置 ────────────────────────────────────────────────────────
    def _load_config(self) -> _GateConfig:
        cfg = _GateConfig()
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            # 自动扫描注册：configs/systems/memory_budget.yaml → long=systems_memory_budget
            data = load_yaml_config("systems_memory_budget", required=False)
            if data is None:
                # 短名兜底
                data = load_yaml_config("memory_budget", required=False)
            if isinstance(data, dict):
                for k in ("enabled", "usage_cap_ratio", "reserve_bytes",
                          "activation_mb_per_m_param", "bytes_per_param_trainable",
                          "bytes_per_param_frozen", "unknown_params_estimate",
                          "hard_fail", "log_to_file", "log_file"):
                    if k in data and data[k] is not None:
                        setattr(cfg, k, data[k])
                if isinstance(data.get("pinned"), list):
                    # 合并默认 auditory_encoder（任务书硬要求）
                    pins = list(data["pinned"])
                    if "auditory_encoder" not in pins:
                        pins.append("auditory_encoder")
                    cfg.pinned = pins
                if isinstance(data.get("params_estimate"), dict):
                    cfg.params_estimate = {
                        str(k): int(v)
                        for k, v in data["params_estimate"].items()
                    }
        except Exception as e:
            logger.warning("%s 配置加载失败，用默认值: %s", _LOG_TAG, e)
        return cfg

    # ── 系统水位 ────────────────────────────────────────────────────
    @staticmethod
    def _read_system_memory() -> Dict[str, float]:
        """运行时读系统内存（psutil）。返回 bytes。"""
        import psutil
        vm = psutil.virtual_memory()
        proc = psutil.Process(os.getpid())
        rss = proc.memory_info().rss
        return {
            "total_bytes": float(vm.total),
            "available_bytes": float(vm.available),
            "used_bytes": float(vm.used),
            "proc_rss_bytes": float(rss),
        }

    def cap_bytes(self) -> float:
        mem = self._read_system_memory()
        return float(self._cfg.usage_cap_ratio) * mem["total_bytes"]

    def _read_train_config_max_memory_gb(self) -> Optional[float]:
        """只读 unified_training.yaml 的 performance.max_memory_gb。
        不修改该文件；缺失/为 0/异常 → None（回退 ratio 口径）。
        """
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            data = load_yaml_config("unified_training", required=False)
            if not isinstance(data, dict):
                return None
            perf = data.get("performance", {}) or {}
            v = perf.get("max_memory_gb", None)
            if v is None or float(v) <= 0:
                return None
            return float(v)
        except Exception as e:
            logger.warning("_read_train_config_max_memory_gb 执行失败: %s", e)
            return None

    def available_budget_bytes(self) -> Dict[str, float]:
        """当前剩余可用预算（bytes）。已扣掉 pinned 占位。

        WS cap 回归规则W 单一口径：cap = usage_cap_ratio × M_total。
        performance.max_memory_gb 是训练张量/单步峰值预算（P426 batch 口径），
        不是进程 WS 上限——只作 train_tensor_cap 字段记录进日志，不参与 WS 比较。
        """
        mem = self._read_system_memory()
        cap = self._cfg.usage_cap_ratio * mem["total_bytes"]
        train_cap_gb = self._read_train_config_max_memory_gb()
        # WS_now = 当前进程 RSS（规则W 管的是训练进程 WS）
        ws_now = mem["proc_rss_bytes"]
        # pinned 占位总量（尚未实例化的 pinned 也先扣）
        pinned_reserved = sum(self._pinned_remaining_reserved.values())
        avail = cap - ws_now - self._cfg.reserve_bytes - pinned_reserved
        return {
            "total_bytes": mem["total_bytes"],
            "cap_bytes": cap,
            "cap_src": "ratio",
            "train_tensor_cap_gb": train_cap_gb,
            "ratio_cap_gb": cap / 1073741824.0,
            "ws_now_bytes": ws_now,
            "reserve_bytes": float(self._cfg.reserve_bytes),
            "pinned_reserved_bytes": float(pinned_reserved),
            "avail_bytes": avail,
        }

    # ── ΔWS 估算 ──────────────────────────────────────────────────
    def estimate_delta_bytes(self, component_id: str, params: Optional[int] = None,
                             trainable: bool = True) -> Dict[str, float]:
        """估算单组件 ΔWS（bytes）。"""
        if params is None:
            params = int(self._cfg.params_estimate.get(
                component_id, self._cfg.unknown_params_estimate))
        bytes_per_param = (self._cfg.bytes_per_param_trainable if trainable
                           else self._cfg.bytes_per_param_frozen)
        weight_grad_opt = params * bytes_per_param
        activation = (params / 1_000_000.0) * self._cfg.activation_mb_per_m_param * 1048576.0
        return {
            "params": params,
            "bytes_per_param": bytes_per_param,
            "weight_grad_opt_bytes": float(weight_grad_opt),
            "activation_bytes": float(activation),
            "delta_bytes": float(weight_grad_opt + activation),
        }

    # ── pinned 占位 ────────────────────────────────────────────────
    def _pre_reserve_pinned(self) -> None:
        """初始化时把 pinned 组件的预算先扣掉。"""
        for cid in self._cfg.pinned:
            est = self.estimate_delta_bytes(cid, trainable=True)
            self._pinned_remaining_reserved[cid] = int(est["delta_bytes"])

    def is_pinned(self, component_id: str) -> bool:
        return component_id in self._cfg.pinned

    # ── 核心检查 ───────────────────────────────────────────────────
    def assert_room(self, site: str, component_id: str,
                    params: Optional[int] = None,
                    trainable: bool = True) -> Dict[str, Any]:
        """实例化之前调用。放不下则抛 memory_budget_exceeded。

        Returns:
            检查结果 dict（含 total/avail/need/decision/pinned）。
        """
        if not self._cfg.enabled:
            return {"decision": "disabled", "site": site, "component": component_id}

        budget = self.available_budget_bytes()
        est = self.estimate_delta_bytes(component_id, params=params, trainable=trainable)
        need = est["delta_bytes"]
        avail = budget["avail_bytes"]
        pinned = self.is_pinned(component_id)

        # pinned 组件：如果它已经占位，扣减占位（实例化后真实 WS 会涨，但占位先释放）
        if pinned and component_id in self._pinned_remaining_reserved:
            # 该 pinned 组件正在实例化，占位转真实
            self._pinned_remaining_reserved.pop(component_id, None)
            self._pinned_loaded.add(component_id)
            # pinned 组件的 need 不额外占"剩余预算"（它已经在初始占位里扣过了）
            decision = "allow_pinned"
        else:
            # 非 pinned：先查基线是否已经溢出（pinned 占位 + 当前 WS 已超 cap65）
            if avail < 0:
                decision = "deny_baseline"
            elif need <= avail:
                decision = "allow"
            else:
                decision = "deny"

        self._checked_count += 1
        if decision in ("deny", "deny_baseline"):
            self._denied_count += 1

        # pinned 计数（已加载 + 仍在占位的）
        pinned_count = len(self._cfg.pinned)

        # 结构化日志行
        log_line = (
            f"{_LOG_TAG} site={site} "
            f"total={budget['total_bytes']/1073741824:.2f}GiB "
            f"cap={budget['cap_bytes']/1073741824:.2f}GiB "
            f"cap_src={budget['cap_src']} "
            f"train_tensor_cap={budget.get('train_tensor_cap_gb', 0):.2f}GiB "
            f"ws_now={budget['ws_now_bytes']/1048576:.1f}MB "
            f"reserve={budget['reserve_bytes']/1048576:.1f}MB "
            f"avail={avail/1048576:.1f}MB "
            f"need={need/1048576:.1f}MB "
            f"decision={decision} "
            f"pinned={pinned_count} "
            f"component={component_id} "
            f"params={est['params']:,}"
        )
        if decision in ("deny", "deny_baseline"):
            logger.warning(log_line)
        else:
            logger.info(log_line)

        self._append_jsonl({
            "site": site, "component": component_id,
            "total_gib": budget["total_bytes"]/1073741824,
            "cap_gib": budget["cap_bytes"]/1073741824,
            "cap_src": budget["cap_src"],
            "train_tensor_cap_gb": budget.get("train_tensor_cap_gb"),
            "ws_now_mb": budget["ws_now_bytes"]/1048576,
            "reserve_mb": budget["reserve_bytes"]/1048576,
            "avail_mb": avail/1048576, "need_mb": need/1048576,
            "decision": decision, "pinned": pinned_count,
            "params": est["params"],
        })

        if decision in ("deny", "deny_baseline") and self._cfg.hard_fail:
            raise memory_budget_exceeded(
                component=component_id,
                need_bytes=need,
                avail_bytes=avail,
                site=site,
                reason=f"delta_ws={need/1048576:.1f}MB avail={avail/1048576:.1f}MB "
                       f"decision={decision} "
                       f"(cap={budget['cap_bytes']/1073741824:.2f}GiB "
                       f"cap_src={budget['cap_src']} "
                       f"ws_now={budget['ws_now_bytes']/1048576:.1f}MB "
                       f"reserve={budget['reserve_bytes']/1048576:.1f}MB "
                       f"pinned_reserved={budget['pinned_reserved_bytes']/1048576:.1f}MB)"
            )

        return {
            "decision": decision,
            "site": site,
            "component": component_id,
            "need_bytes": need,
            "avail_bytes": avail,
            "pinned": pinned,
            "params": est["params"],
        }

    # ── 日志文件 ───────────────────────────────────────────────────
    def _append_jsonl(self, record: Dict[str, Any]) -> None:
        if not self._cfg.log_to_file:
            return
        try:
            import json
            from common.L5_0_core.path_canon import path_canon
            path = path_canon.canonicalize(self._cfg.log_file)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            record = dict(record)
            record["ts"] = __import__("datetime").datetime.now().isoformat(timespec="seconds")
            record["gate"] = "p543-membudget-v1"
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.warning("_append_jsonl 执行失败: %s", e)


# 便捷函数
def assert_room(site: str, component_id: str,
                params: Optional[int] = None,
                trainable: bool = True) -> Dict[str, Any]:
    """模块级便捷入口。"""
    return MemoryBudgetGate.get_instance().assert_room(
        site=site, component_id=component_id, params=params, trainable=trainable)
