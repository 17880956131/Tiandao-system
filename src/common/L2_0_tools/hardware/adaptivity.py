# -*- coding: utf-8 -*-
"""AdaptivityCoordinator — 精度/硬件/算力三机制联动自适应决策器（P985 专项）

背景（P985 三机制联动闭环）：
  项目已有五块积木：
    ① 硬件探测 — L3_0_base/hardware/capabilities.py scan_hardware（9 个 _probe_*，活着）；
    ② 设备角色 — L2_0_tools/hardware/device_role.py（配置驱动降级链，活着）；
    ③ 算力扩容 — L4_0_engines/hardware/scaling_coordinator.py（P511 档位决策）+ compute_scheduler.yaml；
    ④ 算子后端 — L2_0_tools/hardware/kernel_backend.py（probe/dispatch 骨架，注册表仅 std）；
    ⑤ 精度治理 — L4_0_engines/training/whole_brain/precision_governance_mixin.py
       （逐叶子 fp16 cast，P748-3，机制完备但默认关=配置开关，非自适应）。
  缺的是「统一决策器」：把能力矩阵 + 配置收敛为一个 AdaptivePlan，并三路联动执行
    ① 训练精度 — precision_governance 双重门控（人工开关 + 自适应许可）；
    ② 算子分发 — kernel_backend 后端选择（auto 透传 probe 硬件判定）；
    ③ 权重加载 — 按档位转换 dtype（apply_weight_dtype / load_weights_adaptive）。

设计约束（P145/P363/P372/P748/P556）：
  - 配置驱动：决策规则全部来自 configs/systems/adaptivity.yaml（P372 第一层系统级）；
  - 默认零行为变化：本机（无 GPU/FP8、精度治理默认关）auto 决策 = fp32/std/auto，
    与现状完全一致；决策器无副作用（scan_hardware 有模块级快照缓存）；
  - 诚实边界（规则 Q）：fp8 未验证（P556 三重合否决基于 Arc 无 FP8 硬件），
    配置硬关（enabled=false），未来真 FP8 硬件 + 人工开启 + 实测通过才可能选中；
  - fp16_weights 是「配置开关 + 自适应许可」双重门控：决策器不越权替人工开启
    精度治理（enabled 仍需人工确认，P748 生产对照前置）；
  - 不建独立模块/训练器；决策器是 L2 工具，被 L4 训练引擎装配期消费
    （precision_governance_mixin._apply_precision_governance → 真实装配链）。

作者：豆包 Doubao
生成方式：AI 生成
生成模型：豆包（版本不可见，诚实约束）
生成日期：2026-11-01
工具来源：豆包
"""
from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("AdaptivityCoordinator")

LOG_TAG = "[P985-adapt]"

# 精度档位常量
PRECISION_FP32 = "fp32"
PRECISION_FP16_WEIGHTS = "fp16_weights"
PRECISION_FP8 = "fp8"

# kernel_backend 合法值（与 kernel_backend.py KNOWN_BACKENDS 对齐）
_KNOWN_KERNELS = {"auto", "std", "flashmla", "deepgemm", "deepep"}


@dataclass
class AdaptivePlan:
    """三机制联动决策产物（rationale 记录每条决策理由，可审计）。"""
    precision: str = PRECISION_FP32            # 训练精度档位
    kernel_backend: str = "auto"               # 算子后端（auto/std/专项名）
    weight_load_dtype: str = "auto"            # 权重加载目标 dtype（auto=跟随精度）
    device_hint: str = "cpu"                   # 设备提示（引用 DeviceRoleResolver，不重造）
    rationale: List[str] = field(default_factory=list)
    hardware_hint: str = ""
    decided_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AdaptivityCoordinator:
    """统一自适应决策器（单例，P985）。"""

    _instance: Optional["AdaptivityCoordinator"] = None

    @classmethod
    def get_instance(cls, config: Optional[Dict[str, Any]] = None) -> "AdaptivityCoordinator":
        if cls._instance is None:
            cls._instance = cls(config=config)
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        cls._instance = None

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._cfg = config
        if self._cfg is None:
            self._cfg = self._load_config()
        self._plan_cache: Optional[AdaptivePlan] = None

    def _load_config(self) -> Dict[str, Any]:
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config("adaptivity") or {}
            if isinstance(cfg, dict):
                return cfg.get("adaptivity", {}) or {}
            return {}
        except Exception as e:  # noqa: BLE001 — 配置缺失不阻断
            logger.warning("%s 配置加载失败，使用默认（零行为变化）: %s", LOG_TAG, e)
            return {}

    # ── 能力采集（复用 scan_hardware，不重造探测）─────────────────
    def _scan(self) -> Any:
        try:
            from common.L3_0_base.hardware.capabilities import scan_hardware
            return scan_hardware()
        except Exception as e:  # noqa: BLE001
            logger.warning("%s 硬件探测不可用（降级 cpu/fp32/std）: %s", LOG_TAG, e)
            return None

    # ── 精度决策 ─────────────────────────────────────────────
    def _decide_precision(self, cap: Any, pcfg: Dict[str, Any]) -> str:
        mode = str(pcfg.get("mode", "auto") or "auto")
        if mode != "auto":
            if mode in (PRECISION_FP32, PRECISION_FP16_WEIGHTS, PRECISION_FP8):
                return mode  # 显式配置（含人工开启后）尊重
            return PRECISION_FP32

        # auto：fp8 硬关（未验证）；fp16_weights 双重门控；否则 fp32 保底
        fp8 = pcfg.get("fp8", {}) or {}
        if bool(fp8.get("enabled", False)) and self._has_fp8(cap):
            return PRECISION_FP8

        fp16 = pcfg.get("fp16_weights", {}) or {}
        min_ram = float(fp16.get("min_ram_gb", 0.0) or 0.0)
        ram = float(getattr(cap, "ram_gb", 0.0) or 0.0) if cap is not None else 0.0
        if self._precision_governance_enabled() and ram >= min_ram:
            return PRECISION_FP16_WEIGHTS
        return PRECISION_FP32

    @staticmethod
    def _has_fp8(cap: Any) -> bool:
        # 能力矩阵现无 FP8 字段（不造探测）；真 FP8 硬件 + 字段扩展后才可能为 True。
        return False

    def _precision_governance_enabled(self) -> bool:
        """读 precision_governance.yaml 的 enabled（人工开关，决策器不越权）。"""
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config("precision_governance") or {}
            if isinstance(cfg, dict):
                p = cfg.get("precision", {}) or {}
                return bool(p.get("enabled", False))
            return False
        except Exception:  # noqa: BLE001
            return False

    # ── 算子后端决策 ─────────────────────────────────────────
    @staticmethod
    def _decide_kernel(kcfg: Dict[str, Any]) -> str:
        req = str(kcfg.get("requested", "auto") or "auto")
        return req if req in _KNOWN_KERNELS else "auto"

    # ── 权重加载 dtype 决策 ───────────────────────────────────
    def _decide_weight_dtype(self, wcfg: Dict[str, Any], precision: str) -> str:
        mode = str(wcfg.get("dtype", "auto") or "auto")
        if mode == "auto":
            return PRECISION_FP16_WEIGHTS if precision == PRECISION_FP16_WEIGHTS else PRECISION_FP32
        return mode if mode in (PRECISION_FP32, PRECISION_FP16_WEIGHTS) else PRECISION_FP32

    # ── 主决策入口 ───────────────────────────────────────────
    def decide(self, cap: Optional[Any] = None,
               config: Optional[Dict[str, Any]] = None) -> AdaptivePlan:
        """能力矩阵 + 配置 → 统一策略。cap 缺省时自动 scan_hardware（有快照缓存）。"""
        if self._plan_cache is not None and cap is None and config is None:
            return self._plan_cache
        cfg = config if config is not None else self._cfg
        if cap is None:
            cap = self._scan()
        pcfg = cfg.get("precision", {}) or {}
        kcfg = cfg.get("kernel_backend", {}) or {}
        wcfg = cfg.get("weight_load", {}) or {}
        precision = self._decide_precision(cap, pcfg)
        kernel = self._decide_kernel(kcfg)
        wdtype = self._decide_weight_dtype(wcfg, precision)
        plan = AdaptivePlan(
            precision=precision,
            kernel_backend=kernel,
            weight_load_dtype=wdtype,
            device_hint=self._device_hint(cap),
            hardware_hint=self._hardware_hint(cap),
            rationale=self._rationale(cap, precision, kernel, wdtype),
        )
        if cap is None and config is None:
            self._plan_cache = plan
        return plan

    @staticmethod
    def _device_hint(cap: Any) -> str:
        if cap is None:
            return "cpu"
        try:
            if getattr(cap, "cuda_available", False):
                return "cuda"
            if getattr(cap, "xpu_available", False):
                return "xpu"
        except Exception as e:
            logger.debug("_device_hint 操作失败: %s", e)
        return "cpu"

    @staticmethod
    def _hardware_hint(cap: Any) -> str:
        if cap is None:
            return "unavailable"
        try:
            parts = []
            if getattr(cap, "xpu_available", False):
                parts.append(f"xpu x{getattr(cap, 'xpu_device_count', 0)}")
            if getattr(cap, "cuda_available", False):
                parts.append(f"cuda x{getattr(cap, 'cuda_device_count', 0)}")
            ram = float(getattr(cap, "ram_gb", 0.0) or 0.0)
            if ram:
                parts.append(f"ram {ram:.0f}G")
            return " / ".join(parts) if parts else f"cpu-only ram {ram:.0f}G"
        except Exception:  # noqa: BLE001
            return "unknown"

    @staticmethod
    def _rationale(cap: Any, precision: str, kernel: str, wdtype: str) -> List[str]:
        r = []
        if precision == PRECISION_FP8:
            r.append("precision=fp8（显式配置；FP8 未在真机验证，启用前须实测——P556 边界）")
        elif precision == PRECISION_FP16_WEIGHTS:
            r.append("precision=fp16_weights（精度治理 enabled 且能力门满足——P748-3 机制）")
        else:
            r.append("precision=fp32（默认保底——Adam m/v 必须 fp32，P748 硬账）")
        if kernel == "auto":
            r.append("kernel=auto（由 kernel_backend.probe 按硬件判定；本机无加速后端→std）")
        else:
            r.append(f"kernel={kernel}（配置显式指定）")
        if wdtype == PRECISION_FP16_WEIGHTS:
            r.append("weight_load=fp16（跟随训练精度档位）")
        else:
            r.append("weight_load=fp32（训练保底；推理懒装载/GGUF 保持原路径）")
        return r

    # ── 三路联动执行 ─────────────────────────────────────────
    def allows_fp16_weights(self) -> bool:
        """供 PrecisionGovernanceMixin 双重门控：配置开关 + 自适应许可。"""
        return self.decide().precision == PRECISION_FP16_WEIGHTS

    def sync_kernel_backend(self, plan: Optional[AdaptivePlan] = None) -> Dict[str, Any]:
        """算子分发联动：把 plan.kernel_backend 喂给 kernel_backend 单例（幂等 probe）。"""
        plan = plan if plan is not None else self.decide()
        try:
            from common.L2_0_tools.hardware.kernel_backend import get_kernel_backend
            backend = get_kernel_backend({"kernel_backend": plan.kernel_backend})
            return backend.get_status()
        except Exception as e:  # noqa: BLE001
            logger.warning("%s kernel_backend 联动失败（回退 std）: %s", LOG_TAG, e)
            return {"active": "std", "error": str(e)[:80]}

    def apply_weight_dtype(self, state_dict: Dict[str, Any],
                           dtype: Optional[str] = None) -> Dict[str, Any]:
        """权重加载转换：按档位把浮点张量转目标精度（返回新 dict，不原地改）。

        语义（与 PrecisionGovernanceMixin 一致）：
          - fp16_weights → 浮点 weight/bias 转 half；
          - fp32 → 浮点张量保持/转回 fp32（幂等）；
          - 非浮点（int/long/bool）不动（诚实护栏，防破坏索引/计数张量）。
        """
        dtype = dtype if dtype is not None else self.decide().weight_load_dtype
        import torch
        target = torch.float16 if dtype == PRECISION_FP16_WEIGHTS else torch.float32
        out: Dict[str, Any] = {}
        converted = 0
        for k, v in state_dict.items():
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                if v.dtype != target:
                    out[k] = v.to(target)
                    converted += 1
                else:
                    out[k] = v
            else:
                out[k] = v
        logger.info("%s weight dtype 转换: target=%s, 转换 %d 个浮点张量", LOG_TAG, dtype, converted)
        return out

    def save_weights_adaptive(self, registry: Any, model_key: str,
                              state_dict: Dict[str, Any],
                              plan: Optional[AdaptivePlan] = None,
                              version: str = None, step: int = None,
                              loss: float = None, fmt: str = "safetensors") -> Dict[str, Any]:
        """保存侧联动（P985 存储闭环）：按决策档位转换 state_dict → StorageLayer 落盘。

        语义（诚实边界）：
          - fp16_weights 档位：浮点权重转 half 后保存（存储/分发形态减半）；
            注意：这是「落盘形态」，训练过程驻留仍 fp32（Adam m/v 硬账 P748）。
          - fp32 档位：原样保存（幂等）。
          - 非浮点张量（int/long/bool）不动（护栏，防破坏索引/计数）。
          - **只用于权重 state_dict（save_model_weights），绝不用于 save_checkpoint**：
            检查点含优化器 state（Adam m/v），整体转精度会破坏优化器语义，必须原样 fp32。
          - 内存提示（规则 W）：fp16 转换会产生临时副本（原驻留 + 转换副本），
            只应在「训练完成落盘/导出分发」时使用，不在训练循环内调用。
        """
        plan = plan if plan is not None else self.decide()
        import torch  # 局部导入，与 apply_weight_dtype 同模式
        target = PRECISION_FP16_WEIGHTS if plan.weight_load_dtype == PRECISION_FP16_WEIGHTS else PRECISION_FP32
        sd = state_dict
        converted = 0
        if target == PRECISION_FP16_WEIGHTS:
            sd = self.apply_weight_dtype(state_dict, PRECISION_FP16_WEIGHTS)
            for k, v in state_dict.items():
                if isinstance(v, torch.Tensor) and v.is_floating_point() and v.dtype != torch.float16:
                    converted += 1
        try:
            path = registry.save_model_weights(
                model_key, sd, version=version, step=step, loss=loss, fmt=fmt)
            return {"path": path, "dtype": target, "converted": converted,
                    "note": "权重落盘按决策档位；检查点仍原样 fp32（Adam state，P748）"}
        except Exception as e:  # noqa: BLE001 — 原始异常保留，不静默
            return {"path": None, "dtype": target, "converted": converted,
                    "error": str(e)[:120], "note": "保存失败（原始异常保留，不静默）"}

    def load_weights_adaptive(self, registry: Any, model_key: str,
                              plan: Optional[AdaptivePlan] = None) -> Dict[str, Any]:
        """权重加载联动：WeightRegistry 解析路径 + StorageLayer 加载 + 按档位转 dtype。

        不改 WeightRegistry 核心（最小侵入）；推理懒装载/GGUF 路径不走此入口（P910）。
        """
        plan = plan if plan is not None else self.decide()
        try:
            path = registry.resolve_model_path(model_key)
            if not path:
                path = registry.resolve_model(model_key)
            if not path:
                logger.warning("%s 模型 %s 无可用路径", LOG_TAG, model_key)
                return {"path": None, "state_dict": None, "dtype": plan.weight_load_dtype,
                        "note": "无可用路径（诚实）"}
            storage = registry._get_storage()
            if storage is None:
                return {"path": path, "state_dict": None, "dtype": plan.weight_load_dtype,
                        "note": "StorageLayer 不可用，仅解析路径（P985 诚实）"}
            data = storage.load(path)
            sd = data.get("state_dict") if isinstance(data, dict) and "state_dict" in data else data
            if isinstance(sd, dict) and sd:
                sd = self.apply_weight_dtype(sd, plan.weight_load_dtype)
            return {"path": path, "state_dict": sd, "dtype": plan.weight_load_dtype}
        except Exception as e:  # noqa: BLE001 — 原始异常保留，不静默
            return {"path": None, "state_dict": None, "dtype": plan.weight_load_dtype,
                    "error": str(e)[:120], "note": "加载失败（原始异常保留，不静默）"}
