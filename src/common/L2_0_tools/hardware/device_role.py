# -*- coding: utf-8 -*-
"""设备角色解析层 — 算子/模块→设备映射配置化（DeviceRole Registry）

解决痛点：算子/模块设备映射硬编码（device="cpu" 等），换设备要改源码。
本层把映射提升到配置层（configs/common/hardware/device_role_registry.yaml），
按可用性自动降级（L8），换设备只改 yaml 不改代码。

设计原则：
  - 控制核心（control_role）恒 CPU：编排/决策/协议/转译留 CPU
  - 算力核心：重计算算子/模块的 preferred 链（xpu→cuda→cpu）取第一个可用
  - preferred 为有序降级链；fallback 为兜底（preferred 全不可用时）
  - threshold：算子级阈值分流（元素数 ≥ threshold 走 preferred，否则走小算子设备）
  - L8：配置缺失/解析失败 → 全 cpu（零回归）
  - 复用 compute_probe.detect_compute 做可用性探测（不重造）

用法：
    from common.L2_0_tools.hardware.device_role import DeviceRoleResolver
    r = DeviceRoleResolver.get_instance()
    dev = r.resolve("training.concept_decoder")   # → "xpu"（自动降级）
    model.to(r.device("training.concept_decoder"))
    d = r.op_route("matmul", (2048, 2048))        # → "xpu"（阈值分流）
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

_logger = logging.getLogger("DeviceRoleResolver")

_DEFAULT_CFG = {}  # 缺失 → 全 cpu
_CONTROL_ROLE = "cpu"


def same_device(a: Any, b: Any) -> bool:
    """设备相等判断（归一化 index）。

    torch 2.13 的 device 相等性不归一化 index：device('xpu') != device('xpu:0')
    （cuda 同理）。直接 == 会把同一设备误判为不同 → 重复 .to()（无谓开销）。
    统一比较 (type, index or 0)。L8：解析失败兜底字符串比较。
    """
    try:
        import torch
        if not isinstance(a, torch.device):
            a = torch.device(str(a))
        if not isinstance(b, torch.device):
            b = torch.device(str(b))
        return a.type == b.type and (a.index or 0) == (b.index or 0)
    except Exception:  # noqa: BLE001 — L8
        return str(a) == str(b)


def resolve_device_default(explicit: Optional[str], role_path: str,
                           default: str = "cpu") -> str:
    """设备默认参数收口（B3）：显式参数 > 角色注册表 > 默认（cpu）。

    存量 device="cpu" 硬编码默认参数接入此 helper——调用方不传设备时按角色
    注册表解析（配置驱动，换机器/换 GPU 只改 yaml），传了显式值则尊重调用方。
    L8：注册表异常 → 默认值，零回归。
    """
    if explicit is not None:
        return explicit
    try:
        return DeviceRoleResolver.get_instance().resolve(role_path) or default
    except Exception:  # noqa: BLE001 — L8
        return default


class DeviceRoleResolver:
    """配置驱动设备角色解析（单例，L8 缺省全 cpu）"""

    _instance: Optional["DeviceRoleResolver"] = None
    _config_path: str = ""

    @classmethod
    def get_instance(cls, config_path: Optional[str] = None) -> "DeviceRoleResolver":
        """单例获取（配置驱动：首次创建可指定 config_path，后续忽略）。

        单例已存在时忽略 config_path（保持单例一致性）；测试/切换配置
        需先 reset_instance() 再以新路径重建。
        """
        if cls._instance is None:
            cls._instance = cls(config_path=config_path)
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        cls._instance = None

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = self._config_path or self._default_path()
        self._config_path = config_path
        self._cfg: Dict[str, Any] = _DEFAULT_CFG
        self._loaded = False
        self._activation: Dict[str, Any] = {
            "ok": False, "loaded": False, "path": config_path,
            "modules": {}, "degraded": [], "control_role": _CONTROL_ROLE,
        }
        self.load()

    @staticmethod
    def _default_path() -> str:
        # P327: 优先用配置路由加载
        try:
            from common.L3_0_base.config.config_router import get_config_path
            routed = get_config_path("device_role_registry", required=False)
            if routed:
                return routed
        except Exception as e:
            _logger.debug("_default_path 操作失败: %s", e)

        # 降级：原硬编码路径
        try:
            from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
            return str(PROJECT_ROOT / "configs" / "device_role_registry.yaml")
        except Exception:  # noqa: BLE001 — L8
            _base = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))
            return os.path.join(_base, "configs", "device_role_registry.yaml")

    # ── 加载 ──

    def load(self) -> bool:
        """加载角色注册表。L8：失败 → 空配置 + 全 cpu（不 crash）。"""
        try:
            import yaml
            with open(self._config_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            cfg = data.get("roles") or {}
            self._cfg = cfg
            self._control_role = (data.get("meta") or {}).get("control_role", "cpu")
            self._loaded = bool(cfg)
            self._activation.update({
                "ok": self._loaded, "loaded": self._loaded,
                "path": self._config_path, "control_role": self._control_role,
            })
            if not self._loaded:
                _logger.warning("设备角色注册表为空，回退全 cpu")
            return self._loaded
        except Exception as e:  # noqa: BLE001 — L8
            self._cfg = {}
            self._loaded = False
            self._activation.update({"ok": False, "loaded": False,
                                     "error": f"{type(e).__name__}: {e}"})
            _logger.warning("设备角色注册表加载失败(%s)，回退全 cpu", e)
            return False

    # ── 核心解析 ──

    def _resolve_preferred(self, pref: List[str]) -> Tuple[Optional[str], Optional[str]]:
        """按 preferred 有序降级链探测：返回 (chosen, reason)。

        复用 compute_probe.detect_compute 的可用性探测（xpu/cuda/mps/cpu）；
        "remote_pool"（跨设备算力池 V2）→ 远端池可用时选中，否则跳过继续降级。
        """
        try:
            from common.L2_0_tools.hardware.compute_probe import detect_compute
        except Exception:  # noqa: BLE001 — L8
            return None, "compute_probe 不可用"
        if not pref:
            return None, "无 preferred 设备声明"
        # 逐个探测（ordered chain），返回第一个可用
        for dev in pref:
            if dev == "cpu":
                return "cpu", None
            if dev == "remote_pool":
                if self._remote_has_nodes():
                    return "remote_pool", None
                continue
            info = detect_compute(dev)
            if info.get("chosen") == dev and info.get("devices", {}).get(dev, {}).get("available"):
                return dev, None
        return None, f"preferred {pref} 均不可用"

    def _remote_has_nodes(self) -> bool:
        """远端算力池可用性：enabled 且至少一个候选节点。L8：异常 → False。"""
        try:
            from common.L2_0_tools.hardware.remote_node_registry import RemoteNodeRegistry
            reg = RemoteNodeRegistry.get_instance()
            if not reg.is_enabled():
                return False
            return len(reg.get_best_peers(top_n=1)) > 0
        except Exception:  # noqa: BLE001 — L8
            return False

    def resolve_remote(self, role_path: str, op: Optional[str] = None,
                       top_n: int = 1) -> List[str]:
        """解析 remote 角色到候选远端节点 id 列表（编排器/调度层消费）。

        role_path: "remote.sense_offload" 等；op: 算子名（能力匹配）。
        L8：disabled/无节点/异常 → 空列表。
        """
        try:
            from common.L2_0_tools.hardware.remote_node_registry import RemoteNodeRegistry
            reg = RemoteNodeRegistry.get_instance()
            if not reg.is_enabled():
                return []
            # 角色路径到算子名：remote.sense_offload → sense_offload
            op_name = op or role_path.rsplit(".", 1)[-1]
            return list(reg.get_best_peers(op=op_name, top_n=max(1, int(top_n))))
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("远端节点解析失败(%s): %s", role_path, str(e)[:100])
            return []

    def resolve(self, role_path: str) -> str:
        """解析角色到实际设备字符串（含降级链）。

        Args:
            role_path: "training.concept_decoder" 或 "operator.matmul_large" 等
        Returns:
            设备字符串（"xpu"/"cuda"/"mps"/"cpu"），解析失败回退 cpu
        """
        if not self._loaded:
            return "cpu"
        node: Any = self._cfg
        for seg in role_path.split("."):
            if not isinstance(node, dict) or seg not in node:
                return "cpu"
            node = node[seg]
        if not isinstance(node, dict):
            return "cpu"
        pref = node.get("preferred", [])
        fallback = node.get("fallback", "cpu")
        if isinstance(pref, str):
            pref = [pref]
        chosen, reason = self._resolve_preferred(pref)
        if chosen is not None:
            self._note(role_path, chosen, None)
            return chosen
        self._note(role_path, str(fallback), reason)
        return fallback if fallback in ("cpu", "cuda", "xpu", "mps", "npu") else "cpu"

    def device(self, role_path: str):
        """解析角色到 torch.device 对象。

        "remote_pool" 为池语义（编排器消费，非物理设备）→ 回退 cpu（L8 防 torch 崩溃）。
        """
        import torch
        dev = self.resolve(role_path)
        return torch.device("cpu") if dev == "remote_pool" else torch.device(dev)

    def op_route(self, op_name: str, shape: Any) -> str:
        """算子级阈值分流：元素数 ≥ threshold 走大算子设备，否则小算子设备。

        Args:
            op_name: 算子名（"matmul"/"fft"/"softmax"/"embedding"）
            shape: 张量形状（tuple/list/int/张量）
        Returns:
            设备字符串（"xpu"/"cuda"/"cpu"）
        """
        try:
            if hasattr(shape, "numel"):
                n = int(shape.numel())
            elif isinstance(shape, (tuple, list)):
                n = 1
                for d in shape:
                    n *= int(d)
            elif isinstance(shape, int):
                n = shape
            else:
                n = 0
            large = self._cfg.get("operator", {}).get(f"{op_name}_large", {})
            small = self._cfg.get("operator", {}).get(f"{op_name}_small", {})
            thr = int(large.get("threshold", 0) or 0)
            if n >= thr and thr > 0 and large.get("preferred"):
                return self.resolve(f"operator.{op_name}_large")
            if small.get("preferred") or small.get("fallback"):
                return self.resolve(f"operator.{op_name}_small")
            return self.resolve(f"operator.{op_name}_large") if large else "cpu"
        except Exception:  # noqa: BLE001 — L8
            return "cpu"

    def control(self) -> str:
        """控制核心设备（恒 cpu，编排/决策/协议层用）。"""
        return self._control_role if self._control_role in ("cpu",) else "cpu"

    # ── 辅助 ──

    def _note(self, role_path: str, chosen: str, reason: Optional[str]) -> None:
        self._activation["modules"][role_path] = {"device": chosen, "reason": reason}
        if reason:
            self._activation.setdefault("degraded", []).append(
                {"role": role_path, "device": chosen, "reason": reason})

    def move_to_role(self, module: Any, role_path: str) -> bool:
        """按角色把 nn.Module 迁移到目标设备（L8：失败保持原设备）。

        Args:
            module: torch.nn.Module（含 .to）
            role_path: 角色路径
        Returns:
            bool 迁移是否执行（目标设备与当前相同 → False 无操作）
        """
        if module is None or not hasattr(module, "to"):
            return False
        try:
            import torch
            if not isinstance(module, torch.nn.Module):
                # [P494 修复] 非 nn.Module 组件（TrainerRegistry/AvatarEvolutionTrainer 等）不做设备迁移，
                # 否则 list(module.parameters()) 抛 "no attribute 'parameters'" 被 L8 吞成降级噪音。
                return False
            dev = self.resolve(role_path)
            if dev == "remote_pool":
                return False  # 池语义非物理设备，编排器分发；模型保持原设备（L8）
            target = torch.device(dev)
            # [修复 2026-08-18] list() 兼容任意 parameters() 返回形态（生成器/list）；
            # 无参数模块直接返回 False 无操作——原先 next() 遇空/非迭代器抛异常
            # 被 L8 吞并打 warning 噪音（lif_neuron_array/adaptive_lif_neuron 等）。
            params = list(module.parameters())
            if not params:
                return False
            cur = params[0].device
            if not same_device(cur, target):
                module.to(target)
                return True
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("模块 %s 迁移失败(%s)，保持原设备", role_path, e)
        return False

    def get_activation_report(self) -> Dict[str, Any]:
        """L13 激活报告：加载状态 + 每模块实际设备 + 降级原因。"""
        return dict(self._activation)


def get_module_device(module: Any) -> Optional[str]:
    """[P364] 获取模块所在设备（从第一个参数推断）。

    Args:
        module: torch.nn.Module 或有 parameters() 的对象

    Returns:
        设备字符串（如 "xpu", "cuda", "cpu"），无参数时返回 None
    """
    try:
        params = list(module.parameters())
        if params:
            return str(params[0].device)
    except Exception as e:
        _logger.debug("get_module_device 操作失败: %s", e)
    return None


def move_batch_to_device(batch: Dict[str, Any], device: Any) -> Dict[str, Any]:
    """[P364] 把 batch 中所有 tensor 移到目标设备（通用工具，所有组件可用）。

    解决设备不匹配问题：组件在 GPU/XPU，但 batch 在 CPU。

    Args:
        batch: 包含 tensor 的字典
        device: 目标设备（torch.device 或字符串）

    Returns:
        设备对齐后的 batch 字典（新字典，不修改原 batch）

    用法：
        from common.L2_0_tools.hardware.device_role import move_batch_to_device, get_module_device
        dev = get_module_device(self)
        batch = move_batch_to_device(batch, dev)
    """
    if batch is None or device is None:
        return batch

    try:
        import torch
        if isinstance(device, str):
            device = torch.device(device)

        moved = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                try:
                    moved[k] = v.to(device)
                except Exception:
                    moved[k] = v  # L8：移动失败保持原 tensor
            else:
                moved[k] = v
        return moved
    except Exception:
        return batch  # L8：任何异常返回原 batch


__all__ = ["DeviceRoleResolver", "get_module_device", "move_batch_to_device"]
