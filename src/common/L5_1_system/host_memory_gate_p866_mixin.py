"""[P1038 阶段化重构 第一片] 宿主内存保护门 Mixin。

从 training_step_mixin.unified_train_step 开头抽离的 P866-P4 宿主内存保护门闸。
阶段化重构不同于纯物理搬移：共享状态改为显式方法返回值，按"行为等价"门禁验证。

行为契约：
- 放行（含探测失败自吞、配置异常降级）返回 None；
- 物理空闲内存低于危险线时返回跳过 dict（结构与原内联 return 一致）。

创建时间：2026-11-19
依赖：config_router（unified_training.memory_reclaim）、os_abstraction.win32_ctypes、psutil
"""


import logging
_logger = logging.getLogger(__name__)
class HostMemoryGateP866Mixin:
    """P866-P4 宿主内存保护门，规则 W 强制。"""

    def _p866_host_memory_gate(self):
        """训练步开始前查物理空闲内存，低于危险线则返回跳过 dict，否则返回 None。

        防 C++ 分配失败原生崩溃（0xC06D007F 两次实证）；训练停摆好过系统被杀，
        free 回升后下一轮自动恢复。探测复用 P515 实证的 win32_ctypes.mem_status
        （ctypes 直调，psutil 在 Job Object 下可静默退出）。
        """
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _mr_cfg = (load_yaml_config("unified_training") or {}).get("memory_reclaim") or {}
        except Exception:
            _mr_cfg = {}
        # [P866-P4] 宿主内存保护门闸（规则 W 强制，2026-10-27）：训练步开始前查物理
        # 空闲内存，低于危险线（memory_reclaim.in_step_danger_free_gb，默认 2.0GB）则跳过
        # 本轮训练（不执行前向/反向），防 C++ 分配失败原生崩溃（0xC06D007F 两次实证）。
        # 训练停摆好过系统被杀；free 回升后下一轮自动恢复。探测复用 P515 实证的
        # win32_ctypes.mem_status（ctypes 直调，psutil 在 Job Object 下可静默退出）。
        try:
            _free_p4 = None
            try:
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32p4
                _st_p4 = _w32p4.mem_status()
                if _st_p4:
                    _free_p4 = _st_p4[1] / (1024 ** 3)
            except Exception:  # noqa: BLE001 — 探测失败降级 psutil
                _free_p4 = None
            if _free_p4 is None:
                import psutil as _ps_p4
                _free_p4 = _ps_p4.virtual_memory().available / (1024 ** 3)
            if _free_p4 is not None:
                _danger_p4 = float(_mr_cfg.get("in_step_danger_free_gb", 2.0))
                if _free_p4 < _danger_p4:
                    self._logger.warning(
                        "[P866-P4] 宿主内存保护: free=%.2fGB<%.1fGB 危险线，跳过本轮训练步",
                        _free_p4, _danger_p4)
                    return {"skipped": True, "reason": "host_memory_protection",
                            "free_gb": round(_free_p4, 2),
                            "step": getattr(self, "_current_step", 0)}
        except Exception as e:
            _logger.debug("_p866_host_memory_gate 操作失败: %s", e)
        return None
