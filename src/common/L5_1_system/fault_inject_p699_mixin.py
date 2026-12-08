"""[P168][P699] env-gated 故障注入钩子（默认关闭=零行为变化）。

env: TIANDAO_FAULT_INJECT
  格式: "<kind>:<target>"，未设/空→完全不介入。
  component:<name>  —— 指定组件 train_step 抛 RuntimeError（被 P361 catch 隔离）
  data:malformed     —— 批次门入口注入畸形（None 键）
"""
import os as _os


class FaultInjectP699Mixin:
    """env 门控故障注入；未设 env 时所有方法立即返回，零开销。"""

    def _p699_component_fault(self, comp_name: str) -> None:
        v = _os.environ.get("TIANDAO_FAULT_INJECT", "").strip()
        if v.startswith("component:") and v.split(":", 1)[1] == comp_name:
            raise RuntimeError("[P699] injected component fault: %s" % comp_name)

    def _p699_data_fault(self, batch: dict) -> dict:
        if _os.environ.get("TIANDAO_FAULT_INJECT", "").strip() == "data:malformed":
            batch = dict(batch or {})
            import numpy as _np
            batch["images"] = _np.zeros((1, 3, 8, 8), dtype=_np.float32) / 0.0  # NaN 温和畸形
            getattr(self, "_logger", None) and self._logger.warning(
                "[P699] 数据级注入: batch 已畸形化(images=NaN, keys=%s)", list(batch.keys())[:8])
        return batch
