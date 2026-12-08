"""
[P120] 混合精度 + 梯度累积策略 Mixin

把 unified_training.yaml 里已写好但未接线的
  orchestrator.enable_amp / performance.amp.enabled / performance.gradient_accumulation_steps
真正接到 WholeBrainTrainingStepStrategyMixin.train_step 的 forward/backward/step 三个点上。

设计：
- 不新建训练器/优化器/训练循环，只提供辅助方法供现有 train_step 调用（P145）
- accum_steps=1（配置当前值）时与原 FP32 行为逐行等价，零回归
- 任何 AMP 初始化/执行异常自动降级为纯 FP32 路径（L8）
- 配置全部从 unified_training.yaml 读，不硬编码路径（P327）
- 配置式注册到 module_registry，不在源码加装饰器（P340）
"""

from contextlib import nullcontext
from typing import Any, Optional

import torch


import logging
_logger = logging.getLogger(__name__)
class MixedPrecisionStrategyMixin:
    """[P120] 混合精度（AMP）+ 梯度累积辅助 Mixin。

    train_step 在三个点调用本 Mixin：
      if self._amp_begin_step():
          self.optimizer.zero_grad()          # 只在累积起点清梯度
      with self._amp_ctx():                    # forward 阶段 autocast
          loss = ...
      self._amp_backward(loss)                 # scaler.scale(loss/N).backward()
      if self._amp_end_step():                 # 到达累积边界
          self._amp_step()                     # unscale + clip + opt.step + scaler.update
    """

    # ── 初始化（幂等） ──
    def _init_amp(self) -> None:
        """从 unified_training.yaml 读 amp/gradient_accumulation_steps，创建 GradScaler。

        应在 build_optimizer() 成功后调用一次。L8：任何异常降级纯 FP32。
        """
        if getattr(self, "_amp_inited", False):
            return
        self._amp_inited = True
        self._amp_scaler: Optional[torch.amp.GradScaler] = None
        self._amp_device_type: str = ""
        self._accum_steps: int = 1
        self._accum_count: int = 0
        try:
            cfg = self._load_yaml_config() or {}
            perf = cfg.get("performance", {}) or {}
            orch = cfg.get("orchestrator", {}) or {}
            amp_cfg = perf.get("amp", {}) or {}

            amp_on = bool(orch.get("enable_amp", False)) and bool(amp_cfg.get("enabled", True))
            self._accum_steps = max(1, int(perf.get("gradient_accumulation_steps", 1) or 1))

            if not amp_on:
                return

            dev = getattr(self, "_device", None)
            dev_type = str(getattr(dev, "type", dev or "cpu")).split(":")[0]
            if dev_type in ("cuda", "xpu"):
                self._amp_device_type = dev_type
                self._amp_scaler = torch.amp.GradScaler(dev_type, enabled=True)
            elif dev_type == "cpu" and bool(amp_cfg.get("cpu_bf16", False)):
                # [P858] CPU bfloat16 autocast：默认 false——探针实测 DNNL 不支持
                # bf16 backward（RuntimeError: DNNL does not support bf16/f16 backward）
                # 仅在 XPU/CUDA 或未来 CPU 平台支持时开启。kill switch: cpu_bf16=false
                self._amp_device_type = "cpu"
                self._amp_scaler = None
        except Exception:  # noqa: BLE001 — L8：任何 AMP 初始化失败都退回 FP32
            self._amp_scaler = None
            self._accum_steps = 1
            self._accum_count = 0

    # ── forward 上下文 ──
    def _amp_ctx(self):
        """返回 forward 阶段 autocast 上下文；未启用 AMP 时返回 nullcontext。"""
        dev_type = getattr(self, "_amp_device_type", "")
        if not dev_type:
            return nullcontext()
        try:
            if dev_type == "cpu":
                # [P858] CPU bfloat16 autocast（减少激活内存）
                return torch.amp.autocast("cpu", dtype=torch.bfloat16)
            scaler = getattr(self, "_amp_scaler", None)
            if scaler is not None:
                return torch.amp.autocast(dev_type, enabled=True, dtype=torch.float16)
        except Exception as e:
            _logger.debug("_amp_ctx 操作失败: %s", e)
        return nullcontext()

    # ── 累积起点/终点 ──
    def _amp_begin_step(self) -> bool:
        """每步开头调用：自增累积计数，返回是否应 zero_grad（即累积起点）。"""
        self._accum_count += 1
        return self._accum_count == 1

    def _amp_end_step(self) -> bool:
        """每步 backward 后调用：到达累积边界返回 True 并重置计数。"""
        if self._accum_count >= max(1, self._accum_steps):
            self._accum_count = 0
            return True
        return False

    # ── backward ──
    def _amp_backward(self, loss: torch.Tensor) -> None:
        """scaler.scale(loss / accum_steps).backward()；未启用 AMP 时退化为 (loss/N).backward()。"""
        n = max(1, self._accum_steps)
        scaler = getattr(self, "_amp_scaler", None)
        scaled = loss / n
        if scaler is not None:
            scaler.scale(scaled).backward()
        else:
            scaled.backward()

    # ── 边界 step：unscale + clip + opt.step + scaler.update + scheduler.step ──
    def _amp_step(self) -> None:
        """在累积边界执行：梯度裁剪 → optimizer.step() → scaler.update() → scheduler.step()。"""
        if getattr(self, "optimizer", None) is None:
            return
        scaler = getattr(self, "_amp_scaler", None)
        params = [p for pg in self.optimizer.param_groups for p in pg["params"]]
        try:
            if scaler is not None:
                if self._grad_clip > 0:
                    scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(params, self._grad_clip)
                scaler.step(self.optimizer)
                scaler.update()
            else:
                if self._grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(params, self._grad_clip)
                self.optimizer.step()
        except Exception as e:
            _logger.debug("_amp_step 操作失败: %s", e)
        if getattr(self, "scheduler", None) is not None:
            try:
                self.scheduler.step()
            except Exception as e:
                _logger.debug("_amp_step 操作失败: %s", e)
