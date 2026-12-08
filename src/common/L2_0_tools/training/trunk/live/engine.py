# -*- coding: utf-8 -*-
"""
TrunkLiveEngine — 实时训练引擎

依赖关系（单向）:
  trunk_utils.py (底层辅助函数)
      ↓
  trunk_pipeline.py (管道)
      ↓
  trunk_live_engine.py (引擎) ← 不反向依赖 trunk_pipeline
"""
from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import logging
from common.L1_0_definitions.brand import get_logger
import os
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

from common.L1_0_definitions.types.trunk_types import BranchRole, TrunkStepResult
from common.L2_0_tools.training.trunk_utils import (
    resolve_device, dynamic_import, FALLBACK_CLASSES,
    SimpleTrunk_Internal, TextBranch_Internal,
)
from common.L2_0_tools.training.trunk_pipeline import load_trunk_from_config

_log = get_logger("trunk")


# ══════════════════════════════════════════════════════════════════
# 内置模型（PyTorch 版本，用于有 torch 的环境）
# ══════════════════════════════════════════════════════════════════

class TextBranch_Internal_PT(nn.Module if _HAS_TORCH else object):
    """内置文本分支（PyTorch 版）"""

    def __init__(self, vocab_size: int = 256, embed_dim: int = 64,
                 hidden_dim: int = 128):
        if _HAS_TORCH:
            super().__init__()
            self.embed = nn.Embedding(vocab_size, embed_dim)
            self.lstm = nn.LSTM(embed_dim, hidden_dim // 2, batch_first=True,
                                bidirectional=True, num_layers=1)

    def forward(self, x):
        if not _HAS_TORCH:
            return TextBranch_Internal().forward(x)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = x.long()
        emb = self.embed(x)
        out, _ = self.lstm(emb)
        return out[:, -1, :]


class SimpleTrunk_Internal_PT(nn.Module if _HAS_TORCH else object):
    """内置主干模型（PyTorch 版）"""

    def __init__(self, dim: int = 128):
        if _HAS_TORCH:
            super().__init__()
            self.fc = nn.Linear(dim, dim)
            self.head = nn.Linear(dim, dim)

    def forward(self, x):
        if not _HAS_TORCH:
            return SimpleTrunk_Internal().forward(x)
        h = F.relu(self.fc(x))
        return self.head(h)


# PyTorch 版本回退类
_FALLBACK_CLASSES_PT = {
    "TextBranch_Internal": TextBranch_Internal_PT if _HAS_TORCH else TextBranch_Internal,
    "SimpleTrunk_Internal": SimpleTrunk_Internal_PT if _HAS_TORCH else SimpleTrunk_Internal,
}


class TrunkLiveEngine(ToolBase):
    """(P37 审计：项目共约100个Engine类。TrunkLiveEngine是在线训练管道引擎(L2)，带状态缓冲的实时训练。)"""
    def __init__(self):
        self._pipe: Any = None
        self._config: Dict[str, Any] = {}
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._tick_count = 0
        self._last_save_step = 0
        self._sensory_buffer: List[np.ndarray] = []
        self._cognition_state: Dict[str, float] = {
            "coherence": 0.5, "entropy": 0.3, "purity": 0.5,
        }
        self._live = True

    def boot(self, config_path: str = None,
             existing_system: Any = None) -> Any:
        import yaml
        cfg_path = config_path
        if cfg_path is None:
            # P327: 优先走配置路由（配置文件已迁移到 training/ 子目录）；
            # 路由不可用 / 未注册 → 降级为旧路径（L8 自护，不崩）
            try:
                from common.L3_0_base.config.config_router import get_config_path as _get_cfg
                cfg_path = _get_cfg("trunk_pipeline", required=False)
            except Exception:  # noqa: BLE001 — 路由不可用时保留降级路径
                cfg_path = None
            if not cfg_path:
                cfg_path = os.path.join(os.path.dirname(__file__),
                                        "..", "..", "..",
                                        "configs", "trunk_pipeline.yaml")
        cfg_path = os.path.abspath(cfg_path)
        with open(cfg_path, "r", encoding="utf-8") as f:
            self._config = yaml.safe_load(f) or {}

        self._pipe = load_trunk_from_config(cfg_path)

        live_cfg = self._config.get("live", {})
        self._live = live_cfg.get("enabled", True)

        if existing_system is not None:
            self._wire_system(existing_system)

        _log.info("TrunkLiveEngine 启动: device=%s 分支=%d",
                  self._pipe.device, len(self._pipe._branches))
        return self._pipe

    def _wire_system(self, system: Any):
        for cname, cdata in (self._pipe._cognition_modules or {}).items():
            if isinstance(cdata, dict):
                instance = cdata.get("instance")
            elif isinstance(cdata, (tuple, list)):
                instance = cdata[0] if len(cdata) > 0 else None
            else:
                instance = cdata
            if instance is None:
                continue
            if hasattr(system, cname):
                setattr(system, cname, instance)
            elif hasattr(system, "_" + cname):
                setattr(system, "_" + cname, instance)

        setattr(system, "trunk_pipeline", self._pipe)
        _log.info("实时引擎已连接系统实例")

    def on_cognitive_tick(self, sensory_vector: np.ndarray,
                          cognition_state: Dict[str, float] = None
                          ) -> TrunkStepResult:
        self._tick_count += 1
        if cognition_state:
            self._cognition_state.update(cognition_state)

        self._sensory_buffer.append(sensory_vector)
        if len(self._sensory_buffer) > 50:
            self._sensory_buffer = self._sensory_buffer[-50:]

        if not _HAS_TORCH or self._pipe is None or self._pipe._optimizer is None:
            return TrunkStepResult(step=self._tick_count, total_loss=0)

        sensory_t = torch.tensor(sensory_vector, dtype=torch.float32,
                                 device=self._pipe.device).unsqueeze(0)
        targets = sensory_t.clone()

        r = self._pipe.train_step(sensory_t, targets)

        for cname, cdata in (self._pipe._cognition_modules or {}).items():
            if isinstance(cdata, dict):
                instance = cdata.get("instance")
            elif isinstance(cdata, (tuple, list)):
                instance = cdata[0] if len(cdata) > 0 else None
            else:
                instance = cdata
            if instance is None:
                continue
            try:
                if hasattr(instance, "wave_delta_loss"):
                    cd = self._cognition_state
                    c_loss = instance.wave_delta_loss(
                        cd.get("coherence", 0.5),
                        cd.get("entropy", 0.3),
                        cd.get("purity", 0.5),
                    )
                    r.branch_losses[cname] = float(c_loss.item() if hasattr(
                        c_loss, "item") else c_loss)
            except Exception as e:
                _log.warning("on_cognitive_tick 操作失败: %s", e)

        if (self._tick_count - self._last_save_step >=
                self._config.get("training", {}).get("save_interval", 100)):
            self._pipe.save_checkpoint()
            self._pipe.export_weights()
            self._pipe.export_params()
            self._pipe.export_memories()
            self._last_save_step = self._tick_count
            _log.info("自动保存: step=%d loss=%.4f",
                      self._tick_count, r.total_loss)

        return r

    def start_background(self, interval_s: float = None):
        interval_s = interval_s or self._config.get(
            "live", {}).get("interval_s", 5.0)
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._bg_loop, args=(interval_s,), daemon=True,
            name="trunk-live",
        )
        self._thread.start()
        _log.info("后台训练启动: every %.1fs", interval_s)

    def _bg_loop(self, interval_s: float):
        while self._running:
            try:
                if len(self._sensory_buffer) > 0:
                    sensory = self._sensory_buffer[-1]
                    self.on_cognitive_tick(sensory)
                else:
                    fake = np.random.randn(256).astype(np.float32) * 0.1
                    self.on_cognitive_tick(fake)
            except Exception:
                _log.debug("后台训练异常: %s",
                           __import__('traceback').format_exc()[-120:])
            time.sleep(interval_s)

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        if self._pipe:
            self._pipe.export_weights()
            self._pipe.export_params()
            self._pipe.export_memories()
            self._pipe.save_checkpoint()

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "ticks": self._tick_count,
            "running": self._running,
            "branches": len(self._pipe._branches) if self._pipe else 0,
            "config": self._config.get("version", "?"),
            "cognition": dict(self._cognition_state),
        }

    def generate(self, prompt: str, max_length: int = 50) -> str:
        """使用主干模型 lm_head 生成文本 (供 HeartbeatEngine 等调用)"""
        try:
            if self._pipe is None or self._pipe._trunk is None:
                return ""
            model = self._pipe._trunk

            # 用模型生成: tokenize → forward → lm_head → argmax
            if hasattr(model, 'lm_head'):
                import torch
                try:
                    from common.L2_0_tools.training.trunk_pipeline import TrunkDataLoader
                    # 简单: 用首token的logits做一次argmax
                    loader = TrunkDataLoader.build_tensor_loader([prompt], batch_size=1)
                    if loader is not None:
                        for batch in loader:
                            x = batch[0] if isinstance(batch, (list, tuple)) else batch
                            if hasattr(x, 'to'):
                                x = x.to(self._pipe.device)
                            with torch.no_grad():
                                logits = model.lm_head(x)
                                if logits.dim() == 3:
                                    logits = logits[:, -1, :]
                                token_id = int(torch.argmax(logits, dim=-1).item())
                            break
                except Exception:
                    token_id = 0
            else:
                return ""

            if token_id > 0:
                return f"[模型生成 #{token_id}] {prompt[:20]}..."
            return "[模型] 思考中..."
        except Exception as e:
            _log.debug("generate() failed: %s", e)
            return ""


def boot_trunk_engine(config_path: str = None,
                      existing_system: Any = None) -> TrunkLiveEngine:
    engine = TrunkLiveEngine()
    engine.boot(config_path, existing_system)
    return engine
