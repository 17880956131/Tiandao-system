# -*- coding: utf-8 -*-
"""全脑训练循环压缩钩子（Phase 10-补丁24）

把补丁18/23 的迭代压缩（蒸馏→QAT→量化→世代入栈→验收）并入全脑训练循环，
形成"训练→压缩→再训练"实时闭环：

  run_unified_step 每 interval_steps 步 → 捕获 e2e 训练产物权重
  （四头+认知矩阵+概念解码器，全脑意识承载核心路径）→ 压缩管线单轮压缩
  → 压缩态回注真实组件 → 继续训练（G_r = Q_r）。

压缩对象 = E2ECompressionContainer（复刻 e2e 图：语义→四头→矩阵→解码器→logits），
与全脑训练产物同源（77 键 e2e 训练参数的子集）。硬约束：L8 降级（任一环节失败
仅 warning 不中断训练）、配置驱动（unified_training.yaml compression 段）、
不硬编码（bits/interval 全配置）。
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import logging
from typing import Any, Dict, Optional

import torch

from common.L2_0_tools.training.iterative_compression import E2ECompressionContainer

logger = logging.getLogger("WholeBrainCompressionHook")

# 配置段（unified_training.yaml）
CONFIG_KEY = "compression"


class WholeBrainCompressionHook:
    """全脑训练循环压缩钩子（每 interval_steps 触发一轮压缩并回注）。"""

    _instance: Optional["WholeBrainCompressionHook"] = None

    def __init__(self, config_path: Optional[str] = None):
        self._cfg_path = config_path or self._default_cfg()
        self._cfg: Dict[str, Any] = {}
        self._last_result: Dict[str, Any] = {}
        self._last_step: int = 0
        self._pipe: Any = None  # 复用同一压缩管线实例 → 世代栈跨轮推进
        self._load_cfg()

    @classmethod
    def get_instance(cls) -> "WholeBrainCompressionHook":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @staticmethod
    def _default_cfg() -> str:
        """P327: 统一训练配置路径（路由优先，降级为项目内路径）。"""
        try:
            from common.L3_0_base.config.config_router import get_config_path
            routed = get_config_path("unified_training", required=False)
            if routed:
                return routed
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_default_cfg 执行失败: %s", e)
        from pathlib import Path
        return str(
            Path(__file__).resolve().parents[5]
            / "configs" / "services" / "training" / "unified_training.yaml"
        )

    def _load_cfg(self) -> None:
        try:
            import yaml
            with open(self._cfg_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            self._cfg = cfg.get(CONFIG_KEY) or {}
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("compression 配置加载失败，钩子降级关闭: %s", str(e)[:60])
            self._cfg = {}

    @property
    def enabled(self) -> bool:
        return bool(self._cfg.get("enabled", False))

    def maybe_compress(self, step: int) -> Optional[Dict[str, Any]]:
        """按步数间隔触发压缩。返回压缩结果 dict 或 None（未触发/降级）。"""
        self._last_step = step
        if not self.enabled:
            return None
        interval = int(self._cfg.get("interval_steps", 100))
        if step <= 0 or step % interval != 0:
            return None
        try:
            return self._compress_once()
        except Exception as e:  # noqa: BLE001 — L8：失败仅 warning 不中断训练
            logger.warning("全脑压缩钩子失败（L8 降级）: %s", str(e)[:100])
            return None

    def _compress_once(self) -> Dict[str, Any]:
        """捕获→压缩→回注（G_r = Q_r 闭环）。"""
        from common.L4_0_engines.cognitive.e2e_language_bridge import E2ELanguageBridge
        from common.L4_1_models.matrix.core import CognitiveMatrixCore

        bridge = E2ELanguageBridge.get_instance()
        core = CognitiveMatrixCore.get_instance()
        if getattr(bridge, "_four_head", None) is None or core is None:
            raise RuntimeError("e2e 组件未就绪（四头/矩阵缺失）")

        bits = int(self._cfg.get("bits", 8))
        # 1) 捕获：引用容器提取当前权重
        ref_container = E2ECompressionContainer(bridge, core, deep=False)
        state = {k: v.detach().cpu().clone() for k, v in ref_container.state_dict().items()}

        # 2) 压缩：深拷贝副本构建管线（task=e2e，不污染真实组件）
        from common.L2_0_tools.training.iterative_compression import IterativeCompressionPipeline

        def _factory() -> E2ECompressionContainer:
            return E2ECompressionContainer(bridge, core, deep=True)

        if self._pipe is None:
            self._pipe = IterativeCompressionPipeline(model_factory=_factory)
            self._pipe._task = "e2e"  # noqa: SLF001 — 容器输入语义特征
        pipe = self._pipe
        # 量化器配置驱动（builtin/turboquant 平滑切换，P2 预引转正）
        pipe._cfg["quantizer"] = self._cfg.get("quantizer", "builtin") or "builtin"
        pipe._quantizer = pipe._cfg["quantizer"]  # noqa: SLF001
        # 批次维度与真实组件对齐（四头 d_model / 容器 seq_len / 解码器词表），
        # 否则 _make_batch 用配置默认 d=256/vocab=2048 与真实组件不匹配
        pipe._cfg.setdefault("e2e", {})["d_model"] = int(bridge.d_model)
        pipe._cfg["e2e"]["seq_len"] = 16
        pipe._cfg["e2e"]["vocab_size"] = int(
            getattr(getattr(core, "concept_decoder", None), "vocab_size", 2048))
        # 训练闭环世代落盘到独立目录（与补丁18/23 演示世代隔离，
        # 避免与 intelligent_core 旧 manifest 冲突触发安全拦截）
        out_dir = self._cfg.get("output_dir", path_canon.canonicalize("data/weights/intelligent_core/train_loop"))
        pipe._cfg.setdefault("output", {})["dir"] = out_dir
        result = pipe.compress_once(state, bits)
        # 世代栈持久化落盘（薄世代 delta 模式，跨训练轮次可审计/可恢复）
        if result.get("status") == "ok":
            pipe._save()  # noqa: SLF001

        # 3) 回注：压缩态写回真实组件（引用容器共享参数）
        if result.get("status") == "ok":
            ref_container.load_state_dict(result["state"], strict=False)
            result["reinjected"] = True
            logger.info("压缩态已回注全脑组件（step=%d bits=%d noise=%.4f）",
                        self._last_step, bits, result.get("noise", -1))
        self._last_result = result
        return result

    # ── 报告 ──────────────────────────────────────────────────────────
    def report(self) -> Dict[str, Any]:
        return {"enabled": self.enabled,
                "cfg": self._cfg,
                "last_step": self._last_step,
                "last_result": self._last_result}

