# -*- coding: utf-8 -*-
"""
意图注入链路 Mixin — 标准层 → 四头处理层 → 认知意识矩阵

[P229] 在 SelfAssemblingModel 上接通"第三方标准层输出 → 认知意图提取 →
认知意识矩阵演化 → 意图调制回注"的完整链路（配置开关控制，默认关闭零回归）。

功能：
  1. _init_intent_injection(model_spec)：读取 model_spec 的 intent_injection 开关
     （默认 False，不影响 P228 已验证的第三方权重输出）与注入强度 alpha。
  2. _ensure_cognitive_matrix()：懒加载 CognitiveMatrixCore（L8 失败降级 None，
     默认通过 __dict__ 直写避免注册为模型子模块，不影响 state_dict 加载）。
  3. _apply_intent_injection(hidden)：hidden → hidden_to_cognitive(256D 意图) →
     认知意识矩阵演化(可选，prediction 256D 替换意图) → cognitive_to_language(调制向量)
     → hidden + alpha·调制 注入回语言路径 → lm_head。

[P291] 2026-09-14 矩阵进反向图 / 条件注入可学习化（默认关闭零回归）：
  - intent_matrix_trainable（默认 False）：True 时把 CognitiveMatrixCore 注册为
    **真正的 nn.Module 子模块**（进 parameters()/state_dict/优化器），并去掉
    no_grad + detach → 矩阵随语言 CE 联训，梯度可回流矩阵。
    False 时沿用 P229 原行为（__dict__ 直写 + eval + no_grad，字节级零回归）。
    **关键**：可训练模式在 __init__（_init_intent_injection）内即时注册，
    以便优化器 build_optimizer 之前矩阵参数已在 parameters() 中（防"梯度白算"）。
  - intent_injection_learnable_alpha（默认 False）：True 时注入强度 α 由固定
    float 改为可学习标量参数（__init__ 内即时 register_parameter，同样入优化器）。
    False 时沿用固定 float α。

依赖：
  - 宿主类具备 self.layers["hidden_to_cognitive"]（d_model→256）与
    self.layers["cognitive_to_language"]（256→d_model），
    及 _ensure_hidden_proj(actual_in_dim)（model.py 已有）。
  - CognitiveMatrixCore（common.L4_1_models.matrix.core），可选。

创建时间：2026-09-11（P229）；2026-09-14 扩展（P291）
"""

import logging
from contextlib import nullcontext

import torch

_logger = logging.getLogger("SelfEvolving")


class IntentInjectionMixin:
    """意图注入链路 Mixin（P229，标准层→四头处理层→认知意识矩阵）"""

    # ── 初始化 ──

    def _init_intent_injection(self, model_spec: dict = None) -> None:
        """从 model_spec 读取意图注入配置（默认关闭，零回归）

        model_spec 支持字段：
          - intent_injection: bool（默认 False）
          - intent_injection_alpha: float（注入强度，默认 0.3）
          - intent_matrix_trainable: bool（[P291] 矩阵进反向图，默认 False）
          - intent_injection_learnable_alpha: bool（[P291] α 可学习，默认 False）
        """
        _spec = model_spec or {}
        self._intent_injection_enabled = bool(_spec.get("intent_injection", False))
        self._intent_injection_alpha = float(_spec.get("intent_injection_alpha", 0.3))
        # [P291] 训练模式开关（默认关 → P229 原行为字节级零回归）
        self._intent_matrix_trainable = bool(
            _spec.get("intent_matrix_trainable", False))
        self._intent_injection_learnable_alpha = bool(
            _spec.get("intent_injection_learnable_alpha", False))
        # 矩阵句柄：可训练模式走子模块注册（由 _modules 承载，不预设普通属性，
        # 否则 add_module 会因同名属性冲突抛 KeyError）；冻结模式沿用 __dict__ 直写。
        if not self._intent_matrix_trainable:
            self._intent_matrix = None
        self._intent_matrix_attempted = False
        self._last_intent = None          # 最近一次意图向量 [B,256]（调试/训练信号）
        self._last_matrix_pred = None     # 最近一次矩阵意识预测 [256]（调试）

        # [P291] 可学习 α 必须在 __init__ 内即时注册为参数——优化器在模型构造后
        # 构建（build_optimizer），若延迟到首次 forward 才注册，α 参数不在优化器
        # → 梯度白算。仅在开关开启时注册（默认关 → 不注册，零回归）。
        if self._intent_injection_learnable_alpha and \
                "_intent_injection_alpha_param" not in getattr(self, "_parameters", {}):
            _p = torch.nn.Parameter(
                torch.tensor(self._intent_injection_alpha, dtype=torch.float32))
            self.register_parameter("_intent_injection_alpha_param", _p)

        if self._intent_injection_enabled:
            _logger.info(
                "[P229] 意图注入已启用 alpha=%.2f（matrix_trainable=%s, "
                "learnable_alpha=%s）",
                self._intent_injection_alpha, self._intent_matrix_trainable,
                self._intent_injection_learnable_alpha,
            )
            # [P291] 可训练模式：在 __init__ 内即时注册矩阵子模块，确保参数先于
            # 优化器构建进入 parameters()（防"梯度白算"，见模块 docstring）。
            if self._intent_matrix_trainable:
                self._ensure_cognitive_matrix()

    # ── 认知意识矩阵（懒加载，L8 降级） ──

    def _ensure_cognitive_matrix(self):
        """懒加载 CognitiveMatrixCore（失败降级 None）

        冻结模式（默认）：通过 self.__dict__ 直写，避免 nn.Module.__setattr__ 将
        矩阵注册为子模块——否则矩阵参数会进入 state_dict/优化器，破坏第三方权重
        加载（P228 missing_keys 基线）。矩阵仅作验证期推理辅助。

        [P291] 可训练模式（intent_matrix_trainable=True）：注册为真正的子模块，
        使其进入 parameters()/优化器/反向图，随语言 CE 联训（配合 _evolve_intent_
        in_matrix 去 no_grad/detach）。
        """
        _existing = getattr(self, "_intent_matrix", None)
        if _existing is not None:
            return _existing
        if self._intent_matrix_attempted:
            return None
        self._intent_matrix_attempted = True
        try:
            from common.L4_1_models.matrix.core import CognitiveMatrixCore

            _m = CognitiveMatrixCore(entity_dim=128, relation_dim=64, state_dim=256)
            if getattr(self, "_intent_matrix_trainable", False):
                # [P291] 子模块注册：进 parameters()/state_dict/优化器 → 进反向图
                self.__dict__.pop("_intent_matrix", None)
                self.add_module("_intent_matrix", _m)
                _m.train(bool(getattr(self, "training", True)))
                _logger.info("[P291] 认知意识矩阵已注册为可训练子模块（进反向图）")
            else:
                _m.eval()
                # 直写 __dict__：不注册为 nn.Module 子模块（见 docstring 说明）
                self.__dict__["_intent_matrix"] = _m
                _logger.info("[P229] 认知意识矩阵已懒加载（state_dim=256，冻结）")
        except Exception as _e:  # noqa: BLE001 — L8 降级
            _logger.warning("[P229] 认知意识矩阵加载失败，降级为纯意图投影: %s", _e)
            self.__dict__["_intent_matrix"] = None
        return getattr(self, "_intent_matrix", None)

    # ── 意图提取与注入 ──

    def extract_intent_from_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        """从模型 hidden 提取 256D 认知意图向量（可训练投影层）

        取序列最后时间步（"当下想说的"表征）→ hidden_to_cognitive。
        返回 [B, 256]（或 [256]，单样本时）。
        """
        if hidden is None:
            return None
        _b = hidden
        if _b.dim() == 2:
            _b = _b.unsqueeze(0)
        pooled = _b[:, -1, :]  # [B, d_model]
        _in_dim = pooled.shape[-1]
        self._ensure_hidden_proj(_in_dim)
        intent = self.layers["hidden_to_cognitive"](pooled)  # [B, 256]
        self._last_intent = intent
        return intent

    def _evolve_intent_in_matrix(self, intent: torch.Tensor) -> torch.Tensor:
        """把意图向量送入认知意识矩阵演化，返回意识预测（256D）

        矩阵输出 prediction=(S,)；失败/降级时原样返回 intent。

        [P291] 冻结模式（默认）：原行为（no_grad + detach，矩阵不参与反向图）。
        可训练模式：去除 no_grad/detach，梯度可经 cognitive_to_language 回流矩阵。
        """
        _mat = self._ensure_cognitive_matrix()
        if _mat is None:
            return intent
        _trainable = bool(getattr(self, "_intent_matrix_trainable", False))
        try:
            with (nullcontext() if _trainable else torch.no_grad()):
                _vec = intent.squeeze(0) if intent.dim() > 1 else intent
                if not _trainable:
                    _vec = _vec.detach()
                # [P229] 意图作为"内在想象状态"走 imagined_feat 通道：
                # 语义正确（意图=内在状态）+ 避开 text_feat 序列融合路径（1D 触发
                # sequence_output 降级 WARNING）
                _r = _mat(imagined_feat=_vec, concept_seq_len=1)
                _pred = _r.get("prediction") if isinstance(_r, dict) else None
                if _pred is not None:
                    self._last_matrix_pred = _pred.detach().cpu().numpy()
                    _pred = _pred.unsqueeze(0) if _pred.dim() == 1 else _pred
                    # 维度防御：矩阵 prediction 与 256 不一致时用投影适配
                    if _pred.shape[-1] != 256:
                        _pred = self._ensure_matrix_pred_proj(_pred)
                    return _pred
        except Exception as _e:  # noqa: BLE001 — L8 降级
            _logger.warning("[P229] 矩阵演化失败，降级为直接意图: %s", _e)
        return intent

    def _ensure_matrix_pred_proj(self, pred: torch.Tensor) -> torch.Tensor:
        """矩阵预测维度 ≠ 256 时的惰性适配投影（默认不注册子模块）

        [P291] 可训练模式下同步注册为子模块（进优化器），避免适配投影参数白算。
        """
        _key = "_intent_matrix_pred_proj"
        _proj = getattr(self, _key, None)
        if _proj is None:
            import torch.nn as nn
            _proj = nn.Linear(pred.shape[-1], 256)
            if getattr(self, "_intent_matrix_trainable", False):
                self.__dict__.pop(_key, None)
                self.add_module(_key, _proj)
            else:
                self.__dict__[_key] = _proj
        return _proj(pred)

    def _get_intent_alpha(self):
        """返回注入强度 α（标量张量或 float）

        [P291] 可学习模式返回 nn.Parameter；否则返回固定 float（零回归）。
        """
        _p = getattr(self, "_parameters", {}).get("_intent_injection_alpha_param")
        if _p is not None:
            return _p
        return float(getattr(self, "_intent_injection_alpha", 0.3))

    def _apply_intent_injection(self, hidden: torch.Tensor) -> torch.Tensor:
        """意图注入主入口（forward 中调用）

        流程：
          hidden → 意图向量(256D) → 认知意识矩阵演化(可选) → 调制向量(d_model)
          → hidden + alpha·调制  → 返回（后续进 lm_head）
        """
        if hidden is None:
            return hidden
        _orig_dim = hidden.dim()
        _b = hidden
        if _b.dim() == 2:
            _b = _b.unsqueeze(0)

        # 1. 提取意图
        intent = self.extract_intent_from_hidden(_b)  # [B, 256]
        if intent is None:
            return hidden

        # 2. 认知意识矩阵演化（可选）
        intent = self._evolve_intent_in_matrix(intent)

        # 3. 意图 → 调制向量 → 注入
        if intent.dim() == 1:
            intent = intent.unsqueeze(0)
        if intent.shape[0] != _b.shape[0]:
            intent = intent.expand(_b.shape[0], -1)
        mod = self.layers["cognitive_to_language"](intent)  # [B, d_model]
        _b = _b + self._get_intent_alpha() * mod.unsqueeze(1)

        return _b.squeeze(0) if _orig_dim == 2 else _b
