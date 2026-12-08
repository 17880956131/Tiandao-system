# -*- coding: utf-8 -*-
"""
世界模型训练钩子（Phase 10-补丁10 P0-2）

JEPA 预测误差接入统一训练（补丁9 预引转正）：
- compute_loss()：批次帧 → JEPA 编码 → 预测器预测 → 与目标嵌入对比
  → 加权后返回，由 training_engine.run_unified_step 并入统一 e2e 训练
- 目标帧：真实批次相邻帧可用则用真实帧编码（L10 真实优先）；
  否则"模拟下一帧"= obs+小扰动（_simulated 显式标注纪律）
- 复用既有实现不重造：HierarchicalJEPAWorldModel.compute_jepa_loss
  （JEPA 预测 MSE + 能量 + 对比三损失）/ RealtimeTrainingData（补丁3 批次）
  / e2e_bridge._frame_to_features 帧特征逻辑

审计背景：JEPA 家族（HierarchicalJEPAWorldModel 1.55M + JEPAEncoder 395K）
已注册进统一训练装配，但预测误差从未进任何训练 loss——"学习型世界模型"
缺训练闭环，权重保持初始化。本钩子闭合该闭环。
L8：JEPA 不可用/无帧/异常 → None 跳过，不 crash；L13：激活报告。
L16：不新建训练框架，仅复用补丁8 统一引擎的 loss 合并点与专用优化器。
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

import torch

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("tiandao.world_model_train")


def _load_config() -> Dict[str, Any]:
    # P327: 通过配置路由加载，不再依赖 L1 get_config 的文件名扫描
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        cfg = load_yaml_config("world_model_train", required=False)
        if isinstance(cfg, dict):
            return cfg.get("world_model_train", {}) or cfg
    except Exception as e:
        logger.warning("_load_config 执行失败: %s", e)
    return {}


class WorldModelTrainHook(BaseSingleton):
    """世界模型训练钩子：JEPA 预测误差 → 统一训练 loss（学习型世界模型闭环）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or _load_config()
        self.ok = bool(cfg.get("enabled", True))
        self.loss_weight = float(cfg.get("loss_weight", 0.05))
        self.visual_dim = int(cfg.get("visual_dim", 512))
        self.embedding_dim = int(cfg.get("embedding_dim", 256))
        self.action_dim = int(cfg.get("action_dim", 64))
        self.noise_scale = float(cfg.get("noise_scale", 0.02))
        self._mock_seed = int(cfg.get("mock_seed", 42))
        self._model = None
        # [P283] 真实时序特征投影（1024→visual_dim）：预创建并纳入 JEPA
        # 联合优化——融合特征到世界模型语义空间的对齐学习端到端反传。
        self._temporal_proj = torch.nn.Linear(1024, self.visual_dim)
        self._temporal_proj.train()
        # [跨模态 latent 对齐 A] 最近一次 JEPA 编码的潜向量（供 UnifiedCrossModalLatentAligner
        # 只读 peek，把世界模型 latent 拉进统一语义空间）。compute_loss 每次前向缓存。
        self._last_z: Optional[torch.Tensor] = None
        self.last_loss: Optional[float] = None
        self._stats: Dict[str, int] = {"compute": 0, "hit": 0,
                                       "skip": 0, "mock": 0, "degraded": 0}
        logger.info("世界模型训练钩子激活: visual=%d emb=%d action=%d weight=%.3f",
                    self.visual_dim, self.embedding_dim, self.action_dim,
                    self.loss_weight)

    # ── 内部：懒加载 JEPA 世界模型（L8） ──

    def _ensure_model(self) -> Optional[Any]:
        if self._model is None:
            try:
                from common.L4_1_models.cognitive.jepa.world_model.jepa_config import (
                    JEPAConfig,
                )
                from common.L4_1_models.cognitive.jepa.world_model.hierarchical.world.model import (
                    HierarchicalJEPAWorldModel,
                )
                cfg = JEPAConfig(visual_dim=self.visual_dim,
                                 embedding_dim=self.embedding_dim,
                                 action_dim=self.action_dim)
                self._model = HierarchicalJEPAWorldModel(config=cfg)
            except Exception as e:  # noqa: BLE001 — L8
                logger.debug("世界模型训练钩子: JEPA 模型不可用: %s", e)
                self._model = False
        return self._model or None

    def parameters(self):
        """JEPA 可训练参数（供统一专用优化器收集）。

        [2026-08-23 端到端图对齐·修复] 只收集真正参与 compute_loss 损失图的子模块
        （encoder + predictor）。compute_loss 中：z_t=model.encoder(obs)、
        z_t1_pred=model.predictor(z_t)、z_target=model.encoder(...).detach() →
        梯度仅回传 encoder+predictor；decoder/energy_model/physics_encoder/
        cognitive_projection/cognitive_integration 因该路径未启用（energy 未传、
        batch=1 对比项为 0）或无损失项触达而归零梯度，若纳入统一优化器会放大
        覆盖率分母并使 AdamW weight_decay 把它们衰减向 0。
        """
        if not self.ok:
            return []
        m = self._ensure_model()
        if m is None:
            return []
        params = []
        for _attr in ("encoder", "predictor"):
            _m = getattr(m, _attr, None)
            if _m is not None and hasattr(_m, "parameters"):
                params += list(_m.parameters())
        # [P283] 真实时序投影层纳入统一优化器（参与 JEPA 联合优化）
        _tp = getattr(self, "_temporal_proj", None)
        if _tp is not None:
            params += list(_tp.parameters())
        return params

    def peek_last_latent(self) -> Optional[torch.Tensor]:
        """[跨模态 latent 对齐 A] 只读 peek 最近一次 JEPA 编码潜向量 (d,)。

        供 UnifiedCrossModalLatentAligner 把世界模型 latent 拉进统一语义空间。
        L8：尚未计算过 / 模型不可用 → None（调用方跳过，不 crash）。
        注意：返回的是 detach 缓存（前向时已 detach），只作对齐输入锚点，
        不参与 JEPA 自身损失反传（JEPA 梯度仍由 compute_loss 单独回传）。
        """
        if not self.ok:
            return None
        try:
            if self._last_z is None:
                return None
            return self._last_z.reshape(-1)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("世界模型训练钩子: peek_last_latent 降级: %s", e)
            return None

    # ── 内部：帧 → visual_dim 特征（对齐补丁8-耦合-感知 _frame_to_features） ──

    def _frame_to_features(self, frame: Any, device: torch.device) -> Optional[torch.Tensor]:
        try:
            if frame is None:
                return None
            import numpy as np
            arr = np.asarray(frame, dtype=np.float32).ravel()
            if arr.size == 0:
                return None
            feat = torch.as_tensor(arr[:self.visual_dim],
                                   dtype=torch.float32, device=device)
            if feat.numel() == 0:
                return None
            if feat.numel() < self.visual_dim:
                feat = torch.nn.functional.pad(feat, (0, self.visual_dim - feat.numel()))
            return feat
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("世界模型训练钩子: 帧特征失败(降级): %s", e)
            return None

    # ── P282：监控真实时序对（帧 t / 帧 t+1 融合特征 512） ──

    def _load_monitor_temporal_pair(
            self, device: torch.device) -> Optional[torch.Tensor]:
        """[P282] 读常驻监控多帧缓冲 → 最近 2 帧 → 融合特征 512 对。

        返回 (2, visual_dim) 真实时序对（t / t+1）；无缓冲/不足 2 帧/失败
        → None。调用方此时用 obs+噪声构造模拟目标（[规则R 2026-10-08] 设计即
        模拟：stats['simulated'] 显式计数，不静默降级、不伪装真实时序）。
        """
        import os
        try:
            import numpy as np
            _base = os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.dirname(
                    os.path.dirname(os.path.abspath(__file__))))))
            _p = os.path.join(_base, "data", "cache", "monitor",
                              "latest.npz")
            if not os.path.exists(_p):
                return None
            _d = np.load(_p, allow_pickle=True)
            _frames = _d["frames"]
            if _frames is None or _frames.ndim != 5 or _frames.shape[0] < 2:
                return None
            from common.L4_1_models.sensory.vision_encoder import (
                MultiViewFusionEncoder)
            import torch as _t
            _m = MultiViewFusionEncoder(n_views=_frames.shape[1])
            _m.eval()
            _pairs = []
            for _i in (_frames.shape[0] - 2, _frames.shape[0] - 1):
                _x = _t.from_numpy(_frames[_i].astype("float32")).unsqueeze(0)
                with _t.no_grad():
                    _f = _m(_x).squeeze(0)  # (1024,)
                _pairs.append(_f)
            _stack = _t.stack(_pairs)  # (2,1024)
            # [P283] 1024 → visual_dim 投影（可训练）：梯度随 JEPA 预测
            # 误差反传——融合特征到世界模型语义空间对齐学习
            _proj = getattr(self, "_temporal_proj", None)
            if _proj is None:
                _proj = _t.nn.Linear(1024, self.visual_dim)
                self._temporal_proj = _proj
            _z = _proj(_stack).to(device)  # (2, visual_dim)
            return _z
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("世界模型训练钩子: 监控时序对加载失败: %s", _e)
            return None

    # ── 主接口：预测误差 → 加权 loss（None=跳过） ──

    def compute_loss(self) -> Optional[torch.Tensor]:
        """批次帧 → JEPA 编码/预测 → 目标嵌入对比 → 加权损失。

        L10：目标帧真实优先（批次感知帧）；无真实相邻帧时用"模拟下一帧"
        （obs+小扰动，_simulated 标注纪律）构造可控下一状态。
        L8：JEPA 不可用/无帧/异常 → None（调用方跳过，不 crash）。
        """
        if not self.ok:
            return None
        self._stats["compute"] += 1
        try:
            model = self._ensure_model()
            if model is None:
                self._stats["degraded"] += 1
                return None
            # 批次帧（复用补丁3 RealtimeTrainingData；prefer=perception 取感知帧，
            # auto 是语料批次无帧；无硬件时感知源返回 mock 帧 _simulated 标注纪律）
            from common.L4_0_engines.cognitive.realtime_training_data import (
                RealtimeTrainingData,
            )
            batch = RealtimeTrainingData.get_instance().next_batch(prefer="perception")
            frame = (batch or {}).get("vision")
            if frame is None:
                # [规则R 2026-10-08] 无真实帧 → 显式构造模拟帧（设计即模拟：
                # stats['mock'] 计数，_simulated 纪律；真实硬件接入后自动优先）
                import numpy as np
                _rng = np.random.default_rng(self._mock_seed)
                frame = _rng.standard_normal(self.visual_dim).astype(np.float32)
                self._stats["mock"] += 1
            dev = next(model.parameters()).device
            feat = self._frame_to_features(frame, dev)
            if feat is None:
                self._stats["skip"] += 1
                return None
            obs = feat.unsqueeze(0)                      # (1, visual_dim)
            # [P282] 真实监控时序对优先（帧 t / 帧 t+1 融合特征）：
            # 目标 = 真实下一时刻，替代 obs+noise 模拟（_simulated 纪律）
            _temporal = self._load_monitor_temporal_pair(dev)
            if _temporal is not None:
                obs = _temporal[0:1]
                target_obs = _temporal[1:2]
                self._stats["temporal"] = self._stats.get("temporal", 0) + 1
            else:
                # [规则R 2026-10-08] 无真实时序对 → 模拟目标（obs+噪声，设计即
                # 模拟：stats['simulated'] 显式计数，不伪装真实下一帧）
                target_obs = obs + self.noise_scale * torch.randn_like(obs)
                self._stats.setdefault("simulated", 0)
                self._stats["simulated"] += 1
            action = torch.zeros(1, self.action_dim, device=dev)
            out = model(obs, action)
            z_t = out["z_t"]
            self._last_z = z_t.detach()   # [A] 缓存最新 JEPA 潜向量供统一对齐层只读 peek
            z_pred = out["z_t1_pred"]
            z_target = model.encoder(target_obs).detach()
            loss = model.compute_jepa_loss(z_t, z_pred, z_target)
            weighted = self.loss_weight * loss
            self.last_loss = float(weighted.detach())
            self._stats["hit"] += 1
            return weighted
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("世界模型训练钩子: 预测误差计算降级: %s", e)
            self._stats["degraded"] += 1
            return None

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        model_ok = self._ensure_model() is not None
        return {
            "module": "WorldModelTrainHook (Phase 10-补丁10 P0-2)",
            "ok": self.ok,
            "active": self.ok,
            "model_ok": model_ok,
            "visual_dim": self.visual_dim,
            "loss_weight": self.loss_weight,
            "stats": dict(self._stats),
            "detail": ("JEPA 预测误差已接入统一训练" if model_ok
                       else "JEPA 不可用→跳过(不参与训练)"),
        }
