# -*- coding: utf-8 -*-
"""
意识反馈回注 Mixin（[P757] 2026-10-16；原编号 P756 被他线分布式 C 档第四步占用）

闭环目标：涌现（matrix MLP 预测 7 维意识指标）→ 自读（predict_consciousness_features）
→ 调制（本 Mixin 把意识指标作为偏置注入状态演化）→ 再涌现（下一轮状态因此不同）。

设计决策（实查 core.py / consciousness/metrics.py 后定）：
1. 反馈源：默认 7 维 MLP 自预测（self_mlp）。理由——spontaneous_evolve 运行在
   纯矩阵内源动力学中，5 维 sync 引擎指标（connectivity_matrix/band_power/quantum_*）
   依赖外部脑电输入，在自发演化回路里不可得。7 维特征由 compact(mean+std pool)
   → MLP 产出，数值已被 stage_processing_mixin clip 到 [0,1]（valence [-1,1]），
   有界。回环（echo chamber）风险评估：特征是状态的确定性函数，回注=状态用自身
   摘要调制自身；但 (a) 幅度系数默认 0.02 极低；(b) 扩散+噪声+软阈值主导演化；
   (c) E3 稳定性测试 N 步不发散作为判据。source=external 留作未来 5 维混合源入口。
2. 注入方式：默认 additive（state += strength * proj(feedback)）。理由——
   additive 幅度直接由 strength 界定，不会乘法发散；gating（乘法）在投影值大时
   易 runaway，作为 config 选项保留但不默认。
3. 幅度：strength 配置化（P363），默认 0.02，防自我强化失稳。

L8 约束：任何异常 → 返回原张量，不 crash、不阻断主演化。
enabled 默认 false（零回归），实证 E1-E3 达标后由配置启用。

接入：CognitiveMatrixCore 多继承（core.py）——遵循 P168 Mixin 模式。
"""
import logging
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

logger = logging.getLogger("CognitiveMatrixCore")


class ConsciousnessFeedbackMixin:
    """意识反馈回注：把读出的意识指标调制回 matrix 状态演化。"""

    _CONSCIOUSNESS_FEEDBACK_DEFAULTS: Dict[str, Any] = {
        "enabled": False,           # 默认关（零回归），实证达标后启用
        "source": "self_mlp",        # self_mlp=7维自预测 / external=外部传入
        "injection": "additive",     # additive / gating
        "strength": 0.02,            # 调制强度系数（低幅度防自激）
        "feedback_dim": 7,           # 反馈向量维度（eci/phi/gwt/activation/coherence/valence/arousal）
        "normalize": True,            # 反馈向量进投影前做 LayerNorm 稳定幅度
        # ---- [P759] 投影层解冻为可训练控制器（冻结层→可训练）----
        "trainable": False,          # 解冻开关：true=requires_grad=True 并入统一优化器；默认关（零回归）
        "train_loss_weight": 0.05,   # 投影学习项并入 e2e 损失的权重（=梯度缩放系数，P363）
        "train_evolve_steps": 1,     # 损失图内可微自发演化步数（默认 1，防爆图/省显存）
        "strength_cap": 0.15,        # 投影输出每维幅度上限（>0 才 clamp，防爆）
        "lr_scale": 0.5,             # 投影参数组学习率系数（相对统一 lr，train_end_to_end_step 参数组用）
    }

    def _load_consciousness_feedback_config(self) -> Dict[str, Any]:
        """读取 p757 配置（走 config_router，不硬编码路径；L8 缺失/异常 → 默认）"""
        cfg = dict(self._CONSCIOUSNESS_FEEDBACK_DEFAULTS)
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _c = load_yaml_config(
                "services_training_unified_unified_training", required=False) or {}
            _p757 = (_c.get("p757") or {}).get("consciousness_feedback") or {}
            for k in cfg:
                if k in _p757:
                    cfg[k] = _p757[k]
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("p757 意识反馈配置读取失败，用默认: %s", _e)
        return cfg

    def _get_consciousness_feedback_vector(
        self,
        external: Optional[torch.Tensor] = None,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> Optional[torch.Tensor]:
        """获取反馈向量。

        Args:
            external: 外部传入的反馈向量（source=external 时用）；None 则内部自预测。
            cfg: 预加载的配置（避免重复读）；None 则现场读。

        Returns:
            (feedback_dim,) float32 张量；失败/不可用 → None。
        """
        if cfg is None:
            cfg = self._load_consciousness_feedback_config()
        if not cfg.get("enabled", False):
            return None

        source = cfg.get("source", "self_mlp")
        try:
            if source == "external" and external is not None:
                vec = external
            elif source == "self_mlp" and hasattr(self, 'predict_consciousness_features'):
                vec = self.predict_consciousness_features()
            elif external is not None:
                vec = external
            else:
                return None

            if vec is None:
                return None
            vec = vec.detach().to(torch.float32)
            # 对齐维度：多了均值池化，少了零填充
            fd = int(cfg.get("feedback_dim", 7))
            if vec.numel() > fd:
                vec = vec.reshape(-1)[:fd]
            elif vec.numel() < fd:
                pad = torch.zeros(fd - vec.numel(), dtype=torch.float32, device=vec.device)
                vec = torch.cat([vec.reshape(-1), pad], dim=0)
            return vec
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("意识反馈向量获取失败: %s", _e)
            return None

    def _apply_consciousness_feedback_modulation(
        self,
        current_tensor: torch.Tensor,
        feedback_vec: Optional[torch.Tensor] = None,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        """把意识反馈向量调制注入状态张量演化。

        这是闭环的"调制"环节：把读出的意识指标作为偏置/门控注入
        (T, E, R, S) 状态张量，使下一轮演化受意识状态影响。

        Args:
            current_tensor: (T, E, R, S) 当前状态张量
            feedback_vec: 预取的反馈向量（None 则现场取）
            cfg: 预加载配置

        Returns:
            调制后的状态张量（disabled 时原样返回，零回归）。
        """
        if cfg is None:
            cfg = self._load_consciousness_feedback_config()
        if not cfg.get("enabled", False):
            return current_tensor

        if feedback_vec is None:
            feedback_vec = self._get_consciousness_feedback_vector(cfg=cfg)
        if feedback_vec is None:
            return current_tensor

        try:
            fd = int(cfg.get("feedback_dim", 7))
            sdim = int(getattr(self, 'state_dim', current_tensor.shape[-1]))

            # Lazy init 投影层：feedback_dim → state_dim（小参数量，~2K）
            if not hasattr(self, '_cons_feedback_proj'):
                self._cons_feedback_proj = nn.Sequential(
                    nn.Linear(fd, sdim),
                ).to(current_tensor.device)
                # 初始化小权重：投影初始接近零，不破坏既有演化
                nn.init.normal_(self._cons_feedback_proj[0].weight, mean=0.0, std=0.01)
                nn.init.zeros_(self._cons_feedback_proj[0].bias)

            proj = self._cons_feedback_proj  # (sdim,)

            # [P759] 解冻开关每调用同步：trainable=true → requires_grad=True
            # （投影作为本 nn.Module 的子模块，自动并入 self.parameters() → 统一优化器；
            # 不建独立优化器/独立 backward——P145）；false → 回到 P757 冻结态。
            _trainable = bool(cfg.get("trainable", False))
            for _p in proj.parameters():
                _p.requires_grad_(_trainable)

            # 归一化反馈向量稳定幅度（可选）
            if cfg.get("normalize", True):
                feedback_vec = torch.tanh(feedback_vec)

            modulation = proj(feedback_vec)  # (sdim,)

            # [P759] 幅度上限：投影输出 clamp 防自激（低强度防失稳）
            _cap = float(cfg.get("strength_cap", 0.0))
            if _cap > 0:
                modulation = torch.clamp(modulation, min=-_cap, max=_cap)

            strength = float(cfg.get("strength", 0.02))
            injection = cfg.get("injection", "additive")

            # 广播：(sdim,) → (1,1,1,sdim) → (T,E,R,sdim)
            modulation = modulation.reshape(1, 1, 1, sdim)

            if injection == "gating":
                # 乘法门控：state *= (1 + strength * modulation)
                # 限制门控范围 [0.9, 1.1] 防爆
                gate = 1.0 + strength * modulation
                gate = torch.clamp(gate, min=0.9, max=1.1)
                result = current_tensor * gate
            else:
                # additive（默认）：state += strength * modulation
                result = current_tensor + strength * modulation

            return result
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("意识反馈调制注入失败（返回原张量）: %s", _e)
            return current_tensor

    # ── [P759] 可训练投影层学习项（并入统一损失图，不建独立优化器）──

    def compute_consciousness_feedback_train_loss(
        self,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> Optional[torch.Tensor]:
        """[P759] 投影层学习项：可微自发演化轨迹 → 意识预测器自监督 MSE。

        训练路径接入点（实查后定，证据见 P759 文档）：
        - 投影层是本 nn.Module 的子模块（lazy init 时 self._cons_feedback_proj = nn.Sequential），
          自动并入 self.parameters() → train_end_to_end_step 的统一 Adam 即覆盖投影参数。
        - 本方法只返回损失项，由 compute_end_to_end_loss（P752 恢复）聚合进总损失，
          统一 backward 反传——无第二优化器、无第二 backward（P752 train_consciousness_step
          内部自建 Adam 的反例不重蹈）。

        学习目标：调制后的演化轨迹，其自预测 7 维意识指标仍与"状态统计派生目标"
        （eci/phi/activation，与 P752 predictor_loss 同源）一致——即反馈通路学习
        "如何用意识指标调制自身演化而不破坏自洽"。反馈向量本身 detach（状态→MLP
        的图不断），梯度只流经投影参数：d(loss)/d(proj) = 演化轨迹对调制的响应 × 预测器梯度。

        Returns:
            损失张量（带 grad_fn，已乘 train_loss_weight）；未启用/失败 → None。
        """
        import torch.nn.functional as F  # 局部导入避免模块级膨胀

        if cfg is None:
            cfg = self._load_consciousness_feedback_config()
        if not cfg.get("enabled", False) or not cfg.get("trainable", False):
            return None
        try:
            # 可微演化轨迹：从当前状态 leaf 克隆进图（不写回 _state_param，无副作用）
            current = self._state_param.clone()
            steps = max(1, int(cfg.get("train_evolve_steps", 1)))
            decay_scale = self.get_avidya_decay_scale()
            diffusion_coeff = max(0.1, 1.0 - decay_scale * 0.3)
            for _ in range(steps):
                rolled_t = torch.roll(current, 1, dims=0)
                rolled_e = torch.roll(current, 1, dims=1)
                diffused = (
                    diffusion_coeff * current
                    + (1.0 - diffusion_coeff) * 0.25 * (
                        rolled_t + torch.roll(current, -1, dims=0)
                        + rolled_e + torch.roll(current, -1, dims=1)
                    )
                )
                noise = torch.randn_like(diffused) * 0.1
                current = diffused + noise
                # 复用同一调制路径（投影在图中，梯度经此流回投影参数）
                current = self._apply_consciousness_feedback_modulation(current, cfg=cfg)

            # compact(mean+std pool) → 意识预测器
            mean_pool = torch.mean(current, dim=(0, 1, 2))
            std_pool = torch.std(current, dim=(0, 1, 2))
            compact = torch.cat([mean_pool, std_pool], dim=0)
            pred = self.consciousness_predictor(compact.unsqueeze(0))  # (1, 7)

            # 目标派生（与 P752 predictor_loss 同源，全 detach）
            state_flat = current.reshape(-1)
            state_entropy = -torch.mean(state_flat * torch.log(state_flat.abs() + 1e-8))
            target_eci = torch.sigmoid(state_entropy * 0.1).detach()
            active_ratio = (state_flat.abs() > 0.01).float().mean().detach()
            state_var = torch.var(state_flat)
            target_phi = torch.sigmoid(state_var * 10).detach()
            target = torch.tensor(
                [[target_eci, target_phi, 0.1, active_ratio, 0.5, 0.0, 0.5]],
                device=pred.device, dtype=pred.dtype,
            )
            weight = float(cfg.get("train_loss_weight", 0.05))
            return F.mse_loss(pred, target) * weight
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("P759 反馈投影学习项计算失败（跳过，返回 None）: %s", _e)
            return None

    # ── [P767] O2: 柱1 WholeBrainAE 重建 MSE 并入统一主 loss ──

    def compute_whole_brain_recon_train_loss(
        self,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> Optional[torch.Tensor]:
        """[P767] 柱1重建项：matrix compact → WholeBrainAE.enc_m/dec_m → 重建 MSE 加权进主 loss。

        仿 P759 compute_consciousness_feedback_train_loss 先例：本方法只返回损失项，
        由 compute_end_to_end_loss 聚合进总损失，统一 backward 反传——
        无第二优化器、无第二 backward（P145 合规）。

        训练路径：
        - WholeBrainAE 实例由引擎加载后经 set_p767_ae_ref() 注入本核心（_p767_ae_ref）。
        - compact(256D) → AE.enc_m → z(128) → AE.dec_m → recon(256D) → MSE(recon, compact)。
        - AE 参数（enc_m/dec_m/latent_norm）经此损失图反传，由统一 Adam 更新。
        - 权重默认 0.05（低权重防扰主训练，仿 P759 train_loss_weight=0.05）。

        Returns:
            损失张量（带 grad_fn，已乘 recon_loss_weight）；未启用/无AE引用/失败 → None。
        """
        import torch.nn.functional as F  # 局部导入

        if cfg is None:
            try:
                from common.L3_0_base.config.config_router import load_yaml_config
                _c = load_yaml_config(
                    "services_training_unified_unified_training", required=False) or {}
                cfg = (_c.get("p767") or {})
            except Exception as e:
                logger.warning("compute_whole_brain_recon_train_loss 执行失败: %s", e)
                cfg = {}
        if not cfg.get("recon_enabled", True):
            return None

        ae = getattr(self, '_p767_ae_ref', None)
        if ae is None:
            return None  # AE 引用未注入（零回归）

        try:
            # 当前 matrix compact 状态（256D，带 grad——state 是 leaf 参数）
            compact = self._get_compact_state()
            if compact.dim() == 1:
                compact = compact.unsqueeze(0)  # (1, 256)

            # 通过 AE 的 matrix 通路：enc_m → latent_norm → dec_m
            z_m = ae._encode_to_shared(compact.float(), ae.enc_m)
            recon_m = ae.dec_m(z_m)

            weight = float(cfg.get("recon_loss_weight", 0.05))
            return F.mse_loss(recon_m, compact.float()) * weight
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("P767 柱1重建项计算失败（跳过，返回 None）: %s", _e)
            return None

    def set_p767_ae_ref(self, ae: Any) -> None:
        """[P767] 注入 WholeBrainAE 实例引用（由引擎/系统在组件加载后调用）。"""
        self._p767_ae_ref = ae
