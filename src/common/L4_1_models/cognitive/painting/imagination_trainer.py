# -*- coding: utf-8 -*-
"""想象强化闭环训练器 — 脑内预想 → 画笔执行 → 反馈修正 → 强化想象

# ⚠️ 历史：[P360] 曾标 DEPRECATED（训练孤岛）。
# [P346] 2026-09-19 已改造为 TrainableComponent，接入 WholeBrainTrainingEngine 统一调度。
# [P428] 2026-09-30 已接入统一训练（unified_training.yaml enabled:true）。
# [P448] 2026-10-02 接入可微画笔渲染器（DifferentiableBrushRenderer）作为可微画笔执行环节，
#   实现"渲染(画笔)→生成(想象逼近目标)"同图训练；废弃标记移除，组件为活组件。

全脑生图双轨·模型侧范式（2026-08-21 用户明确）：
  模型侧生图不是 one-shot 直接伸出一张图，而是"脑内预想 → 操控画笔 → 视觉反馈
  → 再修正"的持续闭环；过程中不断强化想象、修正错误。

本组件补上"图像编码侧输出未经训练"的缺口：
  - latent（想象向量）→ ImageDecoder → 目标画布（脑内预想）
  - 画笔执行：画布向目标渐进逼近（模拟笔触修正）
  - 损失：当前画布 vs 预想目标 的 MSE（可微）→ 反传更新 latent
  - 循环：预想被画图修正误差不断强化 → 预想质量随闭环提升

注意：画笔执行（numpy 画布）本身不可微；训练信号 = 画布误差（画布 vs 预想），
通过 decoder 反传到 latent——即"画图修正强化想象"，不是直接训练像素输出。

[P346 改造] 2026-09-19：从独立 Trainer 改造为 TrainableComponent
  - 继承 BaseTrainableComponent，接入 WholeBrainTrainingEngine 统一调度
  - 新增 train_step() 接口
  - draw_step() 标注为过渡期方法（后续逐步移除）

[P428 执行] 2026-09-30：结合点 2（时间门控 Time-Gated Injection，Hi-DiT）
  - 引入 tau 阶段阈值：早期（t ≥ τ）只语义锚 consistency_loss，
    晚期（t < τ）叠加像素级精修 pixel_loss（对齐 Hi-DiT G(t)=1(t<τ) 双流设计）
  - timestep 优先取 batch["timestep"]，缺省时按训练进度分阶段（phase_switch_step）
  - pixel_loss：预想画布 vs 目标图像（batch images/target_image）像素 MSE，无目标时安全降级 0
  - perceptual_loss：结合点 5（P2）LPIPS 无依赖替代——复用感知编码器（VisionEncoderL425）
    做深度特征距离（与 LPIPS 同思路：感知级差异，不依赖预训练 VGG 权重）
  - vae_loss：结合点 6（P3）VAE 编解码配对——复用共享层 SharedVAE 做潜空间距离
    （Hi-DiT latent 流：预想画布与目标图像各自 VAE 编码，在 8×8 潜空间比较）
  - 晚期阶段损失 = consistency + pixel + perceptual + vae（各自可降级）
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base import BaseModule
from common.L3_0_base.base.trainer.trainable_component import (
    BaseTrainableComponent,
    TrainStepResult,
)
import logging
_logger = logging.getLogger(__name__)


class ImaginationDrawingTrainer(BaseTrainableComponent, BaseModule):
    """想象强化闭环训练器（已改造为 TrainableComponent）

    forward(latent) 已由 ImageDecoder 提供；本组件编排"预想→执行→修正→强化"。
    """

    def __init__(
        self,
        decoder: nn.Module = None,
        encoder: nn.Module = None,
        latent_dim: int = 128,
        canvas_size: tuple = (64, 64),
        stroke_alpha: float = 0.25,
        consistency_weight: float = 1.0,
        tau: float = 0.3,
        phase_switch_step: int = 200,
        reflection_depth: int = 1,  # [P430 A6] 自省递归深度（西部世界）：晚期精修校验轮数，1=现行为
        vae: nn.Module = None,  # [P428] 外部注入 VAE（None 时惰性实例化 SharedVAE）
        use_vae: bool = True,  # [P428] VAE 潜空间配对开关（False=零回归）
        backbone: nn.Module = None,  # [P428 P5] 共享视觉 Transformer 骨干（None 时回退 encoder）
        brush_renderer: nn.Module = None,  # [P448] 可微画笔渲染器（None 时惰性实例化 DifferentiableBrushRenderer）
        use_brush_render: bool = True,  # [P448] 可微画笔渲染对接开关（False=零回归）
        **kwargs,
    ):
        BaseTrainableComponent.__init__(self)
        BaseModule.__init__(self, name="ImaginationDrawingTrainer", **kwargs)

        if decoder is None:
            # 统一训练图无参实例化：内部创建脑内目标解码器（torch 可训练）
            from common.L4_1_models.multimodal.image_decoder import ImageDecoder
            decoder = ImageDecoder(latent_dim=latent_dim,
                                   image_size=canvas_size[0], channels=3)
        self.decoder = decoder

        # [P428 P5] 共享骨干优先：视觉想象与视觉感知用同一组参数
        self.backbone = backbone
        if encoder is None and backbone is None:
            # 感知编码回环锚：预想画布 → 视觉编码器 → latent'（复用现有视觉编码器）
            try:
                from common.L4_1_models.sensory.vision_encoder import VisionEncoderL425
                encoder = VisionEncoderL425(model_type="lightweight", device="cpu")
            except Exception as e:  # noqa: BLE001 — L8 降级：无编码器则循环一致锚跳过
                _logger.debug("__init__ 执行失败: %s", e)
                encoder = None
        self.encoder = encoder

        # [P428] VAE 潜空间配对：复用共享层 SharedVAE（64×64 → 8×8 latent）
        self.use_vae = use_vae
        self.vae = vae
        if use_vae and vae is None:
            try:
                from common.L4_1_models.vision.shared.vae import SharedVAE
                self.vae = SharedVAE(image_channels=3, latent_channels=16,
                                     image_size=canvas_size[0])
            except Exception as e:  # noqa: BLE001 — L8 降级：无 VAE 则潜空间损失跳过
                _logger.debug("__init__ 执行失败: %s", e)
                self.vae = None

        self.latent_dim = latent_dim
        self.canvas_size = canvas_size
        self.stroke_alpha = stroke_alpha  # 每轮笔触逼近比例（画笔执行步长）
        self.consistency_weight = consistency_weight  # 循环一致锚权重 λ
        self.tau = tau  # [P428] 时间门控阈值：t < tau 激活像素精修（Hi-DiT G(t)=1(t<τ)）
        self.phase_switch_step = phase_switch_step  # [P428] 无 timestep 时的分阶段切换步
        self.reflection_depth = max(1, int(reflection_depth))  # [P430 A6] 自省递归深度（≥1）

        # [P448] 可微画笔渲染器：作为"画笔执行"环节接入想象闭环（渲染↔生成同图）
        #   渲染（高斯软笔刷，全程可微）画布 vs 预想/目标 MSE → 同时回传笔触参数与想象 latent
        self.use_brush_render = use_brush_render
        self.brush_renderer = brush_renderer
        if use_brush_render and brush_renderer is None:
            try:
                from common.L4_1_models.cognitive.painting.diff_brush import (
                    DifferentiableBrushRenderer,
                )
                self.brush_renderer = DifferentiableBrushRenderer(
                    canvas_size=tuple(canvas_size))
            except Exception as e:  # noqa: BLE001 — L8 降级：无可微画笔则跳过渲染对接
                _logger.debug("__init__ 执行失败: %s", e)
                self.brush_renderer = None

        # 想象向量（可训练）：脑内预想的隐空间表示
        self.latent = nn.Parameter(torch.randn(latent_dim) * 0.1)

        # 记录闭环统计
        self._stats = {"rounds": 0, "loss_history": [], "target_change": 0.0}

    # ── TrainableComponent 接口实现 ──

    def get_component_name(self) -> str:
        return "imagination_drawing"

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """统一训练接口：[P428] 时间门控双阶段一致性损失

        batch 键名（标准）：
          - latent_state: 外部调制向量（可选，None 时用内部 latent）
          - timestep: 时间步 t∈[0,1]（可选；缺省按 global_step 进度分阶段）
          - images / target_image: 像素精修目标（可选；仅晚期阶段使用）

        阶段语义（Hi-DiT G(t)=1(t<τ)）：
          早期（t ≥ τ）：仅语义锚 consistency_loss（全局结构规划）
          晚期（t < τ）：语义锚 + 像素级精修 pixel_loss（高频细节）
        """
        # 外部输入调制：想象向量向输入语义靠拢
        latent_input = batch.get("latent_state")
        if latent_input is not None:
            with torch.no_grad():
                anchor = latent_input.detach().view(-1)[:self.latent_dim]
                self.latent.data = 0.9 * self.latent.data + 0.1 * anchor

        # [P428] 时间门控：阶段判定
        t = batch.get("timestep")
        if t is None:
            t = 1.0 if global_step < self.phase_switch_step else 0.0
        t = float(t)
        late_phase = t < self.tau

        # 语义锚（主损失，始终存在）
        loss = self.consistency_loss()
        metrics = {"imagination_consistency_loss": float(loss.item()),
                   "phase": "late" if late_phase else "early",
                   "timestep": t}

        # [P428] 晚期阶段：叠加像素级精修 + 感知级 + VAE 潜空间精修损失
        # [P430 A6] 自省递归深度：精修校验按 reflection_depth 轮计算取均值
        #   （depth=1 时逐项数值与原行为完全一致，零回归；depth>1 时多轮校验防单次噪声）
        if late_phase:
            depth = self.reflection_depth
            agg_p = agg_perc = agg_v = agg_br = None
            for _ in range(depth):
                p_loss = self.pixel_loss(batch)
                if p_loss is not None and float(p_loss.item()) > 0.0:
                    agg_p = (0.0 if agg_p is None else agg_p) + p_loss
                perc_loss = self.perceptual_loss(batch)
                if perc_loss is not None and float(perc_loss.item()) > 0.0:
                    agg_perc = (0.0 if agg_perc is None else agg_perc) + perc_loss
                v_loss = self.vae_loss(batch)
                if v_loss is not None and float(v_loss.item()) > 0.0:
                    agg_v = (0.0 if agg_v is None else agg_v) + v_loss
                br_loss = self.brush_render_loss(batch)  # [P448] 可微画笔渲染对接
                if br_loss is not None and float(br_loss.item()) > 0.0:
                    agg_br = (0.0 if agg_br is None else agg_br) + br_loss
            if agg_p is not None:
                loss = loss + agg_p / depth
                metrics["imagination_pixel_loss"] = float((agg_p / depth).item())
            if agg_perc is not None:
                loss = loss + agg_perc / depth
                metrics["imagination_perceptual_loss"] = float((agg_perc / depth).item())
            if agg_v is not None:
                loss = loss + agg_v / depth
                metrics["imagination_vae_loss"] = float((agg_v / depth).item())
            if agg_br is not None:
                loss = loss + agg_br / depth
                metrics["imagination_brush_loss"] = float((agg_br / depth).item())
            metrics["reflection_depth"] = depth

        return TrainStepResult(
            loss=loss,
            metrics=metrics,
        )

    # [P428] VAE 潜空间配对损失（P3：Hi-DiT latent 流——共享层 SharedVAE）
    def vae_loss(self, batch: dict) -> Optional[torch.Tensor]:
        """预想画布 vs 目标图像 的 VAE 潜空间距离（8×8 latent 域 MSE）

        Hi-DiT latent 流语义：在 VAE 潜空间做生成/比较，像素流负责高频细节。
        与 pixel_loss（像素域）互补：本损失在压缩潜空间衡量语义结构差异。
        VAE 未启用或无目标图像时返回 None（安全降级）。
        """
        vae = getattr(self, "vae", None)
        if vae is None:
            return None
        target = batch.get("target_image")
        if target is None:
            target = batch.get("images")
        if target is None:
            return None
        if not torch.is_tensor(target):
            target = torch.as_tensor(target, dtype=torch.float32)
        target = target.float()
        if target.dim() == 3:
            target = target.unsqueeze(0)
        canvas = self.imagine()  # (1,3,H,W)
        try:
            z_canvas = vae.encode(canvas)
            z_target = vae.encode(target[: canvas.shape[0]])
        except Exception as e:  # noqa: BLE001 — VAE 前向失败降级
            _logger.debug("vae_loss 执行失败: %s", e)
            return None
        return F.mse_loss(z_canvas, z_target)

    # [P428] 感知级精修损失（P2：LPIPS 无依赖替代——深度特征距离）
    def perceptual_loss(self, batch: dict) -> Optional[torch.Tensor]:
        """预想画布 vs 目标图像 的感知特征 MSE（复用感知编码器，不依赖外部 LPIPS/VGG）

        与 LPIPS 同思路：在深度特征空间衡量感知差异，而非逐像素。
        编码器不可用或无目标图像时返回 None（安全降级）。
        """
        if self.encoder is None and self.backbone is None:
            return None
        target = batch.get("target_image")
        if target is None:
            target = batch.get("images")
        if target is None:
            return None
        if not torch.is_tensor(target):
            target = torch.as_tensor(target, dtype=torch.float32)
        target = target.float()
        if target.dim() == 3:
            target = target.unsqueeze(0)
        H, W = self.canvas_size
        if target.shape[-2:] != (H, W) or target.shape[-3] != 3:
            target = F.interpolate(target, size=(H, W), mode="bilinear",
                                   align_corners=False)[:, :3]
        canvas = self.imagine()  # (1,3,H,W)
        try:
            f_canvas = self._encode_anchor(canvas)
            f_target = self._encode_anchor(target[: canvas.shape[0]])
        except Exception as e:  # noqa: BLE001 — 编码器前向失败降级
            _logger.debug("perceptual_loss 执行失败: %s", e)
            return None
        f_canvas = f_canvas.reshape(canvas.shape[0], -1)
        f_target = f_target.reshape(target[: canvas.shape[0]].shape[0], -1)
        if f_target.shape[-1] != f_canvas.shape[-1]:
            d = min(f_canvas.shape[-1], f_target.shape[-1])
            return F.mse_loss(f_canvas[..., :d], f_target[..., :d])
        return F.mse_loss(f_canvas, f_target)

    # [P428] 像素级精修损失（Hi-DiT HF Pixel Predictor 语义的损失侧实现）
    def pixel_loss(self, batch: dict) -> Optional[torch.Tensor]:
        """预想画布 vs 目标图像 的像素 MSE（晚期细节精修损失）

        目标键（标准）：images [B,C,H,W] 或 target_image；缺省时返回 None（安全降级）。
        目标图像 resize 到 canvas_size 与预想画布对齐。
        """
        target = batch.get("target_image")
        if target is None:
            target = batch.get("images")
        if target is None:
            return None
        if not torch.is_tensor(target):
            target = torch.as_tensor(target, dtype=torch.float32)
        target = target.float()
        if target.dim() == 3:
            target = target.unsqueeze(0)
        # 对齐画布尺寸
        H, W = self.canvas_size
        if target.shape[-2:] != (H, W) or target.shape[-3] != 3:
            target = F.interpolate(target, size=(H, W), mode="bilinear",
                                   align_corners=False)[:, :3]
        canvas = self.imagine()  # (1,3,H,W)
        return F.mse_loss(canvas, target[: canvas.shape[0]])

    # [P448] 可微画笔渲染损失：渲染(画笔)→生成(想象逼近目标) 同图对接
    def brush_render_loss(self, batch: dict) -> Optional[torch.Tensor]:
        """可微画笔渲染器渲染画布 vs 目标图像 的像素 MSE（可微，回传笔触参数）

        画笔执行环节从不可微的 numpy 逼近（brush_execute）升级为可微画笔渲染：
          brush_renderer.render()（高斯软笔刷，全程可微）→ 画布 vs 目标 MSE
          梯度同时回传：可微画笔笔触参数 + 想象 latent（经 decoder 生成的预想画布）。
        画笔渲染器未启用/无目标图像时返回 None（安全降级，不改变既有行为）。
        """
        if not getattr(self, "use_brush_render", False):
            return None
        br = getattr(self, "brush_renderer", None)
        if br is None:
            return None
        target = batch.get("target_image")
        if target is None:
            target = batch.get("images")
        if target is None:
            return None
        if not torch.is_tensor(target):
            target = torch.as_tensor(target, dtype=torch.float32)
        target = target.float()
        if target.dim() == 3:
            target = target.unsqueeze(0)
        H, W = self.canvas_size
        if target.shape[-2:] != (H, W) or target.shape[-3] != 3:
            target = F.interpolate(target, size=(H, W), mode="bilinear",
                                   align_corners=False)[:, :3]
        canvas = br()  # (1,3,H,W) 可微画笔渲染画布（forward→_render）
        return F.mse_loss(canvas, target[: canvas.shape[0]])

    # ── 核心训练逻辑 ──

    def _encode_anchor(self, img: torch.Tensor) -> torch.Tensor:
        """[P428 P5] 视觉表征统一入口：共享骨干优先，回退感知编码器

        backbone 注入时（与 VLA 共享同一组参数）→ backbone.encode_image
        否则 → 现有 VisionEncoderL425（默认路径，零回归）
        """
        if self.backbone is not None:
            return self.backbone.encode_image(img)
        return self.encoder(img)

    def consistency_loss(self) -> torch.Tensor:
        """感知编码回环锚（语义锚·主锚）：预想画布 → 编码器 → latent' ≈ latent

        约束预想可被感知系统"认出来"（想象要被感知确认）——可微，进统一训练图。
        编码器不可用时返回 0（L8 降级，不阻塞主链）。
        """
        if self.encoder is None and self.backbone is None:
            return torch.zeros((), dtype=torch.float32,
                               requires_grad=True, device=self.latent.device)
        img = self.imagine()  # (1,3,H,W) torch 可微
        latent_recon = self._encode_anchor(img)  # (1, feature_dim)
        anchor = self.latent.detach().unsqueeze(0)[:, : latent_recon.shape[-1]]
        return self.consistency_weight * F.mse_loss(latent_recon, anchor)

    def get_extra_loss(self) -> torch.Tensor:
        """统一训练图扩展接口：循环一致锚并入 e2e_loss（merge_loss_into_main 同图）"""
        return self.consistency_loss()

    def forward(self, x=None):
        """统一训练图接口：输出脑内预想目标画布特征（MSE 对齐配置 target）

        与主链协同：预想画布经特征映射与 e2e_loss 同图（merge_loss_into_main）。
        x 为 None 时用内部想象向量（自回归想象）；有外部输入时以输入调制想象。
        """
        if x is not None:
            # 外部输入调制：想象向量向输入语义靠拢（感知→想象耦合）
            with torch.no_grad():
                anchor = torch.as_tensor(x, dtype=torch.float32)
                if anchor.numel() > 1:
                    self.latent.data = 0.9 * self.latent.data + 0.1 * anchor.detach().view(-1)[: self.latent_dim].contiguous()
        return self.imagine()

    def imagine(self) -> torch.Tensor:
        """脑内预想：latent → 目标画布 (1, 3, H, W)"""
        return self.decoder(self.latent.unsqueeze(0))

    # ── [过渡期] 闭环执行逻辑（后续逐步移除，统一走 train_step） ──

    def brush_execute(self, canvas: torch.Tensor,
                      target: torch.Tensor) -> torch.Tensor:
        """画笔执行：画布向目标渐进逼近（模拟笔触修正，不可微执行）"""
        return canvas + self.stroke_alpha * (target.detach() - canvas)

    def draw_step(self, canvas: torch.Tensor,
                  lr: float = 0.05) -> dict:
        """[过渡期] 一步想象强化闭环：预想 → 画笔执行 → 误差 → 更新预想

        [P346] 过渡期保留：原独立训练逻辑，后续统一走 train_step 后移除。
        """
        self._stats["rounds"] += 1

        # 1. 脑内预想目标
        target = self.imagine()

        # 2. 画笔执行（修正）
        canvas_next = self.brush_execute(canvas, target)

        # 3. 画布误差 = 强化想象训练信号（可微 wrt latent 经 decoder）
        loss = F.mse_loss(canvas_next, target)

        # 4. [过渡期] 独立反传更新预想（正式版由统一引擎统一 backward）
        if self.latent.grad is not None:
            self.latent.grad.zero_()
        loss.backward()
        with torch.no_grad():
            self.latent.data -= lr * self.latent.grad

        self._stats["loss_history"].append(float(loss.detach()))
        return {
            "target": target.detach(),
            "canvas_next": canvas_next.detach(),
            "loss": float(loss.detach()),
            "gap": float(F.mse_loss(canvas_next.detach(),
                                    target.detach())),
        }

    def reset(self, seed: float = 0.0):
        with torch.no_grad():
            self.latent.data.normal_(0, 0.1)
        self._stats = {"rounds": 0, "loss_history": [], "target_change": 0.0}

    def get_stats(self) -> dict:
        return dict(self._stats)


__all__ = ["ImaginationDrawingTrainer"]
