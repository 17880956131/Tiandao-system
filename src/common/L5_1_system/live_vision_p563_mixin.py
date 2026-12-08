# -*- coding: utf-8 -*-
"""[P1038/P168] P563 live 视觉装配 Mixin（从 training_step_mixin 抽取，≤500 行）。

职责：
- [P563 方案A] `_p563_assemble_live_vision`：把 P558 live self.vision_encoder 接入统一训练图
  并补挂参数组；fresh build 先入表由 _p711 遍历收录，续训路径 add_param_group 补挂。

依赖：
- 宿主装配的 live 视觉实例经 `getattr(self, 'vision_encoder', None)` 运行时解析，属性由
  ensure_systems_mixin 挂载；本 Mixin 不负责实例化；
- 日志沿用 self._logger；engine 为入参；组件表 engine._trainable_components 运行时兜底；
- 不引用主文件模块级函数/类；不持有模型权重、不构成独立训练器/优化器。

创建时间：2026-11-18（P1038 规则 G 超长治理 P0 第五片抽取；纯结构搬迁，未改逻辑/签名/常量）。
"""


class LiveVisionP563Mixin:
    """P563 live 视觉装配：live 编码器接入统一训练图并补挂参数组。"""
    def _p563_assemble_live_vision(self, engine) -> None:
        """[P563 方案A] 把 P558 live self.vision_encoder 接入统一训练图并补挂参数组。

        假收敛根因（实查）：P563 tick 直接调 self.vision_encoder.train_step 前向，
        该 P558 单例（ensure_systems_mixin._ensure_system_vision_core 装配、加载
        data/weights/vision_l425.pt）与 engine 从 unified_training 配置新加载的
        vision_encoder 是两个独立实例；tick 线程无 optimizer.step、live 实例也未进
        engine._trainable_components / 统一优化器 → 权重零更新 → 视觉 loss 恒值。

        本方法把 live 实例挂进 engine 表 "vision_encoder"，由主循环
        train_component_step 统一 backward + optimizer.step 应用梯度（P145）。
        优化器时序（P879-12 先例）：fresh build（optimizer=None）先入表，_p711
        遍历注册参数组自动收录；续训（optimizer 已构建）add_param_group 补挂，
        不重建、不清 AdamW 状态。失败仅 warning 降级，不阻断主训练链。
        """
        try:
            v = getattr(self, "vision_encoder", None)
            if v is None or not hasattr(v, "train_step"):
                return
            tc = getattr(engine, "_trainable_components", None)
            if tc is None:
                return
            # 幂等：已挂同一实例则跳过（引擎热重建后表为空会自然重挂）
            if tc.get("vision_encoder") is v:
                return
            tc["vision_encoder"] = v
            opt = getattr(engine, "optimizer", None)
            if opt is not None:
                # 续训路径：优化器已含其他组件参数，补挂 live 视觉参数组（不重建、不清状态）
                try:
                    if hasattr(engine, "register_group_from_config"):
                        engine.register_group_from_config("vision", v)
                    opt.add_param_group({
                        "params": [p for p in v.parameters() if p.requires_grad],
                        "lr": 5e-4, "weight_decay": 1e-5,
                    })
                except Exception as _og:
                    self._logger.debug(
                        "[P563] live vision 参数组补挂跳过: %s", _og)
            n_params = sum(p.numel() for p in v.parameters() if p.requires_grad)
            self._logger.info(
                "[P563] live 视觉编码器已接入统一训练图 (params=%d, 梯度由主循环统一step)",
                n_params)
        except Exception as e:
            self._logger.warning(
                "[P563] live 视觉装配块异常(降级不阻断主训练链): %s",
                str(e)[:150])
