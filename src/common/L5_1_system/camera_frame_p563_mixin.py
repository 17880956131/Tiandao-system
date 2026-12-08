"""[P1038 阶段化重构 第五片] P563/P871-4 摄像头帧写缓冲 Mixin。

从 training_step_mixin.unified_train_step 抽离的摄像头帧门控/预处理/打标/写缓冲
子段（原 L280-344；外层守卫 L278、外层兜底 L347-348 随本片下沉）。
阶段化重构：共享状态显式传参，按"行为等价"门禁。

方法契约：_p563_camera_frame_to_buffer(data_buffer) -> None
- data_buffer 为 P362 共享缓冲单例；None → 静默返回（L8 降级）；
- 摄像头单例未存活 → 不写缓冲；
- 虚拟模式 fail-closed：仅放行 source 以 'rtsp_' 开头的网络摄像头真实帧，
  其余跳过并累计 self._p563_camera_virtual_skip；
- 真实帧归一化/插值 64×64，打标 rotating/frame_age_s 后六键写入缓冲；
- 三层异常吞咽：PTZ 打标内层、帧写缓冲内层、方法级兜底，均不阻断训练步。

创建时间：2026-11-19
依赖：config_router.load_yaml_config、torch、numpy、torch.nn.functional、
      camera_eye.CAMERA_EYE、camera_ptz_executor.ptz_moving_now
"""


import logging
_logger = logging.getLogger(__name__)
class CameraFrameP563Mixin:
    """P563/P871-4 摄像头帧门控与原始帧写缓冲；只读消费摄像头单例，无独立
    optimizer/backward（P145 合规）。"""

    def _p563_camera_frame_to_buffer(self, data_buffer):
        """摄像头帧门控、预处理、打标并写入共享缓冲；任何异常静默降级。"""
        # 方法级兜底（对应原 unified_train_step 外层 L347-348）
        try:
            if data_buffer is None:
                return

            # [P563 禁假红线 L6] 虚拟模式门控日志节流间隔：累计跳过 N 次打一条；
            # 配置解耦（P363）：读 unified_training.data_pipeline.vision 段，
            # 缺失/异常降级默认 10（与原模块常量 _P563_VIRTUAL_SKIP_LOG_EVERY
            # 阈值一致；主文件 L21 常量保留供 P563 视觉训练跳过分支消费）。
            _log_every = 10
            try:
                from common.L3_0_base.config.config_router import (
                    load_yaml_config)
                _ucfg = (load_yaml_config(
                    "unified_training", required=False) or {})
                _log_every = int(_ucfg.get("data_pipeline", {}).get(
                    "vision", {}).get(
                        "camera_virtual_skip_log_every", 10))
            except Exception:
                _log_every = 10

            from common.L4_0_engines.vision.sources.camera_eye import (
                CAMERA_EYE)

            if CAMERA_EYE is not None and getattr(
                    CAMERA_EYE, '_running', False):
                # [P871-4 属性对齐] 视觉编码器属性名统一 self.vision_encoder（与
                # P563 视觉训练步一致）；旧 _vision_encoder 在训练引擎侧恒 None
                # → 真实帧链从未写入 buffer。
                # [P563 禁假红线 L6 / R8-B2 修订] 虚拟模式门控改 source 白名单：
                # 历史假设"_frame_buffer 内全为虚拟/订阅合成帧"在 R8-B 后过时——
                # RTSP 真实帧经 camera/rgb 订阅写入缓冲（source=rtsp_*）。
                # 虚拟模式仅放行 rtsp_* 网络摄像头真实帧；其余（本地合成/伪源）
                # 仍 fail-closed：禁止冒充真实摄像头帧写入 buffer（_virtual_mode
                # 缺失时按虚拟处理，白名单外一律跳过）。
                _buf_src = str(getattr(
                    CAMERA_EYE, '_frame_source', '') or '')
                if getattr(CAMERA_EYE, '_virtual_mode', True) \
                        and not _buf_src.startswith('rtsp_'):
                    self._p563_camera_virtual_skip = getattr(
                        self, '_p563_camera_virtual_skip', 0) + 1
                    if self._p563_camera_virtual_skip % _log_every == 0:
                        self._logger.info(
                            "[P563] 摄像头拉取跳过: 虚拟模式（累计跳过=%d, buf_src=%s）",
                            self._p563_camera_virtual_skip,
                            _buf_src or "(无帧)")
                    raw_frame = None
                else:
                    raw_frame = getattr(CAMERA_EYE, '_frame_buffer', None)

                if raw_frame is not None and hasattr(
                        raw_frame, 'shape') and raw_frame.size > 0:
                    # [P871-4] 只写原始帧（images/image_flat），不编码
                    # visual_features——0 框/异常帧编码可能产 NaN 特征入 buffer
                    # （禁假红线），原始帧 + P563 已训路径更诚实。
                    try:
                        import time
                        import torch
                        import numpy as np
                        import torch.nn.functional as _F_p871
                        _frame_t = torch.from_numpy(
                            np.asarray(raw_frame, dtype=np.float32))
                        if _frame_t.dim() == 3 and \
                                _frame_t.shape[-1] in (1, 3):
                            _frame_t = _frame_t.permute(2, 0, 1)
                        if _frame_t.dim() == 3 and \
                                _frame_t.shape[0] in (1, 3):
                            _frame_t = _frame_t / 255.0 if float(
                                _frame_t.max()) > 1.0 else _frame_t
                            _frame_t = _F_p871.interpolate(
                                _frame_t.unsqueeze(0), size=(64, 64),
                                mode="bilinear",
                                align_corners=False).squeeze(0)
                            # [R8-B2] 打标：rotating（云台转动窗口）/frame_age_s
                            # （摄像头帧实测年龄）——下游可按 source/rotating
                            # 过滤批次，区分稳定观测帧与转动帧（可观测性）。
                            _rot_n = False
                            _age_n = None
                            try:
                                from common.L0_0_adapters.hardware.backend.\
                                    variants.camera_ptz_executor import (
                                        ptz_moving_now)
                                _rot_n = bool(ptz_moving_now())
                                _ts_n = float(getattr(
                                    CAMERA_EYE, '_frame_ts', 0.0) or 0.0)
                                if _ts_n > 0:
                                    _age_n = round(
                                        time.time() - _ts_n, 2)
                            except Exception as e:
                                _logger.debug("_p563_camera_frame_to_buffer 操作失败: %s", e)  # L8 降级：打标缺失不影响写缓冲
                            data_buffer.add({
                                'images': _frame_t,
                                'image_flat': _frame_t.reshape(1, -1),
                                'source': 'camera',
                                'provenance': 'real_external',
                                'real': True,
                                'rotating': _rot_n,
                                'frame_age_s': _age_n,
                            })
                    except Exception as e:
                        _logger.debug("_p563_camera_frame_to_buffer 操作失败: %s", e)  # L8 降级，不影响训练
        except Exception as e:
            _logger.debug("_p563_camera_frame_to_buffer 操作失败: %s", e)  # L8 降级，不影响训练
