# -*- coding: utf-8 -*-
"""[P1038/P168] P879-14 图文对齐取数 Mixin（从 training_step_mixin 抽取，≤500 行）。

职责：
- `_p879_14_next_corpus_vec`：加载 P873 真实语料 txt，按游标弱配对取一条，
  确定性字袋向量 [1,buckets]，无文件/异常返回 None（禁 randn 伪造文本特征）；
- `_p879_14_grab_real_frame`：图文对齐独立取帧，优先真实摄像头缓冲，次 P761
  后台预编码槽，再 capture_screen() 兜底，规整 (3,64,64) 归一化张量，异常返回 None。

依赖：
- 游标状态 self._p879_14_corpus_cursor 经 getattr 兼容读写；
- 日志沿用 self._logger；所有第三方/标准库均方法内局部 import；
- 不引用主文件模块级函数/类；不持有模型权重、不构成独立训练器/优化器。

创建时间：2026-11-18（P1038 规则 G 超长治理 P0 第六片抽取；纯结构搬迁，未改逻辑/签名/常量）。
"""


import logging
_logger = logging.getLogger(__name__)
class AlignFetchP879Mixin:
    """P879-14 图文对齐取数：真实语料字袋向量 + 真实屏幕/摄像头帧。"""
    def _p879_14_next_corpus_vec(self, buckets: int = 128):
        """[P879-14] 加载 P873 真实语料 txt（data/datasets/apple/processed/text），
        按游标弱配对取一条，确定性字袋向量 [1,buckets]；无文件/异常返回 None
        （禁 randn 伪造文本特征）。"""
        try:
            import os as _os_c
            import glob as _glob_c
            import numpy as _np_c
            import torch as _torch_c
            from common.L5_0_core.path_canon import path_canon
            d = path_canon.canonicalize("data/datasets/apple/processed/text")
            files = sorted(_glob_c.glob(_os_c.path.join(d, "*.txt")))
            if not files:
                return None
            cur = int(getattr(self, "_p879_14_corpus_cursor", 0)) % len(files)
            self._p879_14_corpus_cursor = cur + 1
            with open(files[cur], "r", encoding="utf-8") as _f:
                text = _f.read().strip()
            v = _np_c.zeros(buckets, dtype=_np_c.float32)
            for ch in text:
                v[ord(ch) % buckets] += 1.0
            n = v.sum()
            if n > 0:
                v = v / n
            return _torch_c.from_numpy(v).unsqueeze(0)
        except Exception:
            return None

    def _p879_14_grab_real_frame(self):
        """[P879-14] 图文对齐独立取帧（与 P563 方案A 视觉分支解耦，不依赖其变量/时机）。

        优先 P761 后台预编码槽（真实桌面截图，(1,3,64,64)）；槽过期/缺失时同步
        capture_screen() 兜底（真实截屏，非合成）。统一规整为 (3,64,64) float32 CHW
        归一化张量；任何异常返回 None（诚实降级，不 randn 造假帧）。
        """
        try:
            import numpy as _np_f
            import torch as _torch_f
            # [方案A 2026-11-16] 总开关门控：enabled=false 直接返回 None，
            # 不再走 P761 槽/capture_screen 任何屏幕捕获（fail-closed）。
            try:
                from common.L1_0_definitions.constants.path_constants import (
                    config_get as _sys_cfg_a)
                if not bool((_sys_cfg_a(
                        'perception', 'p563_vision_real_source', default={}) or {}
                        ).get('enabled', True)):
                    return None
            except Exception as e:
                _logger.debug("_p879_14_grab_real_frame 操作失败: %s", e)
            # [R8-B 2026-10-27] 优先真实摄像头缓冲（与 P563 同源开关）：RTSP 帧持续推入
            # CAMERA_EYE._frame_buffer，配置 perception.p563_vision_real_source.prefer_camera_buffer
            # =true 后图文对齐也吃真实摄像头帧，而非桌面截图。
            try:
                from common.L4_0_engines.vision.sources.camera_eye import (
                    CAMERA_EYE)
                from common.L1_0_definitions.constants.path_constants import (
                    config_get as _sys_cfg_f)
                _vs_cfg_f = _sys_cfg_f(
                    'perception', 'p563_vision_real_source', default={}) or {}
                if _vs_cfg_f.get('prefer_camera_buffer'):
                    import time as _time_f
                    _cam_ts_f = float(getattr(CAMERA_EYE, '_frame_ts', 0.0) or 0.0)
                    # [R8-B2] 图文对齐同源新鲜度闸（与 P563 视觉步一致，沿用 P761 5s 惯例；
                    # 无元数据帧按不新鲜处理——写侧同锁记录 ts/source 后恒有元数据）
                    _cam_max_age_f = float(
                        _vs_cfg_f.get('camera_frame_max_age_s', 5.0))
                    _frame_f = getattr(CAMERA_EYE, "_frame_buffer", None)
                    if _frame_f is not None and hasattr(_frame_f, 'shape') \
                            and _frame_f.size > 0 \
                            and (_cam_ts_f <= 0 or _time_f.time() - _cam_ts_f <= _cam_max_age_f):
                        _tf = _torch_f.from_numpy(
                            _np_f.asarray(_frame_f, dtype=_np_f.float32))
                        if _tf.dim() == 3 and _tf.shape[-1] in (1, 3):
                            _tf = _tf.permute(2, 0, 1)
                        if _tf.dim() == 3 and _tf.shape[0] in (1, 3):
                            _tf = _tf / 255.0 if float(_tf.max()) > 1.0 else _tf
                            import torch.nn.functional as _F_f
                            _tf = _F_f.interpolate(
                                _tf.unsqueeze(0), size=(64, 64),
                                mode="bilinear", align_corners=False).squeeze(0)
                            return _tf.contiguous()
            except Exception as _ecb:
                self._logger.debug("[P879-14] 摄像头缓冲取帧失败: %s",
                                   str(_ecb)[:80])
            # ① P761 预编码槽（后台 2s 预取，新鲜度 5s）
            try:
                from common.L4_0_engines.vision.sources.camera_eye import (
                    CAMERA_EYE)
                _slot = CAMERA_EYE.get_p761_precook(max_age_s=5.0)
                if _slot is not None:
                    _raw = _slot.get("images")
                    if hasattr(_raw, "detach"):
                        _arr = _raw.detach().cpu().numpy()
                    else:
                        _arr = _np_f.asarray(_raw, dtype=_np_f.float32)
                    if _arr.ndim == 4:
                        _arr = _arr[0]
                    if _arr.ndim == 3 and _arr.shape[0] in (1, 3):
                        if _arr.shape[0] == 1:
                            _arr = _np_f.repeat(_arr, 3, axis=0)
                        return _torch_f.from_numpy(
                            _np_f.ascontiguousarray(_arr, dtype=_np_f.float32))
            except Exception as _e761f:
                self._logger.debug("[P879-14] P761 槽独立取帧失败: %s",
                                   str(_e761f)[:80])
            # ② capture_screen() 同步兜底（真实桌面截屏）
            try:
                from common.L2_0_tools.vision.io import capture_screen
                from PIL import Image as _PIL_f
                _frame = capture_screen()
                if _frame is not None:
                    _pil = _PIL_f.fromarray(_frame).convert("RGB").resize((64, 64))
                    _a = _np_f.asarray(_pil, dtype=_np_f.float32) / 255.0
                    _a = _np_f.transpose(_a, (2, 0, 1))
                    return _torch_f.from_numpy(
                        _np_f.ascontiguousarray(_a, dtype=_np_f.float32))
            except Exception as _ecf:
                self._logger.debug("[P879-14] capture_screen 兜底取帧失败: %s",
                                   str(_ecf)[:80])
        except Exception:
            return None
        return None
