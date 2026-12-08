# -*- coding: utf-8 -*-
"""
TrainingStepMixin - WholeBrainSystem training step Mixin

[P168] Extracted from whole_brain_system.py to control main class file size.
Contains unified_train_step and write_to_data_buffer.

Created: 2026-09-22
"""

from __future__ import annotations

import logging
import math
import os
import threading
from typing import Any, Dict

_logger = logging.getLogger(__name__)


# [P563 禁假红线 L6] 虚拟模式门控日志节流阈值：累计跳过 N 次打一条
_P563_VIRTUAL_SKIP_LOG_EVERY = 10


class EventPairBuffer:
    """[P-align-buffer] 按 event_id 配对视觉/文本特征，攒够 min_batch 才输出同 batch。
    默认关闭（align_pair_buffer_enabled=false），仅在有真实同事件配对时启用。"""

    def __init__(self, min_batch: int = 4):
        self.min_batch = int(min_batch)
        self._vis: dict = {}
        self._txt: dict = {}

    def push_vision(self, event_id: str, feat):
        self._vis[event_id] = feat

    def push_text(self, event_id: str, feat):
        self._txt[event_id] = feat

    def drain(self):
        """返回 (vis_tensor, txt_tensor, event_ids) 或 None（不足 min_batch）。"""
        import torch

        common = sorted(set(self._vis) & set(self._txt))
        if len(common) < self.min_batch:
            return None
        vis = torch.stack([self._vis[e] for e in common])
        txt = torch.stack([self._txt[e] for e in common])
        for e in common:
            self._vis.pop(e, None)
            self._txt.pop(e, None)
        return vis, txt, common


def _load_align_pair_config():
    """读配对缓冲配置，缺省安全关闭。"""
    try:
        from common.L3_0_base.config.config_router import load_yaml_config

        ucfg = load_yaml_config("unified_training") or {}
        return {
            "enabled": bool(ucfg.get("align_pair_buffer_enabled", False)),
            "min_batch": int(ucfg.get("align_pair_min_batch", 4)),
        }
    except Exception:
        return {"enabled": False, "min_batch": 4}


from common.L5_1_system.training_step_p690_mixin import TrainingStepP690Mixin  # noqa: E402
from common.L5_1_system.fault_inject_p699_mixin import FaultInjectP699Mixin  # noqa: E402
from common.L5_1_system.scheduler_hooks_p595_mixin import SchedulerHooksP595Mixin  # noqa: E402
from common.L5_1_system.amp_context_p748_mixin import AmpContextP748Mixin  # noqa: E402
from common.L5_1_system.data_buffer_p362_mixin import DataBufferP362Mixin  # noqa: E402
from common.L5_1_system.optimizer_build_p711_mixin import OptimizerBuildP711Mixin  # noqa: E402
from common.L5_1_system.live_vision_p563_mixin import LiveVisionP563Mixin  # noqa: E402
from common.L5_1_system.align_fetch_p879_mixin import AlignFetchP879Mixin  # noqa: E402
from common.L5_1_system.align_tick_p879_mixin import AlignTickP879Mixin  # noqa: E402
from common.L5_1_system.matrix_core_p774_mixin import MatrixCoreP774Mixin  # noqa: E402
from common.L5_1_system.generation_commit_p879_mixin import GenerationCommitP879Mixin  # noqa: E402
from common.L5_1_system.host_memory_gate_p866_mixin import HostMemoryGateP866Mixin  # noqa: E402
from common.L5_1_system.data_sample_p362_mixin import DataSampleP362Mixin  # noqa: E402
from common.L5_1_system.text_stream_p947_mixin import TextStreamP947Mixin  # noqa: E402
from common.L5_1_system.camera_frame_p563_mixin import CameraFrameP563Mixin  # noqa: E402
from common.L5_1_system.pinyin_source_p940_mixin import PinyinSourceP940Mixin  # noqa: E402
from common.L5_1_system.neural_activity_p449_mixin import NeuralActivityP449Mixin  # noqa: E402
from common.L5_1_system.buffer_writeback_p363_mixin import BufferWritebackP363Mixin  # noqa: E402
from common.L5_1_system.persist_hook_p439_mixin import PersistHookP439Mixin  # noqa: E402
from common.L5_1_system.weight_safety_p793_mixin import WeightSafetyP793Mixin  # noqa: E402
from common.L5_1_system.concept_prefix_state_p1038_mixin import ConceptPrefixStateP1038Mixin  # noqa: E402
from common.L5_1_system.verified_label_bridge_p72_mixin import VerifiedLabelBridgeP72Mixin  # noqa: E402


class TrainingStepMixin(
    TrainingStepP690Mixin,
    FaultInjectP699Mixin,
    SchedulerHooksP595Mixin,
    AmpContextP748Mixin,
    DataBufferP362Mixin,
    OptimizerBuildP711Mixin,
    LiveVisionP563Mixin,
    AlignFetchP879Mixin,
    AlignTickP879Mixin,
    MatrixCoreP774Mixin,
    GenerationCommitP879Mixin,
    HostMemoryGateP866Mixin,
    DataSampleP362Mixin,
    TextStreamP947Mixin,
    CameraFrameP563Mixin,
    PinyinSourceP940Mixin,
    NeuralActivityP449Mixin,
    BufferWritebackP363Mixin,
    PersistHookP439Mixin,
    WeightSafetyP793Mixin,
    ConceptPrefixStateP1038Mixin,
    VerifiedLabelBridgeP72Mixin,
):
    """[P168] Training step Mixin"""

    def _init_joint_loss(self):
        """[P394] 初始化多模态联合损失（如果还没初始化）"""
        if not hasattr(self, "_joint_loss") or self._joint_loss is None:
            try:
                from common.L4_0_engines.training.multimodal_joint_loss import create_joint_loss

                self._joint_loss = create_joint_loss()
                _logger.info("[P394] 多模态联合损失模块已初始化 ✅")
            except Exception as e:
                _logger.warning("[P394] 联合损失模块初始化失败: %s", str(e)[:100])
                self._joint_loss = None

    def _init_cognitive_loop(self):
        """[P399] 初始化认知闭环（如果还没初始化）"""
        if not hasattr(self, "_cognitive_loop") or self._cognitive_loop is None:
            try:
                # 从配置文件加载认知闭环
                from common.L3_0_base.config.config_router import load_yaml_config

                cfg = load_yaml_config("cognitive_loop_v9")
                self._cognitive_loop = cfg.get("cognitive_loop", {})
                self._cognitive_loop_steps = self._cognitive_loop.get("steps", [])
                _logger.info("[P399] 认知闭环已初始化 ✅ 共 %d 步", len(self._cognitive_loop_steps))
            except Exception as e:
                _logger.warning("[P399] 认知闭环初始化失败: %s", str(e)[:100])
                self._cognitive_loop = None
                self._cognitive_loop_steps = []

    def unified_train_step(self, config=None, no_camera=False, no_mic=False, device="auto"):
        """[P299] 统一训练步 - WholeBrainSystem 直接执行（已合并，不再委托 main.py）

        [P359] 入口统一完成：TiandaoSystem = WholeBrainSystem，
        不再需要从 main.py 委托，直接在当前实例上执行训练步。

        [P361] 实际训练逻辑：遍历 trainable_components，调用 train_component_step
        """
        import time as _t0

        try:
            self._logger.warning("[P629] unified_train_step 已进入 ts=%d device=%s" % (_t0.time(), device))
        except Exception as e:
            _logger.warning("unified_train_step 操作失败: %s", e)
        _step_t0 = _t0.time()  # [P720] 步耗时基线，用于归位三连代价测量
        # [P726] 内存回收配置（每步只读一次，配置驱动 P363；缺失/异常降级为不回收）
        try:
            from common.L3_0_base.config.config_router import load_yaml_config

            _mr_cfg = (load_yaml_config("unified_training") or {}).get("memory_reclaim") or {}
        except Exception:
            _mr_cfg = {}
        # [P866-P4] 宿主内存保护门已阶段化为 _p866_host_memory_gate（P1038 第一片）：
        # 返回 None 放行，返回跳过 dict 则直接返回，行为等价。
        _gate_p4 = self._p866_host_memory_gate()
        if _gate_p4 is not None:
            return _gate_p4

        # [P1-5] 配置驱动链路选择：train_route=orchestrator 时，经常驻协调器
        # coordinator._train_step() 走 coordinator→orchestrator 真训练链（真实帧进
        # 可学习损失，统一 backward/step）；默认 legacy 回退旧引擎路径（零回归）。
        # 协调器未在岗/异常 → 记日志回落 legacy，不阻断训练步。
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _feat_cfg = load_yaml_config(
                "services_training_features_training_features", required=False) or {}
            _route = str((_feat_cfg.get("general", {}) or {}).get("train_route", "legacy")).lower()
        except Exception:
            _route = "legacy"
        if _route == "orchestrator":
            _coord = getattr(self, "_serve_train_coordinator", None)
            if _coord is not None and hasattr(_coord, "_train_step"):
                try:
                    _res = _coord._train_step()
                    if isinstance(_res, dict):
                        return _res
                except Exception as _re:
                    self._logger.warning(
                        "[P1-5] 协调器编排器链路一步失败，回落 legacy: %s", str(_re)[:160])
            else:
                self._logger.warning(
                    "[P1-5] train_route=orchestrator 但协调器未在岗，回落 legacy")

        # 直接用当前实例执行训练步（不再委托 main.py）
        delegate = self
        if device != "auto":
            delegate.device = device

        try:
            import torch

            # 获取训练引擎
            engine = getattr(self, "_training_engine", None)
            if engine is None:
                # 尝试从 orchestrator 获取
                orchestrator = getattr(self, "_orchestrator", None)
                if orchestrator is not None:
                    engine = getattr(orchestrator, "training_engine", None)

            if engine is None:
                try:
                    from whole_brain.training import get_whole_brain_trainer

                    engine = get_whole_brain_trainer()
                    if getattr(self, "_device_resolver", None) is not None:
                        engine._device_resolver = self._device_resolver
                        self._logger.info("[P365] 设备解析器已传递给训练引擎")
                    self._training_engine = engine
                    self._logger.info("[P361] 训练引擎已懒加载创建")
                    # [P390] 初始化标准语言层 + 第三方预训练权重
                    try:
                        engine._init_standard_language_from_config({})
                    except Exception as _e:
                        self._logger.warning("[P390] 标准语言层初始化失败: %s", str(_e)[:100])

                    # [P543 包2 AP1 收口] 删除 load_trainable_components_from_config("unified_training")
                    # 调用。理由：(1) 该方法读源A 73条(enabled 30)，与生产唯一生效路径 AP3
                    # （unified_bridge/auto_trainable_adapter.scan_assembler_components 扫运行时
                    # _regions=76）双源分裂；(2) 生产 P631 prewarm 下本方法从不执行（:992-993
                    # 自述），此调用是死分支；(3) 装配真源已由 unified_bridge 闸门对账取代。
                    # 方法本体保留在 whole_brain_component_mixin.py（不在本线可写范围），仅摘除调用点。

                    # 本方法末），懒加载路径此前漏初始化 → _na_enabled=False 采集空）
                    try:
                        if hasattr(engine, "_init_neural_activity"):
                            engine._init_neural_activity()
                            self._logger.info(
                                "[P449] 神经活动采集初始化: enabled=%s", getattr(engine, "_na_enabled", False)
                            )
                    except Exception as _e:
                        self._logger.warning("[P449] 神经活动采集初始化失败: %s", str(_e)[:100])

                    # [P711] 注册+build 已提取为 _p711_build_unified_optimizer（懒加载与兜底共用）
                except Exception as e:
                    self._logger.warning("[P361] 训练引擎懒加载失败: %s", str(e)[:150])
                    return {
                        "trained_components": 0,
                        "total_loss": 0.0,
                        "step": getattr(self, "_current_step", 0),
                        "status": "engine_create_failed",
                    }

            # [P879-14] 装配点已迁移至 P563 tick 域（_p879_14_tick_assemble）：
            # 生产实证 unified_train_step 在 P631 prewarm 下从不执行，此处不再调用。
            # [P563 方案A] live 视觉编码器接入统一训练图（先于统一优化器构建：
            # fresh build 由 _p711 遍历注册参数组；续训路径本方法内 add_param_group 补挂）。
            self._p563_assemble_live_vision(engine)

            # [P711] 兜底构建：engine 已存在时懒加载分支被跳过→_optimizer_groups 恒空→optimizer=None（P710 根因）
            if getattr(engine, "optimizer", None) is None:
                self._p711_build_unified_optimizer(engine)

            # 获取可训练组件列表
            trainable_comps = getattr(engine, "_trainable_components", {})
            self._p690_merge_sidecar(trainable_comps)
            if not trainable_comps:
                return {
                    "trained_components": 0,
                    "total_loss": 0.0,
                    "step": getattr(self, "_current_step", 0),
                    "status": "no_components",
                }

            # [P908] 步数续记（原因层修复，非补丁）：WholeBrainSystem._current_step
            # 此前无任何启动期初始化/持久化读取，每次进程重启都从 0 起跳，
            # 导致 _commit_real_path_generation 的 _step_1=global_step+1 随之归零
            # （实锤：gen_24 total_step=800 @2026-11-09T23:47，gen_25 total_step=100
            # @2026-11-11T06:47——重启后又从 0 跑到 100 才提交）。
            # 修复：首次进入 unified_train_step（self._current_step 未设置）时，
            # 扫描 gen_*_full/manifest.json 取 total_step 最大值作为续记起点。
            # 保守口径：只取 max，不把 gen_25 的 100 与 gen_24 的 800 相加——
            # gen_25 那 100 步是归零后跑的，其计数在续记后丢弃（不虚构步数）。
            # 硬约束：不写死 800；不用 mtime/目录名字典序判上一代（读 manifest 字段）；
            # manifest 全不可读降级 0 + warning；整体独立 try/except 不阻断训练步。
            if not hasattr(self, "_current_step"):
                try:
                    import glob as _glob_p908, json as _json_p908, os as _os_p908
                    from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT as _PR_p908

                    # [P908] 必须用 PROJECT_ROOT 绝对路径拼 os.path.join，
                    # 不依赖 cwd / path_canon（后者返回相对路径，cwd 被 PathManager
                    # 改写后会扫到错误位置）。
                    _root_p908 = _os_p908.path.join(
                        str(_PR_p908), "data", "weights", "generations", "orchestrator_unified"
                    )
                    _max_step_p908 = 0
                    _scanned_p908 = 0
                    _src_gen_p908 = None
                    for _mf_p908 in _glob_p908.glob(_os_p908.path.join(_root_p908, "gen_*_full", "manifest.json")):
                        try:
                            with open(_mf_p908, "r", encoding="utf-8") as _f_p908:
                                _data_p908 = _json_p908.load(_f_p908)
                            _ts_p908 = int(_data_p908.get("total_step", 0) or 0)
                            if _ts_p908 > _max_step_p908:
                                _max_step_p908 = _ts_p908
                                _src_gen_p908 = _os_p908.path.basename(_os_p908.path.dirname(_mf_p908))
                            _scanned_p908 += 1
                        except Exception:
                            continue
                    self._current_step = _max_step_p908
                    if _max_step_p908 > 0 and _src_gen_p908:
                        self._logger.info(
                            "[P908] 步数续记: 起点=%d（来源 %s/manifest total_step，扫描 %d 代）",
                            _max_step_p908,
                            _src_gen_p908,
                            _scanned_p908,
                        )
                    else:
                        self._logger.warning(
                            "[P908] 步数续记: manifest 全不可读或无 total_step，降级起点=0（扫描 %d 代）", _scanned_p908
                        )
                except Exception as _e_p908:
                    self._current_step = 0
                    self._logger.warning("[P908] 步数续记异常，降级起点=0（不阻断训练步）: %s", str(_e_p908)[:150])

            # [P362] 从数据缓冲区取数据，不够就用合成数据回退
            global_step = getattr(self, "_current_step", 0)
            batch_size = 4

            # [P363] 提前 import create_synthetic_batch（避免局部变量引用错误）
            from common.L4_0_engines.training.whole_brain.whole_brain_data_buffer import (
                WholeBrainDataBuffer,
                create_synthetic_batch,
            )

            # [P362] 获取共享数据缓冲区（阶段化第三片，已抽至 DataSampleP362Mixin）
            data_buffer = self._p362_get_shared_data_buffer()

            # [P363] 尝试从硬件拉数据写入缓冲区（推理→训练数据流动）
            if data_buffer is not None:
                # [P1038 第五片] 摄像头帧门控/预处理/打标/写缓冲（P563/P871-4）
                self._p563_camera_frame_to_buffer(data_buffer)
                # [P947] 流式文本写缓冲（阶段化第四片，已抽至 TextStreamP947Mixin）
                self._p947_stream_text_to_buffer(data_buffer)
                # [P72/ss_fix2 阻塞1] verified 标签 train 子集写共享缓冲；holdout 不写入
                self._p72_verified_labels_to_buffer(data_buffer)

            # [P362] 缓冲区采样 + 合成回退（阶段化第二片，已抽至 DataSampleP362Mixin）
            batch = self._p362_sample_or_synthetic(data_buffer, batch_size, engine)
            # [P940] 拼音源主链注入（阶段化第六片，已抽至 PinyinSourceP940Mixin）
            self._p940_inject_pinyin(batch, batch_size)
            batch = self._p699_data_fault(batch)  # [P699] env 门控畸形注入

            # [P367] 尝试用真实传感器数据覆盖合成数据（每10步采集一次，中间用缓存）
            # 从配置读取是否启用真实传感器（默认关闭，摄像头很慢）
            _use_real = False
            try:
                from common.L3_0_base.config.config_router import load_yaml_config

                _cfg = load_yaml_config("unified_training")
                _use_real = bool(_cfg.get("use_real_sensors", False))
            except Exception as e:
                _logger.warning("unified_train_step 操作失败: %s", e)
            _real_interval = 10  # 每10步采集一次真实硬件数据（摄像头打开/关闭很慢）
            # [P406] 真实数据落档白名单：real_hardware=摄像头/麦克风流；
            #   physical=真实图片池(data/datasets/*/processed/images)或视频窗。
            #   此前只认 real_hardware → 无摄像头但有图片池时(本机即此情形)，
            #   assemble 返回 physical 却被丢弃，训练永远停在 randn 合成批，P406 缺口属实。
            _REAL_SOURCES = ("real_hardware", "physical", "desktop")
            _should_capture = _use_real and (global_step % _real_interval == 0)
            _cached_real = getattr(self, "_cached_real_batch", None)
            if _should_capture:  # [修复] 只在启用真实传感器时才采集，避免无硬件时返回错误维度batch
                try:
                    if hasattr(engine, "assemble_joint_batch"):
                        real_batch = engine.assemble_joint_batch(image_size=64)
                        _src = real_batch.get("_source", "unknown")
                        if _src in _REAL_SOURCES:
                            self._cached_real_batch = real_batch
                            self._logger.info("[P367] 真实数据已采集(step=%d), source=%s", global_step, _src)
                except Exception as _e:
                    self._logger.debug("[P367] 真实传感器采集失败: %s", str(_e)[:80])
            # 用缓存的真实数据覆盖合成数据
            _cached_real = getattr(self, "_cached_real_batch", None)
            if _cached_real is not None and _cached_real.get("_source") in _REAL_SOURCES:
                _key_map = {
                    "image_flat": "image_flat",
                    "input_ids": "text",  # [P708] perception 文本实键（vision回退：形状不符_encode_vision）
                    "touch_flat": "tactile",
                    "mel_spectrogram": "audio",
                    "state": "world_state",
                    "wifi_csi": "wifi_csi",  # [P512] 波段感知真实数据覆盖
                    # [P731] BP-1：amygdala 输入接通——装配器真实帧统计（visual_obs[:,64:192]）
                    #   覆盖合成 cognitive_input（B1 randn 噪声自循环），使 amygdala 吃到真实值
                    "cognitive_input": "cognitive_input",
                }
                _real_count = 0
                for _src_key, _dst_key in _key_map.items():
                    if _src_key in _cached_real and _cached_real[_src_key] is not None:
                        _val = _cached_real[_src_key]
                        if hasattr(_val, "shape") and _val is not None:
                            if not isinstance(_val, torch.Tensor):
                                import numpy as np

                                _val = torch.from_numpy(np.array(_val, dtype=np.float32))
                            _real_b = _val.shape[0]
                            if _real_b < batch_size:
                                _repeat = (batch_size + _real_b - 1) // _real_b
                                _val = _val.repeat(_repeat, *([1] * (_val.dim() - 1)))
                            _val = _val[:batch_size]
                            # [P406] 形状对齐：真实批的时间/特征维常与合成契约不同
                            #   (mel 40帧 vs 合成 audio 100帧；state 64维 vs world_state 128维；
                            #    touch 32维 vs tactile 64维)。若直接覆盖，按既有契约训练的组件
                            #    会因形状不符崩溃（audio_encoder 8000≠3200、mcgm 128≠64 已复现）。
                            #   目标形状取自 batch 中已存在的合成键（不硬编码维度，P363）：
                            #   尾维中心截断 → 右补零，使真实数据可被既有组件消费。
                            #   注意：保留原 dtype（input_ids 须为 long，否则 embedding 查表报错）。
                            _tgt = batch.get(_dst_key)
                            if torch.is_tensor(_tgt) and _tgt.dim() == _val.dim() and _tgt.shape[0] == _val.shape[0]:
                                _slices = [slice(None)]
                                for _d in range(1, _val.dim()):
                                    _cur_s, _tgt_s = _val.shape[_d], _tgt.shape[_d]
                                    if _cur_s > _tgt_s:
                                        _st = (_cur_s - _tgt_s) // 2
                                        _slices.append(slice(_st, _st + _tgt_s))
                                    else:
                                        _slices.append(slice(None))
                                _val = _val[tuple(_slices)]
                                _pads = []
                                for _d in range(_val.dim() - 1, 0, -1):
                                    _pads += [0, max(0, _tgt.shape[_d] - _val.shape[_d])]
                                if any(_pads):
                                    import torch.nn.functional as _F

                                    _val = _F.pad(_val, _pads)
                            batch[_dst_key] = _val
                            if _dst_key == "text":
                                # [P732] 操作文本桥标记：key_map 覆盖的 text=装配器真实操作文本
                                #   （RTD source="operation"→assembler input_ids），供文本桥识别
                                batch["_op_text"] = True
                            _real_count += 1
                if _real_count > 0 and global_step % _real_interval == 0:
                    self._logger.info("[P367] 真实硬件数据已接入训练: %d 个模态", _real_count)

            # [P726] 屏幕源接入（收口修正）：PIL 主进程低频采集 → batch["images"]（图像键），
            # 不覆盖 batch["vision"]（P715 契约：vision=视觉编码特征 (B,128)，特征消费者+推理链
            # 预测头依赖；原始帧冒充特征会破坏 sensory/shared_vision_backbone 等消费者）。
            # 图像消费者（multimodal_engine._encode_vision 等）读 images；屏幕帧归一化为
            # (B,3,64,64) float32（图像契约 (B,3,H,W)，P646 范式）。
            # 采集间隔配置化：unified_training.yaml screen_capture_interval_steps（默认 10 步低频）。
            try:
                _screen_interval = int(_cfg.get("screen_capture_interval_steps", 10))
                # [taskC] 数据集真实像素帧（_source=dataset_real，batch["images"] 已由
                # dataset_train.vision_images 装入）直接进入既有 P731 编码链，不被屏幕
                # 采集间隔门控拦截；无预设真实帧时维持原离屏/预编码/屏幕采集路径。
                _preset_img = batch.get("images")
                _preset_real = _preset_img is not None and batch.get("_source") == "dataset_real"
                if (_use_real and (global_step % _screen_interval == 0)) or _preset_real:
                    # [P733] 通道分流：离屏 Hub 有活动工作区 → 离屏帧（images_source=
                    #   "offscreen"，数字人专属电脑）；否则主桌面帧（"main"，P726 原路径）。
                    _batch_img = None
                    _img_source = "main"
                    _p761_feat = None  # [P761] 预编码槽特征（None=走同步编码路径）
                    if _preset_real:
                        _batch_img = _preset_img
                        _img_source = batch.get("images_source") or "dataset_real"
                    try:
                        from common.L4_0_engines.vision.visual.virtual_screen.offscreen_workspace import (
                            get_offscreen_hub,
                        )

                        _hub = get_offscreen_hub()
                        if _hub.has_active():
                            _batch_img = _hub.capture_active_batch(out_size=64)
                            _img_source = "offscreen"
                    except Exception as _e733:
                        self._logger.debug("[P733] 离屏帧获取失败: %s", str(_e733)[:80])
                    if _batch_img is None:
                        # [P761] 优先读 CameraEye 后台预编码槽（省同步 capture_screen+PIL+encode_vision）
                        _p761_feat = None
                        try:
                            from common.L4_0_engines.vision.sources.camera_eye import CAMERA_EYE

                            _precook = CAMERA_EYE.get_p761_precook(max_age_s=5.0)
                            if _precook is not None:
                                _batch_img = _precook["images"]
                                _img_source = _precook.get("source", "main_precooked")
                                _p761_feat = _precook["feat"]
                                self._logger.info(
                                    "[P761] 训练步读预编码槽(step=%d, source=%s, age=%.1fs)",
                                    global_step,
                                    _img_source,
                                    time.time() - _precook["ts"],
                                )
                        except Exception as _e761:
                            self._logger.debug("[P761] 预编码槽读取失败: %s", str(_e761)[:80])
                    if _batch_img is None:
                        from common.L2_0_tools.vision.io import capture_screen
                        from PIL import Image
                        import numpy as _np

                        _frame = capture_screen()
                        if _frame is not None:
                            _pil = Image.fromarray(_frame).convert("RGB").resize((64, 64))
                            _arr = _np.asarray(_pil, dtype=_np.float32) / 255.0
                            _batch_img = _np.transpose(_arr, (2, 0, 1))[None]  # (1,3,64,64)
                        _img_source = "main"
                    if _batch_img is not None:
                        batch["images"] = _batch_img
                        batch["images_source"] = _img_source  # [P733] 来源标签（main|offscreen）
                        batch["_source"] = "desktop"
                        # [P743] 训练批次长期记忆注入（P740 设计三·3 消费端①——inbox_merge.enabled
                        #   且 consume.training_batch 时——读唯一事实源 long_term.json 注入 memory_entries 键）
                        try:
                            from common.L2_0_tools.config.config_router import load_yaml_config

                            _im_cfg = load_yaml_config("inbox_merge") or {}
                            if _im_cfg.get("enabled") and (_im_cfg.get("consume") or {}).get("training_batch", True):
                                from common.L5_2_services.memory.inbox_merge_service import get_inbox_merge_service

                                _lt = get_inbox_merge_service().get_long_term_entries()
                                if _lt:
                                    batch["memory_entries"] = _lt
                                    self._logger.info("[P743] 训练批次注入长期记忆 memory_entries=%d 条", len(_lt))
                        except Exception as _e742:
                            self._logger.debug("[P743] 长期记忆注入跳过: %s", str(_e742)[:100])
                        # [P746] 系统状态感知源（第四感知源：OS 内核→智能体内核→模型内核）——
                        #   OSAL 既有 scan（cpu/memory/storage/网络，P515 去 psutil）→
                        #   batch["os_state"] 条目列表，与屏幕帧/操作/网络文本并列进 P726 批次。
                        #   P743 memory_entries 同款模式（配置门控+interval 步数门控+异常降级
                        #   debug 日志——不破坏训练循环；训练侧零改动，仅附加批次键）。
                        try:
                            from common.L5_2_services.perception.os_state_service import get_os_state_service

                            _oss = get_os_state_service()
                            if _oss.enabled and (global_step % int(_oss.interval_steps) == 0):
                                _os_entry = _oss.collect_state()
                                if _os_entry:
                                    batch["os_state"] = _oss.get_recent_entries()
                                    self._logger.info(
                                        "[P746] 系统状态已接入批次(step=%d, entries=%d, cpu=%.1f%%)",
                                        global_step,
                                        len(batch["os_state"]),
                                        float(_os_entry.get("cpu_usage_percent", 0.0)),
                                    )
                        except Exception as _e746:
                            self._logger.debug("[P746] 系统状态采集跳过: %s", str(_e746)[:100])
                        self._logger.info(
                            "[P726] 屏幕帧已接入批次(step=%d, shape=%s, source=%s)",
                            global_step,
                            batch["images"].shape,
                            _img_source,
                        )
                        # [P731] BP-2：vision 编码路径——训练路径真实调用视觉编码（P730 断点 BP-2
                        #   接通：P726 真实帧 → UnifiedMultimodalEncoder.encode_vision → 128 维特征）。
                        #   visual_features=vision 键契约（P715 特征消费者）；cognitive_input=amygdala
                        #   输入（替换噪声自循环/装配器统计，帧步优先=真实帧编码）。
                        # [P761] 若预编码槽已提供 128 维特征（_p761_feat），直接复用，跳过同步 encode_vision。
                        try:
                            if _p761_feat is not None:
                                batch["visual_features"] = _p761_feat
                                batch["cognitive_input"] = _p761_feat  # [P731] amygdala 输入
                                self._logger.info(
                                    "[P731] 视觉编码复用预编码槽(step=%d, feat_norm=%.4f)",
                                    global_step,
                                    float(_p761_feat.norm().item()),
                                )
                            else:
                                _enc = getattr(self, "_p731_vision_encoder", None)
                                if _enc is None:
                                    from common.L4_1_models.integrations.unified_multimodal_encoder import (
                                        get_unified_encoder,
                                    )

                                    _enc = get_unified_encoder(latent_dim=128)
                                    self._p731_vision_encoder = _enc
                                _img = batch["images"][0]  # (3,64,64) float32
                                _img_hw = _np.transpose(_img, (1, 2, 0))  # (64,64,3)
                                _img_u8 = _np.clip(_img_hw * 255.0, 0, 255).astype(_np.uint8)
                                _feat = _enc.encode_vision(_img_u8)  # (128,)
                                _feat_t = torch.from_numpy(_feat).float().unsqueeze(0)  # (1,128)
                                batch["visual_features"] = _feat_t
                                batch["cognitive_input"] = _feat_t  # [P731] amygdala 输入=真实帧编码
                                self._logger.info(
                                    "[P731] 视觉编码已接入训练(step=%d, feat_norm=%.4f)",
                                    global_step,
                                    float(_feat_t.norm().item()),
                                )
                        except Exception as _e731:
                            self._logger.debug("[P731] 视觉编码失败: %s", str(_e731)[:80])
            except Exception as _e726:
                self._logger.debug("[P726] 屏幕采集失败: %s", str(_e726)[:80])

            # [P732] BP-3：文本认知桥——操作文本（RTD source="operation" → P367 key_map 真实文本
            # token，batch["_op_text"] 标记）→ UnifiedMultimodalEncoder.encode_semantic_trainable
            # （字符级 embedding 均值池化+投影，P146 复用现有编码器，P714 tensor 兼容）
            # → cognitive_input 文本段。帧步（P731 视觉编码优先）；非帧步文本优先
            # （替换装配器统计/回灌）；无真实文本回退 BP-1。
            # [P735] 文本桥升级：encode_semantic_trainable（字符级）→ encode_semantic_hidden
            # （语义级——LanguageUnderstandingHub Transformer hidden，语义泛化实证：
            # 无共同字近义对近 3.32<异义 4.05，字符级反远 1.64>1.40）。
            try:
                if batch.get("_op_text"):
                    _t_ids = batch.get("text")
                    if _t_ids is not None:
                        _enc_t = getattr(self, "_p731_vision_encoder", None)
                        if _enc_t is None:
                            from common.L4_1_models.integrations.unified_multimodal_encoder import get_unified_encoder

                            _enc_t = get_unified_encoder(latent_dim=128)
                            self._p731_vision_encoder = _enc_t
                        _txt_feat = _enc_t.encode_semantic_hidden(_t_ids).detach().float()  # (128,)  [P735] 语义级
                        _txt_t = _txt_feat.unsqueeze(0)  # (1,128)
                        if batch.get("_source") != "desktop":
                            # 非帧步：文本认知输入覆盖（amygdala 吃到文本模态）
                            batch["cognitive_input"] = _txt_t
                            self._logger.info(
                                "[P732] 文本认知桥已接入(step=%d, txt_norm=%.4f)",
                                global_step,
                                float(_txt_t.norm().item()),
                            )
                        else:
                            self._logger.debug("[P732] 帧步文本桥待命(step=%d)", global_step)
            except Exception as _e732:
                self._logger.debug("[P732] 文本桥失败: %s", str(_e732)[:80])

            # [P825] 语言输入兜底生产：生产 batch 恒无 input_ids/labels（P367 overlay 映射
            # input_ids→text 不回写 + data_buffer.sample() 键并集无 labels——P715 实锤），
            # 语言系组件（language_four_head/liquid_synapse）labels=None→CE loss=None→
            # 主 loss 降级 tensor(0.0) 无梯度 → P714 每步 backward 失败（7 小时持续实证）。
            # 修复：text 键原始文本 → hub.encode_text 真实 token 映射（语义 token，P770 同源），
            # 保底确定性随机 token（vocab=2048 与 hub 一致，input_ids 存在则 LM loss 语义成立）。
            # 置于 P715 补键段前 → labels/spk_seq 自动补全 → four_head/liquid_synapse 双受益。
            if batch.get("input_ids") is None:
                try:
                    import torch as _t825

                    _seq_len = 32
                    _txt = batch.get("text")
                    _hub = None
                    try:
                        from common.L4_1_models.transformer.variants.language_hub import (
                            LanguageUnderstandingHub as _LUH825,
                        )

                        if getattr(_LUH825, "_instance", None) is not None:
                            _hub = _LUH825._instance
                    except Exception:
                        _hub = None
                    if _hub is not None and hasattr(_hub, "encode_text"):
                        _ids825 = _hub.encode_text(
                            str(_txt) if _txt is not None else "天道系统全脑训练语言理解", max_len=_seq_len
                        )
                    else:
                        _ids825 = _t825.randint(0, 2048, (batch_size, _seq_len), dtype=_t825.long)
                    if not isinstance(_ids825, _t825.Tensor):
                        _ids825 = _t825.as_tensor(_ids825, dtype=_t825.long)
                    if _ids825.dim() == 1:
                        _ids825 = _ids825.unsqueeze(0)
                    if _ids825.shape[0] < batch_size:
                        _ids825 = _ids825.expand(batch_size, -1).contiguous()
                    batch["input_ids"] = _ids825[:batch_size].long()
                except Exception as _e825:
                    self._logger.debug("[P825] input_ids 兜底生产失败: %s", str(_e825)[:80])

            # [P715] 语言 labels + 3D 脉冲序列补键（置于 [P367] 覆盖之后 = batch 键最终定稿
            # 汇合点：labels 须与覆盖后的 input_ids 同 B 同源，否则 CE batch 维失配——
            # 二轮 boot 实证 "Expected input batch_size (315) to match target batch_size (63)"，
            # 根因即 [P367] 真实覆盖 input_ids 后旧 labels 未对齐）。
            # 根因实锤：常规训练 batch = data_buffer.sample()（P641 键并集，样本无 labels 键）
            # → language 系 labels=None → forward CE loss=None → 主 loss 降级 tensor(0.0)
            # 无梯度，仅 auxiliary gate_warmup 连到 2 个门控参数（grads=2/173 精确吻合）。
            # joint_batch_assembler 补键仅在 [P367] 采集分支生效且 key_map 无 labels → 无效。
            # ①labels：因果 LM 移位对齐（labels[:,t]=input_ids[:,t+1]，末位 -100 由 forward
            #   shift_logits[..., :-1] vs shift_labels[..., 1:] 丢弃）。
            try:
                _l_ids = batch.get("input_ids")
                if _l_ids is not None:
                    if not isinstance(_l_ids, torch.Tensor):
                        _l_ids = torch.tensor(_l_ids, dtype=torch.long)
                    _l_ids = _l_ids.long()
                    # [P716] 总以覆盖后的 input_ids 重生成 labels（不再仅 labels is None 时补）：
                    # 合成回退分支 create_synthetic_batch 自带 labels，而 [P367] 真实覆盖（本机
                    # use_real_sensors=true + physical 图片池档）将 input_ids 换成真实文本
                    # (B_real,T_real)——旧合成 labels 与之失配，长跑 boot 实证
                    # "Expected input batch_size (315) to match target batch_size (63)"
                    # （B_real=5×T=63 vs 合成 labels B=1×63）。LM 移位对齐语义不变。
                    batch["labels"] = torch.cat(
                        [
                            _l_ids[:, 1:],
                            torch.full((_l_ids.shape[0], 1), -100, dtype=_l_ids.dtype),
                        ],
                        dim=1,
                    )
            except Exception as _le715:
                self._logger.debug("[P715] labels 补键降级: %s", str(_le715)[:80])
            # ②spk_seq：3D 脉冲序列键（liquid_synapse in_f=32 消费 (B,T,32)）。
            #   根因：multi_source_inputs=brain_state 为 2D (1,5)（[P705] 注入），组件
            #   只接受 3D 序列 → 恒走跳过路径（grads=0/3）。由 input_ids 派生：窗口
            #   差分归一化脉冲 → reshape (B, T, 32)，真实 token 时序、可反传。
            try:
                _s_ids = batch.get("input_ids")
                if _s_ids is not None and batch.get("spk_seq") is None:
                    if not isinstance(_s_ids, torch.Tensor):
                        _s_ids = torch.tensor(_s_ids, dtype=torch.long)
                    _s_ids = _s_ids.long().float()
                    _sL = _s_ids.shape[1]
                    _spad = (-_sL) % 32
                    if _spad:
                        _s_ids = torch.cat([_s_ids, torch.zeros(_s_ids.shape[0], _spad)], dim=1)
                    _sd = torch.diff(_s_ids, dim=1)  # (B, L-1)
                    _sd = torch.cat([torch.zeros(_sd.shape[0], 1), _sd], dim=1)  # (B, L)
                    batch["spk_seq"] = torch.clamp(_sd / 1000.0, -1.0, 1.0).reshape(_sd.shape[0], -1, 32)  # (B, T, 32)
            except Exception as _se715:
                self._logger.debug("[P715] spk_seq 补键降级: %s", str(_se715)[:80])

            # [P72/ss_fix2 阻塞1] verified 标签挂批（train 子集元信息；holdout 隔离在外）
            self._p72_attach_verified_labels(batch)

            # [P512 依赖链填充] wifi_csi encode → wifi_csi_latent(128) + csi_logvar
            #   multi_hypothesis 世界模型消费 128 维 latent；detach 防组件间共享计算图（P0-2）
            try:
                _wc = getattr(engine, "_trainable_components", {}).get("wifi_csi")
                _bx = batch.get("wifi_csi")
                if _wc is not None and _bx is not None and hasattr(_wc, "__call__"):
                    if not isinstance(_bx, torch.Tensor):
                        import numpy as _npb

                        _bx = torch.from_numpy(_npb.asarray(_bx, dtype=_npb.float32))
                    _bx = _bx.float()
                    if _bx.dim() == 1:
                        _bx = _bx.unsqueeze(0)
                    _enc = _wc(_bx)
                    # forward 返回 tuple (recon, mu, logvar, z)；兼容 dict（predict_hypotheses）
                    _mu = (
                        _enc.get("mu")
                        if isinstance(_enc, dict)
                        else (_enc[1] if isinstance(_enc, (tuple, list)) and len(_enc) >= 2 else None)
                    )
                    if _mu is not None:
                        batch["wifi_csi_latent"] = _mu.detach()
                        _lv = (
                            _enc.get("logvar")
                            if isinstance(_enc, dict)
                            else (_enc[2] if isinstance(_enc, (tuple, list)) and len(_enc) >= 3 else None)
                        )
                        if _lv is not None:
                            batch["csi_logvar"] = _lv.detach()
            except Exception as _wfe:  # noqa: BLE001 — L8 降级（合成批已兜底 wifi_csi_latent 键）
                self._logger.debug("[P512] wifi latent 填充降级: %s", str(_wfe)[:80])

            # [P392] 标准层知识蒸馏：先跑标准层 forward，提取 hidden states，注入 batch
            # 消费者 = [P481] 参数扩散（作为自研语言区语义向量源，diffuse_all 到认知/多模态/世界模型/视觉/听觉）。
            # 原始四头蒸馏目标（FourHeadLanguageModel）P174 已弃；standard_hidden_states 由 P481 接管消费，
            # 链路 = P392 提取 → P481 扩散，不再依赖已弃四头。
            _std_hidden = None
            if getattr(engine, "_use_standard_language", False) and engine._standard_language_model is not None:
                try:
                    std_model = engine._standard_language_model
                    std_model.eval()
                    with torch.no_grad():
                        # 用 batch 里的 input_ids 跑标准层
                        input_ids = batch.get("input_ids", None)
                        if input_ids is not None:
                            if not isinstance(input_ids, torch.Tensor):
                                input_ids = torch.tensor(input_ids, dtype=torch.long)
                            input_ids = input_ids.to(next(std_model.parameters()).device).clamp(
                                0, std_model.layers["embedding"].num_embeddings - 1
                            )  # [P652] clamp防embedding index越界

                            # forward 提取 hidden states
                            hidden = std_model.layers["embedding"](input_ids)
                            hidden = std_model._run_core_encoder(hidden)
                            if "output_norm" in std_model.layers:
                                hidden = std_model.layers["output_norm"](hidden)

                            # 加到 batch 里（detach，不参与梯度）
                            batch["standard_hidden_states"] = hidden.detach()
                            _std_hidden = hidden.shape
                except Exception as _e:
                    self._logger.warning("[P392] 标准层 hidden states 提取失败: %s", str(_e)[:120])

            # [P853] GGUF 多源流注入：真实 GGUF hidden states → batch["multi_semantic_streams"]
            # 消费者 = [P846/P847] diffuse_multi_stream（L1646 读 batch["multi_semantic_streams"]）。
            # 背景：P852 复查发现 diffuse_multi_stream 零命中——根因=训练 batch keys=['touch_flat',
            #   'source','input_ids'] 缺 multi_semantic_streams 键——GGUFWeightLoader 未把多源流
            #   送进训练 batch。本块补该链路。
            # kill switch = parameter_diffusion.multi_stream.enabled（与 P847 消费侧共用）。
            #   enabled=false → 不注入 → 消费侧降级单源 diffuse_all（生产行为零变化）。
            # 惰性加载 llama_cpp.Llama（首次注入才加载），embedding 计算一次后缓存到
            #   self._p853_cached_streams（张量极小 [1,~20,~1536]≈百 KB），随后 drop Llama 引用 +
            #   gc.collect 释放 C++ 上下文（避免常驻 ~2.3GB——P847 实测双源 RSS delta）。
            # 真实信号：P847 已实测可取 deepseek[1,21,1536]/qwen[1,20,896]。
            try:
                from common.L3_0_base.config.config_router import (
                    load_yaml_config as _p853_lc,
                )

                _p853_lmt = _p853_lc("language_model_tree") or {}
                _p853_ms = (_p853_lmt.get("parameter_diffusion", {}) or {}).get("multi_stream", {}) or {}
                _p853_ms_on = bool(_p853_ms.get("enabled", False))
                if _p853_ms_on and isinstance(batch, dict) and "multi_semantic_streams" not in batch:
                    _p853_streams = getattr(self, "_p853_cached_streams", None)
                    if not _p853_streams:
                        _p853_streams = {}
                        try:
                            import os as _os853
                            from llama_cpp import Llama as _Llama
                            from common.L5_0_core.path_canon import path_canon as _pc

                            _p853_prompt = "天道系统多模态全脑模型参数扩散机制验证，真实语义信号加载。"
                            for _sn, _sc in (_p853_ms.get("streams", {}) or {}).items():
                                # 从 models 列表按 family=brand + dim 匹配 weights_path
                                _wpath = None
                                for _mdef in _p853_lmt.get("models", []) or []:
                                    if _mdef.get("brand") == _sc.get("family") and int(
                                        _mdef.get("hidden_dim", -1)
                                    ) == int(_sc.get("dim", -2)):
                                        _wpath = _mdef.get("weights_path")
                                        break
                                if not _wpath:
                                    continue
                                _wabs = _pc.canonicalize(_wpath)
                                if not _os853.path.exists(_wabs):
                                    continue
                                _llm = _Llama(
                                    model_path=_wabs,
                                    n_ctx=64,
                                    embedding=True,
                                    n_threads=2,
                                    use_mmap=True,
                                    verbose=False,
                                )
                                try:
                                    _emb = _llm.create_embedding(_p853_prompt)
                                    _vecs = [
                                        torch.tensor(d["embedding"], dtype=torch.float32)
                                        for d in (_emb.get("data") or [])
                                    ]
                                    if _vecs:
                                        _t = torch.stack(_vecs, dim=0).unsqueeze(0)
                                        if torch.isfinite(_t).all():
                                            _p853_streams[_sn] = _t.detach().cpu()
                                finally:
                                    # 释放 C++ 上下文（embedding 已缓存为小张量）
                                    del _llm
                            import gc as _gc853

                            _gc853.collect()
                        except Exception as _e853:  # noqa: BLE001 — L8 降级
                            if not getattr(self, "_p853_inj_err_logged", False):
                                self._logger.info("[P853] 多源流注入失败(降级单源): %r", _e853)
                                self._p853_inj_err_logged = True
                        self._p853_cached_streams = _p853_streams
                    if _p853_streams:
                        batch["multi_semantic_streams"] = dict(_p853_streams)
                        if global_step < 4 and not getattr(self, "_p853_inj_logged", False):
                            self._logger.info(
                                "[P853] 多源流已注入 batch: keys=%s shapes=%s",
                                list(_p853_streams.keys()),
                                {k: tuple(v.shape) for k, v in _p853_streams.items()},
                            )
                            self._p853_inj_logged = True
            except Exception as _e853b:  # noqa: BLE001 — L8 降级
                self._logger.debug("[P853] 多源流注入块异常(降级单源): %s", str(_e853b)[:80])

            # [P437B-优化点3] 感知-行动闭环反馈通道：行动结果回流训练
            # 来源 = UtilitySignal.source_mean("action_outcome")（ActionLoopback 已记录）
            # 配置驱动（unified_training.yaml data_pipeline.action_feedback），L8 降级
            try:
                from common.L3_0_base.config.config_router import load_yaml_config

                _af_cfg = load_yaml_config("unified_training").get("data_pipeline", {}).get("action_feedback", {})
                if _af_cfg.get("enabled", True):
                    from common.L4_0_engines.cognitive.utility_signal import UtilitySignal

                    _act_val = UtilitySignal.get_instance().source_mean(_af_cfg.get("source", "action_outcome"))
                    if _act_val is None:
                        _act_val = float(_af_cfg.get("fallback_value", 0.5))
                    batch[_af_cfg.get("batch_key", "action_outcome")] = torch.full((batch_size, 1), float(_act_val))
            except Exception as _e:
                self._logger.debug("[P437B] 行动结果通道注入失败(L8): %s", str(_e)[:80])

            # [P767] I1: 三柱接回——batch producer 塞真实键 matrix_compact/vision_z/text_cls
            # 三柱（WholeBrainAE/TSN/LatentPrior）期望 batch 键 matrix_compact(256)/vision_z(64)/text_cls(512)，
            # 此前生产主循环无人生产这三键 → 三柱恒 torch.randn 自监督（旁路判定铁证2）。
            # 本段在组件训练循环前生产三键：配置化门控(p767.enabled)+键来源标记+失败回退 randn（失败安全保当前行为）。
            # P145 合规：仅生产 batch 键（mutate batch dict），不建独立 optimizer/trainer/backward。
            try:
                from common.L3_0_base.config.config_router import load_yaml_config as _p767_lc

                _p767_cfg = (_p767_lc("unified_training") or {}).get("p767", {}) or {}
                if _p767_cfg.get("enabled", True):
                    _p767_sources: Dict[str, str] = {}

                    # ── matrix_compact (256D): CognitiveMatrixCore._get_compact_state() ──
                    if "matrix_compact" not in batch or batch.get("matrix_compact") is None:
                        try:
                            # [P774] 统一解析 live core（原 P767 内联两跳查找结构性 miss——
                            #   core 不在 _trainable_components 且挂 brain_soul._core 非四属性名）
                            _mc_core = self._p774_resolve_matrix_core(engine)
                            if _mc_core is not None:
                                with torch.no_grad():
                                    _mc = _mc_core._get_compact_state().detach().float()
                                if _mc.dim() == 1:
                                    _mc = _mc.unsqueeze(0)
                                if _mc.shape[0] < batch_size:
                                    _mc = _mc.expand(batch_size, -1).contiguous()
                                batch["matrix_compact"] = _mc[:batch_size]
                                _p767_sources["matrix_compact"] = "real"
                            else:
                                _p767_sources["matrix_compact"] = "randn_fallback"
                        except Exception as _e_mc:
                            self._logger.debug("[P767] matrix_compact 生产失败(回退randn): %s", str(_e_mc)[:80])
                            _p767_sources["matrix_compact"] = "randn_fallback"

                    # ── vision_z (64D): GenerativeVisionEncoder.encode 或 visual_features 降维 ──
                    # [P778] 修复：GVE.encode 抛异常时不应直接 randn_fallback，应回落 visual_features
                    #   前64维（P773 生产实证 real_visual_features_64d 路径）。原结构 GVE 失败跳到外层
                    #   except → randn，visual_features 兜底分支不可达（P741 backfill GVE 后生产 step0-11
                    #   连续 randn_fallback，但同批 visual_features 已由 P761 预编码槽就绪）。
                    #   配置化 p767.vision_z.gve_fallback_to_visual（默认 true=回落，false=保持原 randn 行为）。
                    if "vision_z" not in batch or batch.get("vision_z") is None:
                        try:
                            _gve = getattr(engine, "_trainable_components", {}).get("generative_vision_encoder")
                            _imgs = batch.get("images")
                            _vz_produced = False
                            if _gve is not None and _imgs is not None:
                                try:
                                    with torch.no_grad():
                                        # [GVE修复] batch["images"] 可能是 numpy ndarray（P726 屏幕采集
                                        #   L479 _np.transpose 产出 numpy），直接 .float() 炸 AttributeError。
                                        #   统一 torch.as_tensor 转 float32 tensor。
                                        _imgs_f = torch.as_tensor(_imgs, dtype=torch.float32)
                                        if _imgs_f.dim() == 4:  # (B,3,64,64)
                                            _enc_out = _gve.encode(_imgs_f)
                                            # encode 返回 (z, recon) 元组
                                            _vz = _enc_out[0] if isinstance(_enc_out, (tuple, list)) else _enc_out
                                        else:
                                            _vz = None
                                    if _vz is not None:
                                        if _vz.dim() == 1:
                                            _vz = _vz.unsqueeze(0)
                                        # [P770-GVE缓存加固] nan/inf 守卫：GVE 输出可能含 nan
                                        #   （回放 batch 污染），nan 缓存传播会导致后续步全部 nan。
                                        #   不写缓存、该步降级 randn。
                                        if not torch.isfinite(_vz).all():
                                            self._logger.info("[P770] GVE 输出含 nan/inf，弃缓存降级 randn")
                                            _p767_sources["vision_z"] = "randn_fallback"
                                        else:
                                            # GVE 成功分支写缓存：统一存 64D 最终向量，
                                            #   与 visual_features 直取路径共用缓存变量。
                                            _vz64 = _vz[:, :64] if _vz.shape[-1] > 64 else _vz
                                            if _vz64.shape[0] < batch_size:
                                                _vz64 = _vz64.expand(batch_size, -1).contiguous()
                                            batch["vision_z"] = _vz64[:batch_size].detach().float()
                                            self._vz_last_visual_features = _vz64[:batch_size].detach().clone()
                                            self._vz_last_source = "gve"
                                            _p767_sources["vision_z"] = "real_generative_vision"
                                            _vz_produced = True
                                except Exception as _e_gve:
                                    _gve_fb = bool(
                                        (_p767_cfg.get("vision_z", {}) or {}).get("gve_fallback_to_visual", True)
                                    )
                                    if _gve_fb:
                                        self._logger.info(
                                            "[P778] GVE.encode 失败，回落 visual_features 兜底: %s", str(_e_gve)[:100]
                                        )
                                    else:
                                        raise
                            if not _vz_produced:
                                # 兜底：visual_features(128D) 前64维（真实数据降维，非randn）
                                _vf = batch.get("visual_features")
                                if _vf is not None:
                                    _vf_t = _vf.float()
                                    if _vf_t.dim() == 1:
                                        _vf_t = _vf_t.unsqueeze(0)
                                    # [P770-vision加固] nan/inf 守卫：visual_features 含 nan 时弃缓存
                                    if not torch.isfinite(_vf_t).all():
                                        self._logger.info("[P770] visual_features 含 nan/inf，弃缓存降级 randn")
                                        _p767_sources["vision_z"] = "randn_fallback"
                                    else:
                                        # [P770-vision修复] 缓存最近一次真实 visual_features，
                                        #   供非采集步（screen_capture_interval=10 间隔期）复用。
                                        self._vz_last_visual_features = _vf_t.detach().clone()
                                        self._vz_last_source = "visual_features"
                                        _vz64 = _vf_t[:, :64]
                                        if _vz64.shape[0] < batch_size:
                                            _vz64 = _vz64.expand(batch_size, -1).contiguous()
                                        batch["vision_z"] = _vz64[:batch_size].detach()
                                        _p767_sources["vision_z"] = "real_visual_features_64d"
                                else:
                                    # [P770-vision修复] 非采集步：复用缓存的真实 visual_features
                                    #   （确定性结构化向量，非 torch.randn 高斯噪声）。
                                    #   零回归：无缓存时仍 randn_fallback（首步未采集前）。
                                    _vf_cache = getattr(self, "_vz_last_visual_features", None)
                                    _use_cache = bool(
                                        (_p767_cfg.get("vision_z", {}) or {}).get("cache_last_visual", True)
                                    )
                                    # [P770-vision加固] 缓存 nan/inf 守卫：污染缓存直接弃用
                                    _cache_valid = (
                                        _vf_cache is not None
                                        and torch.isfinite(_vf_cache).all()
                                        and _vf_cache.dim() == 2
                                        and _vf_cache.shape[-1] >= 64
                                    )
                                    if _cache_valid and _use_cache:
                                        _cft = _vf_cache.float()
                                        _vz64 = _cft[:, :64]
                                        if _vz64.shape[0] < batch_size:
                                            _vz64 = _vz64.expand(batch_size, -1).contiguous()
                                        batch["vision_z"] = _vz64[:batch_size].detach()
                                        _src = getattr(self, "_vz_last_source", "visual_features")
                                        _p767_sources["vision_z"] = (
                                            "cached_generative_vision"
                                            if _src == "gve"
                                            else "cached_visual_features_64d"
                                        )
                                    else:
                                        # 缓存无效（nan/shape异常）时清除并降级 randn
                                        if _vf_cache is not None and not _cache_valid:
                                            self._vz_last_visual_features = None
                                        _p767_sources["vision_z"] = "randn_fallback"
                        except Exception as _e_vz:
                            self._logger.debug("[P767] vision_z 生产失败(回退randn): %s", str(_e_vz)[:80])
                            _p767_sources["vision_z"] = "randn_fallback"

                    # [P720-侧A修复] vision_z 有界历史去坍缩：
                    #   原路径单帧特征 expand(batch_size,-1) → B 行全等 → 侧A坍缩。
                    #   维护 (timestamp, vec64) 有界 deque，每行从不同时间戳历史帧取。
                    try:
                        import collections as _coll_hist

                        _vz_hist_cfg = (_p767_lc("unified_training") or {}).get("p720_vision_history", {}) or {}
                        _vz_hist_on = bool(_vz_hist_cfg.get("enabled", True))
                        _vz_hist_depth = int(_vz_hist_cfg.get("depth", 8))
                        if not hasattr(self, "_vz_history") or not isinstance(self._vz_history, _coll_hist.deque):
                            self._vz_history = _coll_hist.deque(maxlen=_vz_hist_depth)
                        _cur_vz = batch.get("vision_z")
                        if (
                            _vz_hist_on
                            and isinstance(_cur_vz, torch.Tensor)
                            and _cur_vz.dim() == 2
                            and _cur_vz.shape[0] >= 1
                        ):
                            import time as _time_hist

                            _ts = _time_hist.time()
                            # 新帧入历史（取当前首行，即本步真实编码结果）
                            self._vz_history.append((_ts, _cur_vz[0:1].detach().clone().float()))
                            # 历史足够 → B 行从不同时间戳取
                            if len(self._vz_history) >= batch_size:
                                _entries = list(self._vz_history)[-batch_size:]
                                _rows = [e[1] for e in _entries]
                                _batch_vz = torch.cat(_rows, dim=0)[:batch_size]
                                batch["vision_z"] = _batch_vz.float()
                                _src_ts = [f"{e[0]:.4f}" for e in _entries]
                                self._logger.info(
                                    "[P720-vis] vision_z B=%d rows from %d history frames, ts=%s",
                                    batch_size,
                                    len(_entries),
                                    ",".join(_src_ts),
                                )
                    except Exception as _e_vzh:
                        self._logger.debug("[P720-vis] history fallback: %s", str(_e_vzh)[:80])

                    # ── text_cls (512D): [P770] 真实 hub 前向接入（生产热循环 input_ids 已有）──
                    # P767 诚实边界解除：实查生产 hub 经 ArchitectureDims = hidden=256/vocab=2048/
                    #   consciousness_dim=128（numel≈11M/fp32≈44MB，非 165M——165M 系 768 探针配置），
                    #   内存无 OOM 风险。本块在 no_grad 下跑 hub.forward(input_ids)→cls_embed(256)
                    #   →零填充适配 AE text_dim=512（固定投影保前 256 维真实结构）。
                    # P145 合规：hub 是冻结编码器前向（同 vision encoder 用法），不进 trainable_components
                    #   →无 grad/无 Adam/无 backward；仅 mutate batch dict。
                    if "text_cls" not in batch or batch.get("text_cls") is None:
                        _p770_cfg = (_p767_lc("unified_training") or {}).get("p770", {}) or {}
                        _text_src = _p767_cfg.get("text_source", "randn")
                        _p770_text_on = bool(_p770_cfg.get("text_real_enabled", False)) or (
                            _text_src == "hub_consciousness"
                        )
                        if _p770_text_on:
                            try:
                                _hub = None
                                _hub_from = "none"
                                # 优先：engine._trainable_components 中已注册的语言组件
                                for _cn, _cc in getattr(engine, "_trainable_components", {}).items():
                                    if (
                                        "language" in _cn.lower()
                                        and hasattr(_cc, "forward")
                                        and hasattr(_cc, "embedding")
                                    ):
                                        _hub = _cc
                                        _hub_from = "engine_components"
                                        break
                                # 兜底：LanguageUnderstandingHub 单例（daemon.py 已实例化）
                                if _hub is None:
                                    try:
                                        from common.L4_1_models.transformer.variants.language_hub import (
                                            LanguageUnderstandingHub as _LUH,
                                        )

                                        if getattr(_LUH, "_instance", None) is not None:
                                            _hub = _LUH._instance
                                            _hub_from = "singleton"
                                    except Exception:
                                        _hub = None
                                # [P770-修复] 第三兜底：lazy 实例化生产 hub（ArchitectureDims 256/2048）
                                #   根因：新进程装配时 unified_multimodal_encoder 未被调用 → 单例 _instance=None；
                                #   trainable_components 中无语言组件（P145 合规 hub 不进 trainable）→ 双重 miss。
                                #   lazy 创建后单例被持有，后续跨步复用（零重复建图开销）。
                                if _hub is None and bool(_p770_cfg.get("hub_lazy_init", False)):
                                    try:
                                        from common.L4_1_models.transformer.variants.language_hub import (
                                            LanguageUnderstandingHub as _LUH_lazy,
                                        )

                                        _lazy_cfg = dict(_p770_cfg.get("hub_config", {}) or {})
                                        _hub = _LUH_lazy(_lazy_cfg)
                                        _hub.eval()
                                        for _hp in _hub.parameters():
                                            _hp.requires_grad_(False)
                                        _hub_from = "lazy_init"
                                        self._logger.info(
                                            "[P770] text_cls hub lazy 实例化完成(vocab=%d hidden=%d)",
                                            int(getattr(_hub, "vocab_size", 0)),
                                            int(getattr(_hub, "hidden_size", 0)),
                                        )
                                    except Exception as _e_hub:
                                        self._logger.info("[P770] hub lazy 实例化失败(降级randn): %s", str(_e_hub)[:80])
                                        _hub = None
                                _ids = batch.get("input_ids")
                                # [P770-修复] batch 无 input_ids 时从 hub 内部生成确定性 token：
                                #   data_buffer 采样仅含 touch_flat（P641 hw 组命中=语言组零命中），
                                #   P367 overlay 映射 input_ids→text 而非回写 input_ids → 生产 batch 恒无此键。
                                #   hub.encode_text() 经真实 tokenizer/hash 映射 → real embedding 查表 →
                                #   real cls_embed（结构化语义向量，非 AE 直接喂 torch.randn 的高斯噪声）。
                                # [P720 修复] 检测行坍缩：_ids 已存在但 B 行全等
                                # （buffer 语言组条目少被 expand）→ 重建为逐行不同语料。
                                _ids_collapsed = False
                                if (
                                    _ids is not None
                                    and isinstance(_ids, torch.Tensor)
                                    and _ids.dim() == 2
                                    and _ids.shape[0] >= 2
                                ):
                                    _unq = torch.unique(_ids, dim=0)
                                    if _unq.shape[0] < 2:
                                        _ids_collapsed = True
                                if (_ids is None or _ids_collapsed) and _hub is not None:
                                    try:
                                        _seq_len = int(_p770_cfg.get("text_seq_len", 32))
                                        # [P720 修复] 逐行取真实语料：禁止单串 expand。
                                        # 从 data/datasets/apple/processed/text/ 读 B 条不同 txt，
                                        # hub.encode_text 逐条编码 → (B, seq_len) 互不相同。
                                        _diverse_on = bool(_p770_cfg.get("diverse_corpus_enabled", True))
                                        _corpus_dir = str(
                                            _p770_cfg.get("corpus_dir", "data/datasets/apple/processed/text")
                                        )
                                        if _diverse_on and hasattr(_hub, "encode_text"):
                                            import glob as _glob_div
                                            import os as _os_div

                                            try:
                                                from common.L5_0_core.path_canon import path_canon as _pc

                                                _cd = _pc.canonicalize(_corpus_dir)
                                            except Exception:
                                                _cd = _corpus_dir
                                            _files = sorted(_glob_div.glob(_os_div.path.join(_cd, "*.txt")))
                                            if _files:
                                                _cur = int(getattr(self, "_p720_corpus_cursor", 0))
                                                _rows = []
                                                for _r in range(batch_size):
                                                    _fp = _files[(_cur + _r) % len(_files)]
                                                    with open(_fp, "r", encoding="utf-8") as _fdiv:
                                                        _txt = _fdiv.read().strip()
                                                    if _txt:
                                                        _row = _hub.encode_text(_txt, max_len=_seq_len)
                                                        if isinstance(_row, torch.Tensor):
                                                            if _row.dim() == 1:
                                                                _row = _row.unsqueeze(0)
                                                            _rows.append(_row[:1])
                                                self._p720_corpus_cursor = (_cur + batch_size) % max(len(_files), 1)
                                                # [P720] 日志：逐行列出处文件名+前20字
                                                _used_names = [
                                                    _os_div.path.basename(_files[(_cur + _r) % len(_files)])
                                                    for _r in range(batch_size)
                                                ]
                                                self._logger.info(
                                                    "[P720-text] corpus B=%d files=%s",
                                                    batch_size,
                                                    ",".join(_used_names),
                                                )
                                                if _rows:
                                                    _ids = torch.cat(_rows, dim=0).long()
                                        if _ids is None or (
                                            isinstance(_ids, torch.Tensor) and _ids.shape[0] < batch_size
                                        ):
                                            if hasattr(_hub, "encode_text"):
                                                _corpus = str(_p770_cfg.get("text_corpus", "天道系统全脑训练语言理解"))
                                                _ids = _hub.encode_text(_corpus, max_len=_seq_len)
                                            else:
                                                _vocab = int(getattr(_hub, "vocab_size", 2048))
                                                _ids = torch.randint(
                                                    0, _vocab, (batch_size, _seq_len), dtype=torch.long
                                                )
                                        if _ids.dim() == 1:
                                            _ids = _ids.unsqueeze(0)
                                        if _ids.shape[0] < batch_size:
                                            _ids = _ids.expand(batch_size, -1).contiguous()
                                        _ids = _ids[:batch_size].long()
                                    except Exception as _e_ids:
                                        self._logger.debug("[P770] input_ids 生成失败(降级randn): %s", str(_e_ids)[:80])
                                        _ids = None
                                if _hub is not None and _ids is not None:
                                    if not isinstance(_ids, torch.Tensor):
                                        _ids = torch.as_tensor(_ids, dtype=torch.long)
                                    _ids = _ids.long()
                                    if _ids.dim() == 1:
                                        _ids = _ids.unsqueeze(0)
                                    # [P770-对账修复] vocab 越界钳制：batch["input_ids"] 可能来自
                                    #   QwenBPE（vocab 151936）而 hub nn.Embedding 仅 vocab_size=2048，
                                    #   直接 forward 必抛 IndexError → 外层 except 降级 randn。
                                    #   clamp 到 [0, vocab-1] 保证不炸（token 被映射到最近词表条目，
                                    #   优于整步 text_cls 丢失走 randn 噪声）。
                                    _vocab_sz = int(getattr(_hub, "vocab_size", 2048))
                                    _ids = _ids.clamp(0, max(_vocab_sz - 1, 0))
                                    with torch.no_grad():
                                        _hub.eval()
                                        _out = _hub.forward(_ids)
                                        _ce = (
                                            _out.cls_embed
                                            if hasattr(_out, "cls_embed")
                                            else _out[0]
                                            if isinstance(_out, (tuple, list))
                                            else _out
                                        )
                                        _ce = _ce.detach().float()
                                        # [P799B] 绝对形状保证（根因修复）：任何来源/维度统一强制产出 (B, 512)。
                                        #   生产曾出现 text_cls=(B,32768) 展平形状（engine 匹配到的 language 组件输出
                                        #   经 _out[0]/_out 落入此处），原 if/elif 单路径适配未能覆盖 → whole_brain_ae
                                        #   enc_t 抛 shape 错误整组件训练失败。3D+ 先展平、再按 512 填充/截断，恒 512。
                                        if _ce.dim() >= 3:
                                            _ce = _ce.reshape(_ce.shape[0], -1)
                                        if _ce.shape[-1] != 512:
                                            if _ce.shape[-1] < 512:
                                                _pad = torch.zeros(
                                                    *_ce.shape[:-1],
                                                    512 - _ce.shape[-1],
                                                    device=_ce.device,
                                                    dtype=_ce.dtype,
                                                )
                                                _ce = torch.cat([_ce, _pad], dim=-1)
                                            else:
                                                _ce = _ce[..., :512]
                                        # [P793-recon修复] 量纲归一化：随机初始化 hub 的 cls_embed 量纲
                                        #   远大于 AE 重建目标空间（randn 期 std=1 → MSE=1.2；
                                        #   随机 hub 输出 std 过大 → recon_text=120+ 爆炸）。
                                        #   统一归一化到 std≈1，对齐 AE 设计输入分布。
                                        #   零回归：仅缩放不改方向/结构，hub 冻结前向无梯度。
                                        # [P793-recon发散修复] 加均值中心化（subtract mean）：
                                        #   原仅除以 std 未减均值 → text_cls 非零均值输入 AE Linear 编码器，
                                        #   经共享 latent_norm LayerNorm 后重建头梯度振荡发散（MSE 1.1→41）。
                                        #   零均值+单位方差是 Linear 重建器稳定输入分布；
                                        #   加 [-3,3] 钳制防极端离群点梯度爆炸。
                                        _ce_mean = _ce.mean()
                                        _ce_std = _ce.std()
                                        if _ce_std > 1e-6:
                                            _ce = (_ce - _ce_mean) / _ce_std
                                        _ce = _ce.clamp(-3.0, 3.0)
                                        self._logger.info(
                                            "[P799B] text_cls 适配完成: shape=%s hub_from=%s std_after_norm=%.4f",
                                            tuple(_ce.shape),
                                            _hub_from,
                                            float(_ce.std()),
                                        )
                                    batch["text_cls"] = _ce[:batch_size].detach()
                                    # [P720 修复] 同步回写 input_ids 与重建 spk_seq：
                                    # 原 spk_seq 在 :1516 从旧(可能坍缩)input_ids 派生，
                                    # 逐行不同语料后须重建，否则 NA 侧B 仍全等。
                                    batch["input_ids"] = _ids[:batch_size].long()
                                    try:
                                        _s_ids = batch["input_ids"].long().float()
                                        _sL = _s_ids.shape[1]
                                        _spad = (-_sL) % 32
                                        if _spad:
                                            _s_ids = torch.cat([_s_ids, torch.zeros(_s_ids.shape[0], _spad)], dim=1)
                                        _sd = torch.diff(_s_ids, dim=1)
                                        _sd = torch.cat([torch.zeros(_sd.shape[0], 1), _sd], dim=1)
                                        batch["spk_seq"] = torch.clamp(_sd / 1000.0, -1.0, 1.0).reshape(
                                            _sd.shape[0], -1, 32
                                        )
                                    except Exception as e:
                                        _logger.warning("unified_train_step 操作失败: %s", e)
                                    _p767_sources["text_cls"] = "real_hub"
                                else:
                                    # [P770-修复] 静默 fallback 提升可见性：标注根因(hub缺失/ids缺失)
                                    _reason = "hub=None" if _hub is None else "ids=None"
                                    self._logger.info(
                                        "[P770] text_cls 降级 randn(原因=%s step=%d)", _reason, global_step
                                    )
                                    _p767_sources["text_cls"] = "randn_fallback"
                            except Exception as _e_tx:
                                self._logger.debug("[P770] text_cls 真实生产失败(回退randn): %s", str(_e_tx)[:80])
                                _p767_sources["text_cls"] = "randn_fallback"
                        else:
                            _p767_sources["text_cls"] = "randn_fallback"

                    # 键来源标记（供探针/日志核对 real vs randn）
                    if _p767_sources:
                        self._logger.info("[P767] 三柱接回键生产(step=%d): %s", global_step, _p767_sources)
                        batch["_p767_key_sources"] = _p767_sources
            except Exception as _e_p767:
                self._logger.debug("[P767] 键生产段异常(L8不阻断): %s", str(_e_p767)[:100])

            # [P780] B3接通：P349 数据管线（SystemDataCollector→DataCleaner）产出进训练 batch
            # 背景：P779 判定 B3——清洗后 system_data 存 context.metadata 零消费者死端；
            #   B1——WorkflowEngine.run() 生产不被调用（unified_train_step 直连旁路）；
            #   B2——except:pass 静默吞 run() 异常。
            # 本块按 P767 I1 模式在 unified_train_step batch 组装段直连生产 system_state 键：
            #   batch["system_state"] = 清洗后四层指标 dict（透明留档，供未来组件消费）
            #   batch["system_z"] = (batch_size,8) float32 实值张量（状态观测条件，对齐 vision_z 语义）
            # P297 合规：仅 采集(collect)+清洗(clean)+格式转换(打包进batch dict)——
            #   零 loss 计算/零 backward/零独立 optimizer；system_z 不直接进主 loss（状态观测非监督目标）。
            # 失败安全：采集/清洗/打包任意异常 → 键缺失 → batch 降级（对齐 P767 失败回退，不炸训练）。
            try:
                from common.L3_0_base.config.config_router import load_yaml_config as _p780_lc

                _p780_cfg = (_p780_lc("unified_training") or {}).get("p780", {}) or {}
                if bool(_p780_cfg.get("enabled", True)):
                    # 懒初始化采集器+清洗器（跨步复用，保留 buffer/history 供特征工程滑动窗口）
                    if getattr(self, "_p780_collector", None) is None:
                        try:
                            from common.L3_0_base.runtime.system_data_collector import SystemDataCollector as _SDC
                            from common.L3_0_base.runtime.system_data_cleaner import DataCleaner as _DC

                            self._p780_collector = _SDC(
                                {
                                    "sample_interval": float(_p780_cfg.get("sample_interval", 0.0)),
                                    "max_buffer_size": 1000,
                                }
                            )
                            self._p780_cleaner = _DC(_p780_cfg.get("cleaning", {}))
                            # [P800] 环形 buffer：累积跨步 8D 向量，提供 B 个独立 tick
                            #   替代原 _z.expand(batch_size,-1) 广播（batch 行间相关=1.0 死数据）
                            #   size 走配置（P363），默认 64
                            from collections import deque as _p780_deque

                            _ring_sz = int(_p780_cfg.get("ring_buffer_size", 64))
                            self._p780_z_ring = _p780_deque(maxlen=_ring_sz)
                            # [P721] 步级 loss 历史：collector 的 business.loss 依赖
                            # orch.replay._recent_losses，仅 self_evolving trainer 写入，
                            # unified 主链从不写 → 该字段恒缺失 → 本段两个 loss 维恒 0。
                            self._p780_loss_hist = _p780_deque(maxlen=20)
                            self._logger.info(
                                "[P780] SystemDataCollector/DataCleaner 已懒初始化 (ring_buffer_size=%d)", _ring_sz
                            )
                        except Exception as _e_init:
                            self._logger.debug("[P780] 采集器初始化失败(键缺失降级): %s", str(_e_init)[:100])
                            self._p780_collector = None

                    if self._p780_collector is not None:
                        # 采集（orchestrator 传 None——硬件/应用层自采，业务层从 self.replay 读）
                        _raw = self._p780_collector.collect(orch=getattr(self, "_orchestrator", None) or self)
                        if _raw:
                            _history = self._p780_collector.get_buffer()
                            _cleaned = self._p780_cleaner.clean(_raw, _history)
                            # 透明 dict 键（未来组件可按需消费）
                            batch["system_state"] = _cleaned

                            # 实值 8D 状态张量（非随机可区分——CPU核数/内存占用/loss均值真实值）
                            _hw = _cleaned.get("hardware", {}) or {}
                            _cpu = _hw.get("cpu", {}) or {}
                            _mem = _hw.get("memory", {}) or {}
                            _app = _cleaned.get("application", {}) or {}
                            _biz = _cleaned.get("business", {}) or {}
                            # [P721] loss 键真值接入：collector 读 orch.replay._recent_losses，
                            # 该字段本主链从不写（全仓写入点仅在 self_evolving trainer），
                            # 于是 _biz 永无 loss 段 → system_z 第 4/5 维恒 0（生产 486/486
                            # 日志 loss_latest=0.000 loss_avg=0.000）。改用本引擎上一步真实
                            # 步级平均 loss 覆盖；首步无历史时保持 0（不造假）。
                            _lh721 = getattr(self, "_p780_loss_hist", None)
                            if _lh721:
                                _biz = dict(_biz)
                                _biz["loss"] = {
                                    "latest": float(_lh721[-1]),
                                    "avg_20": float(sum(_lh721) / float(len(_lh721))),
                                }
                            _feat = _cleaned.get("features", {}) or {}
                            _z_vals = [
                                float(_cpu.get("usage_percent", 0.0)) / 100.0,  # 0: CPU 使用率
                                float(_mem.get("used_percent", 0.0)) / 100.0,  # 1: 内存占用率
                                float(_cpu.get("cores", 0)) / 64.0,  # 2: CPU 核数(归一)
                                float((_app.get("training", {}) or {}).get("step", 0)) / 1000.0,  # 3: 训练步
                                float((_biz.get("loss", {}) or {}).get("latest", 0.0)) / 10.0,  # 4: 最近 loss
                                float((_biz.get("loss", {}) or {}).get("avg_20", 0.0)) / 10.0,  # 5: 20步均 loss
                                float(_feat.get("cpu_usage_mean", 0.0)) / 100.0,  # 6: 滑窗 CPU 均值
                                float(_feat.get("cpu_usage_max", 0.0)) / 100.0,  # 7: 滑窗 CPU 峰值
                            ]
                            import torch as _p780_torch

                            # [P800] 环形 buffer 去广播：累积跨步 8D 向量，取最近 B 条
                            #   替代原 _z.expand(batch_size,-1)（batch 行间相关=1.0 死数据）
                            #   若 ring 不足 B 条（启动预热期），用最早一条填充——
                            #   预热期后 ring 满，B 行来自不同时间步，行间去相关
                            self._p780_z_ring.append(list(_z_vals))
                            _ring_list = list(self._p780_z_ring)
                            _n_ring = len(_ring_list)
                            if _n_ring >= batch_size:
                                _rows = _ring_list[-batch_size:]
                            else:
                                # 预热期：用最早一条填充缺失行（非广播——后续逐步替换）
                                _rows = [_ring_list[0]] * (batch_size - _n_ring) + _ring_list
                            _z = _p780_torch.tensor(_rows, dtype=_p780_torch.float32)
                            batch["system_z"] = _z.detach()

                            # 键来源标记（合并进 _p767_key_sources 供探针核对 real vs fallback）
                            _src = batch.get("_p767_key_sources")
                            if not isinstance(_src, dict):
                                _src = {}
                            _src["system_z"] = "real_system_data"
                            _src["system_state"] = "real_system_data"
                            batch["_p767_key_sources"] = _src

                            self._logger.info(
                                "[P780] system_data 进训练batch(step=%d): "
                                "mem_used=%.1f%% cpu_cores=%d loss_latest=%.3f loss_avg=%.3f keys=%s",
                                global_step,
                                float(_mem.get("used_percent", 0.0)),
                                int(_cpu.get("cores", 0)),
                                float((_biz.get("loss", {}) or {}).get("latest", 0.0)),
                                float((_biz.get("loss", {}) or {}).get("avg_20", 0.0)),
                                [k for k in ("system_state", "system_z") if k in batch],
                            )
                        else:
                            # sample_interval 节流或采集空 → 键缺失降级（不炸训练）
                            self._logger.debug("[P780] system_data 采集空(节流/无数据), 键缺失降级")
            except Exception as _e_p780:
                self._logger.debug("[P780] 键生产段异常(L8不阻断): %s", str(_e_p780)[:120])

            # [P815] 生产 batch 键补全——state/action/reflection 接入实际数据源
            # 背景：P812 坐实生产 batch 仅 ['system_state','system_z']——
            #   无 state/action 键（P810 γ·Curiosity 生效前提：_apply_p810_curiosity_term
            #   读 batch["state"]/batch["action"]，缺则原样返回 total_loss）；
            #   无 reflection 文本键（P811 δ·Reflection aux CE 触发条件：_attach_reflection_aux
            #   读 batch.get("reflection")，空则原样返回 base_loss）。
            # 本块把已存在的真实数据流接入 batch（不编造不存在的源）：
            #   - batch["state"] ← system_z（P780 本步实采 8D 状态观测：CPU/mem/loss 真实值）——真实源
            #   - batch["action"] ← ActionLoopback._last_action（单例已初始化且有动作时）——真实源，否则跳过
            #   - batch["reflection"] ← RealtimeTrainingData._get_reflection_text()（ReflectionLoop
            #     有失败教训笔记时返回文本，否则 None）——真实源，否则跳过
            # kill switch：①整段由 p815.enabled 配置门控（默认 True，但无数据源时键缺失=γ/δ 既有
            #   跳过行为，零回归）；②γ 自身 kill switch=curiosity_gamma=0（P810 既有）——本块补键
            #   不改 γ 启用状态；③action/reflection 走单例类属性直读（_instance）——未初始化则跳过，
            #   不强制初始化、不触发副作用（VirtualScreenReaderHud/mss 不被本块拉起）。
            # P297 合规：仅采集(读已有单例/张量)+格式打包进 batch dict——零 loss/backward/optimizer。
            # L8：任何环节异常 → 键缺失降级，不炸训练。
            try:
                from common.L3_0_base.config.config_router import load_yaml_config as _p815_lc

                _p815_cfg = (_p815_lc("unified_training") or {}).get("p815", {}) or {}
                if bool(_p815_cfg.get("enabled", True)):
                    # state ← system_z（P780 已在本步采集；复用同一实值张量——非合成）
                    if batch.get("state") is None and batch.get("system_z") is not None:
                        batch["state"] = batch["system_z"]
                        _s15 = batch.get("_p767_key_sources")
                        if not isinstance(_s15, dict):
                            _s15 = {}
                        _s15["state"] = "system_z_real"
                        batch["_p767_key_sources"] = _s15

                    # action ← ActionLoopback._last_action（只读单例类属性——不强制初始化）
                    if batch.get("action") is None:
                        try:
                            from common.L4_0_engines.cognitive.action_loopback import ActionLoopback as _AL

                            _al_inst = _AL._instance  # 直读类属性：未初始化=None→跳过（零副作用）
                            if _al_inst is not None:
                                _la = getattr(_al_inst, "_last_action", None)
                                if isinstance(_la, dict) and _la.get("action"):
                                    _aname = str(_la["action"])
                                    # 动作名→稳定 int 索引（md5 取模 action_dim=64——确定性编码，
                                    # 同名动作恒同索引；IRS curiosity_reward_tensor 做 one-hot）
                                    import hashlib as _hl815

                                    _aid = int(_hl815.md5(_aname.encode("utf-8")).hexdigest(), 16) % 64
                                    batch["action"] = _aid
                                    _s15a = batch.get("_p767_key_sources")
                                    if not isinstance(_s15a, dict):
                                        _s15a = {}
                                    _s15a["action"] = "action_loopback_real"
                                    batch["_p767_key_sources"] = _s15a
                        except Exception as e:
                            _logger.warning("unified_train_step 操作失败: %s", e)

                    # reflection ← RealtimeTrainingData._get_reflection_text()（有笔记才非 None）
                    if batch.get("reflection") is None:
                        try:
                            from common.L4_0_engines.cognitive.realtime_training_data import (
                                RealtimeTrainingData as _RTD,
                            )

                            _rtd_inst = _RTD._instance  # 直读：未初始化=None→跳过
                            if _rtd_inst is not None:
                                _rtext = _rtd_inst._get_reflection_text()
                                if _rtext:
                                    batch["reflection"] = _rtext
                                    _s15b = batch.get("_p767_key_sources")
                                    if not isinstance(_s15b, dict):
                                        _s15b = {}
                                    _s15b["reflection"] = "reflection_loop_real"
                                    batch["_p767_key_sources"] = _s15b
                        except Exception as e:
                            _logger.warning("unified_train_step 操作失败: %s", e)
            except Exception as _e_p815:
                self._logger.debug("[P815] batch 键补全段异常(L8不阻断): %s", str(_e_p815)[:120])

            # [P770] 任务一：snapshot_fit 启动期自动注入快照（生产接线补齐 P769 挂账）
            # 背景：P769 探针实证 snapshot_fit 需启动期 register_fixed_target() 注入快照集，
            #   未注入自动降级 realtime（P766 追踪移动目标指数衰减非平台）。本块在首训练步
            #   （=boot 装配完成后首个训练循环，懒注入避免 boot 初始化顺序冲突——诚实边界②）
            #   自动采集 N 个隔 K 步去相关真实 compact → register_fixed_target()，无需人工干预。
            # 失败安全：采集不足/异常 → _fixed_target_ready 保持 False → P769 既有逻辑自动降级 realtime，
            #   不炸启动/不阻断训练。
            if not getattr(self, "_p770_snapshot_injected", False):
                try:
                    from common.L3_0_base.config.config_router import load_yaml_config as _p770_lc

                    _p770_cfg = (_p770_lc("unified_training") or {}).get("p770", {}) or {}
                    if bool(_p770_cfg.get("snapshot_injection_enabled", True)):
                        _tc770 = getattr(engine, "_trainable_components", {})
                        _prior = _tc770.get("latent_prior")
                        if (
                            _prior is not None
                            and getattr(_prior, "target_mode", "realtime") == "snapshot_fit"
                            and not getattr(_prior, "_fixed_target_ready", False)
                        ):
                            # 找 matrix core（有 _get_compact_state + spontaneous_evolve）
                            # [P774] 统一解析（原只扫 _trainable_components→生产恒 miss，
                            #   P773 已观察到[P770]启动期快照自动注入完成 生产行未坐实=同根因）
                            _mc770 = self._p774_resolve_matrix_core(engine)
                            if _mc770 is not None and not hasattr(_mc770, "spontaneous_evolve"):
                                _mc770 = None
                            if _mc770 is not None:
                                _N = int(_p770_cfg.get("snapshot_count", 64))
                                _K = int(_p770_cfg.get("snapshot_collect_skip", 3))
                                _nl = float(_p770_cfg.get("snapshot_noise_level", 0.1))
                                # [P787] 内存门控：可用物理内存低于阈值时跳过注入（防首步 OOM/抖动）
                                _min_free_gb = float(_p770_cfg.get("snapshot_min_free_gb", 2.0))
                                _free_gb = 0.0
                                try:
                                    import ctypes

                                    class _MEMSTAT(ctypes.Structure):
                                        _fields_ = [
                                            ("dwLength", ctypes.c_ulong),
                                            ("dwMemoryLoad", ctypes.c_ulong),
                                            ("ullTotalPhys", ctypes.c_ulonglong),
                                            ("ullAvailPhys", ctypes.c_ulonglong),
                                            ("ullTotalPageFile", ctypes.c_ulonglong),
                                            ("ullAvailPageFile", ctypes.c_ulonglong),
                                            ("ullTotalVirtual", ctypes.c_ulonglong),
                                            ("ullAvailVirtual", ctypes.c_ulonglong),
                                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                                        ]

                                    _ms = _MEMSTAT()
                                    _ms.dwLength = ctypes.sizeof(_ms)
                                    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(_ms))
                                    _free_gb = _ms.ullAvailPhys / (1024**3)
                                except Exception:
                                    _free_gb = 99.0  # 探测失败不门控（乐观放行）
                                if _free_gb < _min_free_gb:
                                    self._logger.warning(
                                        "[P787] 可用内存 %.1fGB < %.1fGB 阈值，跳过快照注入(降级realtime,step=%d)",
                                        _free_gb,
                                        _min_free_gb,
                                        global_step,
                                    )
                                else:
                                    self._logger.info(
                                        "[P787] 快照注入开始(step=%d): N=%d K=%d free=%.1fGB",
                                        global_step,
                                        _N,
                                        _K,
                                        _free_gb,
                                    )
                                    _snaps = []
                                    _t_loop = __import__("time").time()
                                    with torch.no_grad():
                                        for _i in range(_N):
                                            try:
                                                _mc770.spontaneous_evolve(noise_level=_nl, steps=_K)
                                                _c = _mc770._get_compact_state().detach().float().cpu()
                                                if _c.dim() == 1:
                                                    _c = _c.unsqueeze(0)
                                                _snaps.append(_c)
                                            except Exception as _e_iter:
                                                self._logger.debug(
                                                    "[P787] 快照第%d次演化失败跳过: %s", _i, str(_e_iter)[:80]
                                                )
                                            # 进度日志（每 1/8 处打一次，防首步静默阻塞误判）
                                            if (_i + 1) % max(1, _N // 4) == 0:
                                                self._logger.info(
                                                    "[P787] 快照注入进度 %d/%d (%.1fs)",
                                                    _i + 1,
                                                    _N,
                                                    __import__("time").time() - _t_loop,
                                                )
                                    if not _snaps:
                                        raise RuntimeError("快照采集0成功")
                                    _snap_t = torch.cat(_snaps, dim=0)
                                    _info = _prior.register_fixed_target(_snap_t)
                                    self._p770_snapshot_injected = True
                                    self._logger.info(
                                        "[P770] 启动期快照自动注入完成(step=%d): target_mode=%s "
                                        "_fixed_target_ready=%s snapshot_n=%d mu_norm=%.4f var_mean=%.4f",
                                        global_step,
                                        getattr(_prior, "target_mode", "?"),
                                        getattr(_prior, "_fixed_target_ready", False),
                                        int(_info.get("snapshot_n", 0)),
                                        _info.get("fixed_mu_norm", -1.0),
                                        _info.get("fixed_var_mean", -1.0),
                                    )
                            else:
                                self._logger.info(
                                    "[P770] matrix core 未就绪，快照注入跳过(降级realtime,step=%d)", global_step
                                )
                                # 不置 _p770_snapshot_injected=True → 后续步重试
                        else:
                            # 无需注入（prior 非 snapshot_fit 或已就绪）→ 标记避免每步查
                            self._p770_snapshot_injected = True
                except Exception as _e770:
                    self._p770_snapshot_injected = True  # 失败后不再重试，降级 realtime
                    self._logger.warning("[P770] 启动期快照注入异常(降级realtime不阻断): %s", str(_e770)[:120])

            # [P767] O2 接线：把 WholeBrainAE 实例引用注入 CognitiveMatrixCore（懒接线一次）
            # 使 compute_whole_brain_recon_train_loss 可访问 AE 的 enc_m/dec_m。
            # 无 AE/无 matrix core 时静默跳过（零回归）。
            if not getattr(self, "_p767_ae_wired", False):
                try:
                    _ae = getattr(engine, "_trainable_components", {}).get("whole_brain_ae")
                    if _ae is not None:
                        # [P774] 统一解析 live core（原只扫 _trainable_components 恒 miss）
                        _cc = self._p774_resolve_matrix_core(engine)
                        if _cc is not None and hasattr(_cc, "set_p767_ae_ref"):
                            _cc.set_p767_ae_ref(_ae)
                            self._p767_ae_wired = True
                            self._logger.info(
                                "[P767] O2接线: whole_brain_ae → matrix core 已注入(step=%d)", global_step
                            )
                except Exception as _e_wire:
                    self._logger.debug("[P767] O2接线失败(L8): %s", str(_e_wire)[:80])

            # [P768] O1/O3 接线：把 TSN + LatentPrior 实例引用注入 CognitiveMatrixCore（懒接线一次）
            # 使 _apply_tsn_latent_bias 可访问 TSN.state_to_latent/predict_next_latent，
            # p768_generate_imagination 可访问 LatentPrior.sample_prior。
            # 无 TSN/prior 引用/无 matrix core 时静默跳过（零回归）。
            if not getattr(self, "_p768_refs_wired", False):
                try:
                    _tc = getattr(engine, "_trainable_components", {})
                    _tsn = _tc.get("temporal_sub_network")
                    _prior = _tc.get("latent_prior")
                    if _tsn is not None or _prior is not None:
                        # [P774] 统一解析 live core（原只扫 _trainable_components 恒 miss）
                        _cc = self._p774_resolve_matrix_core(engine)
                        if _cc is not None and hasattr(_cc, "set_p768_tsn_ref"):
                            if _tsn is not None:
                                _cc.set_p768_tsn_ref(_tsn)
                            if _prior is not None:
                                _cc.set_p768_prior_ref(_prior)
                            self._p768_refs_wired = True
                            self._logger.info(
                                "[P768] O1/O3接线: tsn=%s prior=%s → matrix core 已注入(step=%d)",
                                _tsn is not None,
                                _prior is not None,
                                global_step,
                            )
                except Exception as _e_p768:
                    self._logger.debug("[P768] O1/O3接线失败(L8): %s", str(_e_p768)[:80])

            # 遍历组件，执行训练步
            total_loss = 0.0
            trained_count = 0
            component_losses = {}
            # [P394] 收集中间激活，用于联合损失计算
            collected_hidden_states = {}

            # [P184] 组件级 loss 结构化观测写入器（纯观测，失败自吞，不影响训练）
            try:
                from common.L5_1_system.train_component_loss_writer import record as _p184_record
            except Exception:

                def _p184_record(*_a, **_kw):  # noqa: E306 — 导入失败时 no-op 兜底
                    pass

            # [P394] 初始化联合损失模块（如果还没初始化）
            self._init_joint_loss()

            # [P399] 初始化认知闭环（如果还没初始化）
            self._init_cognitive_loop()

            for comp_name, comp in trainable_comps.items():
                try:
                    # [P824] effort 分层 + 不对称预算：配置驱动组件执行频率调度
                    # 组件注册表加 train_interval 字段（N=每N步执行一次，默认1=每步）
                    # 理解侧组件（vision_z/text_cls）高频=1；生成侧组件（imagination_drawing）低频=N>1
                    _comp_interval = 1
                    try:
                        from common.L3_0_base.config.config_router import load_yaml_config

                        _tc_cfg = load_yaml_config("trainable_components") or {}
                        for _c in _tc_cfg.get("trainable_components", []):
                            if _c.get("id") == comp_name:
                                _comp_interval = int(_c.get("train_interval", 1))
                                break
                    except Exception as e:
                        _logger.warning("unified_train_step 操作失败: %s", e)  # 降级默认每步
                    if _comp_interval > 1 and (global_step % _comp_interval != 0):
                        component_losses[comp_name] = 0.0  # 跳过（不训练，记0）
                        continue
                    self._p699_component_fault(comp_name)
                    # [P793] per-component 禁用 weight_safety_tick：76 组件 loss 量纲差异巨大
                    # （0.05~65.9），逐个喂同一全局基线必然跨组件误判退化（生产 7 连回滚根因）。
                    # 改在本组件循环末用步级聚合平均 loss 统一触发一次（见循环后 [P793] 块）。
                    # [P748 第2档] AMP autocast 包裹组件前向+反向：enabled=false 时 nullcontext no-op
                    from contextlib import nullcontext as _nc

                    _amp = self._get_amp_context()
                    _amp_cm = _amp.autocast() if _amp is not None else _nc()
                    with _amp_cm:
                        result = engine.train_component_step(comp_name, batch, global_step, check_weight_safety=False)
                    if result is not None:
                        # result 是 TrainStepResult 对象
                        if hasattr(result, "total_loss"):
                            loss_val = float(result.total_loss().item())
                            # [P394] 收集 hidden states
                            if hasattr(result, "hidden_states") and result.hidden_states is not None:
                                collected_hidden_states[comp_name] = result.hidden_states
                        elif isinstance(result, dict):
                            # [P363修复] train_component_step 返回的 key 是 "loss" 不是 "total_loss"
                            loss_val = result.get("loss", result.get("total_loss", 0.0))
                            # [P394] 收集 hidden states（dict 形式）
                            if "hidden_states" in result and result["hidden_states"] is not None:
                                collected_hidden_states[comp_name] = result["hidden_states"]
                        else:
                            loss_val = 0.0
                        total_loss += loss_val
                        trained_count += 1
                        component_losses[comp_name] = round(loss_val, 4)
                        # [P711] 值响应语义：optimizer=None 时无 backward/step，不得表现训练成功
                        _tag = " [P711]值响应(optimizer=None)" if getattr(engine, "optimizer", None) is None else ""
                        # [P867] NaN 护栏命中提示：组件因 loss 非有限被跳过（防污染），
                        # 在"训练成功"日志前澄清，避免 loss=0.0 被误读为正常收敛。
                        if isinstance(result, dict) and (result.get("metrics") or {}).get("nan_skipped"):
                            self._logger.warning(
                                "[P867] 组件 %s 因 loss 非有限被跳过 (NaN 护栏) run_id=%s",
                                comp_name,
                                getattr(self, "_current_run_id", "bootstrap"),
                            )
                        # [R8-C 2026-10-27] 日志诚实：P891 跳过（无可训练参数/无梯度守卫）的
                        # 组件不得打"训练成功"——否则空参数假训练被绿色 INFO 包装成成功
                        # （sft 实证：加载 10 条真实样本但参数全冻结，P891 跳过后仍报 loss=0.0000）。
                        _m891 = result.get("metrics") if isinstance(result, dict) else getattr(result, "metrics", None)
                        # [P721] 补 paired=False 判据：对比对齐组件无配对数据时返回
                        # {"paired": False, "skip_reason": "missing_side"} 且 **不带 skipped 键**，
                        # 原条件漏判 → 走 else 打"训练成功 loss=0.0000"（生产 486+485 条 100% 零）。
                        if isinstance(_m891, dict) and (
                            _m891.get("skipped")
                            or _m891.get("no_trainable_params")
                            or _m891.get("grad_skipped")
                            or _m891.get("paired") is False
                        ):
                            _skip_reason = (
                                "无参数"
                                if _m891.get("no_trainable_params")
                                else (
                                    "无梯度"
                                    if _m891.get("grad_skipped")
                                    else ("无配对数据" if _m891.get("paired") is False else "显式跳过")
                                )
                            )
                            # [P721 2026-11-09] 缺侧可观测：对齐组件 missing_side 时明确缺 A 还是缺 B，
                            # 避免"无配对数据"单一措辞掩盖具体缺键（前两轮即因此漏修 side_a）。
                            _miss_side = ""
                            if _m891.get("paired") is False and (_m891.get("missing_a") or _m891.get("missing_b")):
                                _miss_side = " [缺A=%s 缺B=%s]" % (_m891.get("missing_a"), _m891.get("missing_b"))
                            self._logger.info(
                                "[P361] 组件 %s 跳过训练(%s)%s, loss=%.4f run_id=%s%s",
                                comp_name,
                                _skip_reason,
                                _miss_side,
                                loss_val,
                                getattr(self, "_current_run_id", "bootstrap"),
                                _tag,
                            )
                            # [P184] 结构化观测：skip
                            try:
                                _p184_record(
                                    getattr(self, "_current_run_id", "bootstrap"),
                                    global_step,
                                    comp_name,
                                    "skip",
                                    loss_val,
                                    False,
                                )
                            except Exception as e:
                                _logger.warning("unified_train_step 操作失败: %s", e)
                        else:
                            self._logger.info(
                                "[P361] 组件 %s 训练成功, loss=%.4f run_id=%s%s",
                                comp_name,
                                loss_val,
                                getattr(self, "_current_run_id", "bootstrap"),
                                _tag,
                            )
                        # [P184] 结构化观测：success（grad_ok = 优化器存在即真实回传）
                        try:
                            _p184_record(
                                getattr(self, "_current_run_id", "bootstrap"),
                                global_step,
                                comp_name,
                                "success",
                                loss_val,
                                getattr(engine, "optimizer", None) is not None,
                            )
                        except Exception as e:
                            _logger.warning("unified_train_step 操作失败: %s", e)
                        # [P793] recon_* 子 loss 可观测：whole_brain_ae train_step 的 metrics 已携带
                        # recon_vision/recon_text/recon_matrix/recon_system/recon_total（whole_brain_ae.py:272,278），
                        # 但此前日志层只 emit 聚合 loss（上行 P361 行），子 loss 值在生产日志中不可见。
                        # 此处对 metrics 中所有 recon_* 数值项补打一行——纯日志增强（不改 loss/backward/优化器），
                        # 不硬编码组件名：任何暴露 recon_* 子 loss 的组件均受益。值有限非 nan/inf 才打。
                        try:
                            _m793 = (
                                result.get("metrics") if isinstance(result, dict) else getattr(result, "metrics", None)
                            )
                            if isinstance(_m793, dict):
                                _recon_items = [
                                    (k, float(v))
                                    for k, v in _m793.items()
                                    if k.startswith("recon_")
                                    and isinstance(v, (int, float))
                                    and math.isfinite(float(v))
                                ]
                                if _recon_items:
                                    _recon_str = " ".join(f"{k}={v:.4f}" for k, v in sorted(_recon_items))
                                    self._logger.info(
                                        "[P793] 组件 %s 子loss: %s run_id=%s",
                                        comp_name,
                                        _recon_str,
                                        getattr(self, "_current_run_id", "bootstrap"),
                                    )
                        except Exception as e:
                            _logger.warning("unified_train_step 操作失败: %s", e)
                        # [P739] 轮内净下降日志：组件 metrics 含 pre/post 观测时记录（首末 loss 直接证据——语言组件 train_mixin 提供）
                        # 注意：train_component_step 返回 dict（{"loss","metrics","component"}）——dict 键访问，非 getattr
                        _m739 = result.get("metrics") if isinstance(result, dict) else getattr(result, "metrics", None)
                        if isinstance(_m739, dict) and _m739.get("p739_net_drop") is not None:
                            self._logger.info(
                                "[P739] 组件 %s 训练前后对比: pre=%.4f post=%.4f net_drop=%+.4f run_id=%s",
                                comp_name,
                                _m739["p739_pre_loss"],
                                _m739["p739_post_loss"],
                                _m739["p739_net_drop"],
                                getattr(self, "_current_run_id", "bootstrap"),
                            )
                        # [P604] count_hook 运行时计数（配置门控 count_hooks.enabled 默认关）：
                        # 对 activity_layers.yaml alive.detail 声明 count_hook 的组件，按 sample_interval 计数。
                        try:
                            self._apply_count_hook(comp_name, global_step)
                        except Exception as e:
                            _logger.warning("unified_train_step 操作失败: %s", e)
                    else:
                        self._logger.debug("[P361] 组件 %s 返回 None（可能 is_trainable=False）", comp_name)
                except Exception as e:
                    self._logger.warning("[P361] 组件 %s 训练失败: %s", comp_name, str(e)[:150])
                    # [P184] 结构化观测：fail
                    try:
                        _p184_record(
                            getattr(self, "_current_run_id", "bootstrap"), global_step, comp_name, "fail", 0.0, False
                        )
                    except Exception as e:
                        _logger.warning("unified_train_step 操作失败: %s", e)
            self._p690_save_live(trainable_comps, getattr(self, "_current_run_id", "?"))
            # [P721] 记录本步真实步级平均 loss，供下一步 P780 段填 system_z 的 loss 两维。
            # 只记有限值（NaN 污染由 P867 同口径拦在外面），不参与 loss/backward/优化器。
            if trained_count > 0:
                try:
                    _p780_sl = float(total_loss) / float(trained_count)
                    if math.isfinite(_p780_sl):
                        if getattr(self, "_p780_loss_hist", None) is None:
                            from collections import deque as _p780_dq

                            self._p780_loss_hist = _p780_dq(maxlen=20)
                        self._p780_loss_hist.append(_p780_sl)
                except Exception as e:
                    _logger.warning("unified_train_step 操作失败: %s", e)

            # [P793] 步级聚合 WeightSafety（阶段化第十片，已抽至 WeightSafetyP793Mixin）
            self._p793_step_weight_safety(engine, trained_count, total_loss)

            # [P595] 调度器观测钩子（配置门控 scheduler_hooks.enabled 默认关，零行为回归）：
            # 组件训练循环后调用各调度器决策函数，仅记录指标/驱动三态评估，不门控、不阻断训练。
            try:
                self._apply_scheduler_hooks(engine, global_step, component_losses)
            except Exception as _e:  # noqa: BLE001 — L8
                self._logger.debug("[P595] 调度器观测钩子降级: %s", str(_e)[:80])

            # [P879-13 续作] 真实训练路径世代提交：_apply_scheduler_hooks 之后、缓冲回写
            # （原 :1887）之前。闸门 commit_interval_steps=100（配置只读）/finite 校验/锁内
            # 完成；方法自带 L8 try/except，此处再包一层降级不阻断训练步。
            try:
                self._commit_real_path_generation(engine, global_step, total_loss, trained_count, component_losses)
            except Exception as _e_p87913:  # noqa: BLE001 — L8
                self._logger.debug("[P879-13续] 世代提交挂载降级: %s", str(_e_p87913)[:80])

            # [P481] 参数扩散：自研语言区表示 → 全脑弱区域（学习本能，默认开启）
            # 铁律（CODE_WIKI_CURRENT 17 / P401）：第三方权重默认禁用（版权合规+认知架构+轻量化）。
            # 本扩散扩散的是【自研语言区表示】（SelfAssemblingModel 实时自学习产出），
            # 学习是本能，默认开启。是否加载第三方权重种子由 pretrained.enabled 独立管控
            # （默认关，版权合规），与本题扩散解耦：种子关时 standard_hidden_states 天然是自研表示。
            # try/except 降级，零回归。
            try:
                from common.L3_0_base.config.config_router import load_yaml_config

                _pd_cfg = load_yaml_config("language_model_tree").get("parameter_diffusion", {})
                # [P507] 世代 MoE（独立于扩散间隔——真实训练节奏为启动热身 8 步，
                # 放扩散间隔(100)条件内则 gate 训练/统筹永远触发不到）：
                # ①认知统筹（损失 dict 含专家键 → 选 dominant 世代排加载候选最前）
                # ②gate 实时训练（每 gate_train_interval 步 + 批次含 input_ids——
                # 多专家前向批次 loss → gate 学"本批该用哪个时代专家"）
                # 异常零回归不影响扩散/收集路径。
                try:
                    from common.L4_0_engines.language.era_moe_gate import get_era_moe_gate
                    from common.L3_0_base.config.config_router import load_yaml_config as _lyc

                    # [P726] EraMoEGate 开关（unified_training.era_moe_gate.enabled）：
                    # light 装配专家前向全失败 + 循环重建=内存大头，关闭则不注册专家
                    # （注意：读取完整 unified_training 配置，勿复用 _mr_cfg=memory_reclaim 段）
                    _gate = None
                    if (_lyc("unified_training").get("era_moe_gate", {}) or {}).get("enabled", True):
                        _gate = get_era_moe_gate(config_path="configs/model/language_model_tree.yaml")
                    if _gate is not None and _gate.num_experts and component_losses:
                        _co = _gate.cognitive_orchestration(dict(component_losses))
                        if _co.get("dominant_expert"):
                            component_losses["era_moe_dominant"] = _co["dominant_expert"]
                    _ids = batch.get("input_ids")
                    _gti = max(
                        1,
                        int(
                            _pd_cfg.get("era_moe_gate", {}).get("gate_train_interval")
                            or _pd_cfg.get("diffusion_interval", 100)
                        ),
                    )
                    if _ids is not None and _gate is not None and _gate.num_experts and global_step % _gti == 0:
                        _gt = _gate.train_gate_from_batch(_ids, temperature=1.0, lr=0.05)
                        if _gt.get("applied") and _gt.get("expert_losses"):
                            _dom_e = min(_gt["expert_losses"], key=_gt["expert_losses"].get)
                            component_losses["era_moe_gate_train"] = round(float(_gt.get("gate_loss") or 0.0), 4)
                            component_losses["era_moe_best_expert"] = _dom_e
                    elif _ids is None and _gate is not None and _gate.num_experts and global_step % _gti == 0:
                        # [P507] 批次无语言 ids（感知缓冲批次）——gate 训练数据源独立：
                        # 合成语言序列回退（机制生效——gate 学会偏好；真实语言语义
                        # 待真实语言管道接入，登记待办）
                        import torch as _torch

                        _bsz = 4
                        if isinstance(batch, dict):
                            for _k in ("visual_features", "audio_features", "brain_state", "images"):
                                _v = batch.get(_k)
                                if isinstance(_v, _torch.Tensor) and _v.ndim > 0:
                                    _bsz = int(_v.shape[0])
                                    break
                        _syn_ids = _torch.randint(0, 1000, (_bsz, 64), dtype=_torch.long)
                        _gt = _gate.train_gate_from_batch(_syn_ids, temperature=1.0, lr=0.05)
                        if _gt.get("applied") and _gt.get("expert_losses"):
                            _dom_e = min(_gt["expert_losses"], key=_gt["expert_losses"].get)
                            component_losses["era_moe_gate_train"] = round(float(_gt.get("gate_loss") or 0.0), 4)
                            component_losses["era_moe_best_expert"] = _dom_e
                    elif global_step < 4 and not getattr(self, "_gate_diag_logged", False):
                        self._logger.info(
                            "[P507] gate训练跳过诊断: ids=%s num_experts=%d gti=%d step=%d",
                            type(_ids).__name__ if _ids is not None else "None",
                            getattr(_gate, "num_experts", 0),
                            _gti,
                            global_step,
                        )
                        self._gate_diag_logged = True
                except Exception as _ge:
                    # 零回归：gate 装配失败不影响原扩散/收集路径；
                    # 一次性打印真实异常（诊断 gate 为何未触发）
                    if global_step < 4 and not getattr(self, "_gate_err_logged", False):
                        self._logger.info("[P507] gate装配/训练异常: %r", _ge)
                        self._gate_err_logged = True
                # 学习本能：默认开启（扩散自研语言区表示）；pretrained.enabled 单独管第三方种子版权
                if _pd_cfg.get("enabled", True) and global_step % _pd_cfg.get("diffusion_interval", 100) == 0:
                    from common.L2_0_tools.modeling.weights.unified_weight_loader import get_unified_weight_loader

                    _uwl = get_unified_weight_loader()
                    _diff_eng = getattr(_uwl, "_diffusion_engine", None)
                    if _diff_eng is not None:
                        # 语义向量：优先用 P392 提取的 standard_hidden_states
                        _sem = batch.get("standard_hidden_states")
                        if _sem is None and getattr(engine, "_standard_language_model", None) is not None:
                            _sm = engine._standard_language_model
                            _emb = getattr(getattr(_sm, "layers", None), "get", lambda *a: None)("embedding")
                            _ids = batch.get("input_ids")
                            if _emb is not None and _ids is not None:
                                if not isinstance(_ids, torch.Tensor):
                                    _ids = torch.tensor(_ids, dtype=torch.long)
                                with torch.no_grad():
                                    _sem = _emb(_ids.to(next(_sm.parameters()).device))
                        if _sem is not None:
                            # 实际组件 id → 标准 region 名映射（P481/修复3）
                            _region_map = {
                                "cognitive_matrix_core": "cognitive_matrix",
                                "cognitive_matrix": "cognitive_matrix",
                                "multimodal_cognitive_matrix": "multimodal_alignment",
                                "multimodal_fusion": "multimodal_alignment",
                                "multimodal_alignment": "multimodal_alignment",
                                "unified_world_model": "world_model",
                                "simplified_world_model": "world_model",
                                "jepa_world_model": "world_model",
                                "world_model": "world_model",
                                "visual_spike_train": "visual_cortex",
                                "ttt_visual_encoder": "visual_cortex",
                                "visual_cortex": "visual_cortex",
                                "audio_encoder": "auditory_cortex",
                                "auditory_cortex": "auditory_cortex",
                            }
                            _components = getattr(engine, "_trainable_components", {})
                            _regions = {}
                            for _cn, _cc in _components.items():
                                _rn = _region_map.get(_cn)
                                if _rn and _rn not in _regions:
                                    _regions[_rn] = _cc
                            if _regions:
                                # [P847] 多语义流入训练循环（kill switch = parameter_diffusion.multi_stream.enabled）
                                # enabled=false（默认）→ 走原单源 diffuse_all，生产行为零变化（与 P846 对齐）。
                                # enabled=true → 惰性 apply_multi_stream_config(streams) 装配 per-(stream,region)
                                #   投影+门控，再从 batch["multi_semantic_streams"] 取真实多源 hidden states
                                #   调 diffuse_multi_stream。batch 无多源键时优雅降级回单源（零回归）。
                                _ms_cfg = _pd_cfg.get("multi_stream", {}) or {}
                                _ms_enabled = bool(_ms_cfg.get("enabled", False))
                                _ms_streams_raw = (
                                    batch.get("multi_semantic_streams") if isinstance(batch, dict) else None
                                )
                                _ms_tensors = {}
                                _d_losses = {}
                                if _ms_enabled:
                                    try:
                                        _streams_def = _ms_cfg.get("streams", {}) or {}
                                        if _streams_def and not getattr(_diff_eng, "source_streams", None):
                                            _diff_eng.apply_multi_stream_config(_streams_def)
                                        if _ms_streams_raw and isinstance(_ms_streams_raw, dict):
                                            _ms_tensors = {
                                                str(k): v
                                                for k, v in _ms_streams_raw.items()
                                                if isinstance(v, torch.Tensor) and v.ndim >= 2
                                            }
                                            if _ms_tensors:
                                                _d_losses = _diff_eng.diffuse_multi_stream(
                                                    _ms_tensors, _regions, step=global_step
                                                )
                                    except Exception as _mse:
                                        if global_step < 4 and not getattr(self, "_p847_ms_err_logged", False):
                                            self._logger.info("[P847] 多源扩散装配/前向异常(降级单源): %r", _mse)
                                            self._p847_ms_err_logged = True
                                if not _d_losses:
                                    _d_losses = _diff_eng.diffuse_all(_sem, _regions, step=global_step)
                                if _d_losses:
                                    # [P481修复] 扩散损失计入总损失 → 投影层/门控梯度流动 → 学习本能真正生效
                                    # 此前只用日志（伪扩散），投影/门控不学习；现按 diffusion_strength 加权累进 total_loss
                                    _diff_loss = sum(_d_losses.values())
                                    total_loss = total_loss + _diff_loss * float(_pd_cfg.get("diffusion_strength", 0.1))
                                    component_losses["parameter_diffusion"] = round(float(_diff_loss.item()), 4)
                                    if _ms_enabled and getattr(_diff_eng, "last_multi_diagnostics", None):
                                        _md = _diff_eng.last_multi_diagnostics
                                        component_losses["p847_monopoly"] = round(
                                            float(_md.get("monopoly_share", 0.0)), 4
                                        )
                                    self._logger.info(
                                        "[P481] 参数扩散: %d个脑区, 损失%.4f, multi_stream=%s",
                                        len(_d_losses),
                                        float(_diff_loss.item()),
                                        _ms_enabled and bool(_ms_tensors) if _ms_enabled else False,
                                    )
            except Exception as _pd_e:
                self._logger.debug("[P481] 参数扩散失败(降级): %s", str(_pd_e)[:80])

            # [P394] 计算多模态认知对齐损失
            if len(collected_hidden_states) >= 2:
                try:
                    import torch.nn.functional as F

                    # 按组件名分类：视觉/听觉/语言
                    visual_feats = None
                    language_feats = None
                    audio_feats = None

                    for name, hidden in collected_hidden_states.items():
                        name_lower = name.lower()
                        if "vision" in name_lower or "visual" in name_lower or "clip" in name_lower:
                            visual_feats = hidden
                        elif "language" in name_lower or "text" in name_lower or "llm" in name_lower:
                            language_feats = hidden
                        elif "audio" in name_lower or "whisper" in name_lower:
                            audio_feats = hidden

                    # 计算认知对齐损失（视觉↔语言、听觉↔语言）
                    # [P394 修复 2026-11-10] 原实现 audio_feats 赋值后从未使用
                    # （悬空变量）→ 听觉侧没有任何对齐项；同时把本段写成"已进
                    # 计算图会反向传播"，但本方法内无 backward，total_loss 只是
                    # 上报累加器。真实反向在 run_unified_step → _whole_brain_forward
                    # 的单一 loss（含 audio_align_weight 项）。此处修复为：
                    # 1) 听觉特征真正参与对齐计算并上报；2) 日志不再宣称反向。
                    _align_pairs = []
                    if visual_feats is not None and language_feats is not None:
                        _align_pairs.append(("vision_language", visual_feats, language_feats))
                    if audio_feats is not None and language_feats is not None:
                        _align_pairs.append(("audio_language", audio_feats, language_feats))

                    for _pair_name, _feat_a, _feat_b in _align_pairs:
                        a = _feat_a.reshape(_feat_a.shape[0], -1) if _feat_a.dim() > 1 else _feat_a.reshape(1, -1)
                        b = _feat_b.reshape(_feat_b.shape[0], -1) if _feat_b.dim() > 1 else _feat_b.reshape(1, -1)
                        min_d = min(a.shape[-1], b.shape[-1])
                        a = a[:, :min_d]
                        b = b[:, :min_d]

                        cog_mse = F.mse_loss(a, b)
                        cog_cos = 1.0 - F.cosine_similarity(a, b, dim=-1).mean()
                        cognitive_loss_val = 0.7 * cog_mse + 0.3 * cog_cos
                        # [P394修复] 认知损失权重从配置读，不要硬编码！
                        cog_weight = self._config.get("cognitive_loss_weight", 0.1)

                        total_loss = total_loss + cognitive_loss_val * cog_weight
                        component_losses[f"cognitive_alignment_{_pair_name}"] = round(
                            float(cognitive_loss_val.item()), 4
                        )
                        self._logger.info(
                            "[P394] 认知对齐(%s): %.4f (权重 %.2f, 仅统计上报——真正反向在 unified 全脑前向的单一 loss)",
                            _pair_name,
                            float(cognitive_loss_val.item()),
                            cog_weight,
                        )

                    if _align_pairs and not getattr(self, "_p394_scope_note_logged", False):
                        self._p394_scope_note_logged = True
                        self._logger.warning(
                            "[P394] 本段无 backward（unified_train_step 路径），"
                            "听觉/视觉对齐仅作监控指标；反向由 run_unified_step 的"
                            "全脑 loss 承担（含 audio_align_weight）。"
                        )
                except Exception as e:
                    self._logger.debug("[P394] 认知损失计算失败: %s", str(e)[:100])

            # [P363] 训练后写回缓冲区（阶段化第八片，已抽至 BufferWritebackP363Mixin）
            self._p363_writeback_to_buffer(data_buffer, batch)

            # [P439 2026-10-01] 世代/checkpoint 落盘钩子（阶段化第九片，已抽至 PersistHookP439Mixin）
            self._p439_persist_hook(engine, global_step, total_loss)

            # [P449 B1] 全脑神经活动流采集（阶段化第七片，已抽至 NeuralActivityP449Mixin）
            self._p449_collect_neural_activity(engine, batch, global_step, component_losses)

            # 更新步数
            self._current_step = global_step + 1

            # [P726] 内存回收间隔（持续运行防线）：CPU 训练无 empty_cache，
            # 靠 gc.collect 回收循环引用/中间张量引用，防长时间运行内存缓慢增长。
            # 配置 unified_training.memory_reclaim（enabled/every_n_steps，默认 200 步）
            try:
                if _mr_cfg.get("enabled", False):
                    _mr_every = int(_mr_cfg.get("every_n_steps", 200))
                    if _mr_every > 0 and self._current_step % _mr_every == 0:
                        import gc

                        _freed = gc.collect()
                        self._logger.info(
                            "[P726] 内存回收: step=%d gc.collect 释放 %d 对象", self._current_step, _freed
                        )
            except Exception as e:
                _logger.warning("unified_train_step 操作失败: %s", e)

            # ── [P768 三环] imagination 自发生成-比较-回灌闭环 ──
            # 每 imagination_loop_interval 步执行一次（默认 10 步），开销 ~10ms/次
            try:
                _mc = self._p774_resolve_matrix_core(engine) if hasattr(self, "_p774_resolve_matrix_core") else None
                if _mc is not None and hasattr(_mc, "p768_step_imagination_loop"):
                    _rv = batch.get("visual_features")
                    if _rv is None:
                        _rv = batch.get("vision")
                    _imag_metrics = _mc.p768_step_imagination_loop(
                        real_vision=_rv,
                        global_step=self._current_step,
                    )
                    # [P768三环] 统一可观测日志：无论 metrics 是否为空都输出状态
                    if _imag_metrics:
                        # 执行了：输出全部指标（单行汇总）
                        _parts = [f"{k}={v:.4f}" for k, v in _imag_metrics.items()]
                        self._logger.info("[P768三环] step=%d %s", self._current_step, " ".join(_parts))
                    else:
                        # 节流跳过或 real 缺失：输出降级状态
                        _rv_status = "has_real" if _rv is not None else "no_real"
                        self._logger.debug("[P768三环] step=%d 跳过(%s)", self._current_step, _rv_status)
            except Exception as _ie:
                self._logger.warning("[P768三环] 闭环失败（降级跳过）: %s", _ie)

            # [P866 P3+C] 步尾条件回收（P1006：判据改 RSS 差值字节 + offload top-N 大参数冻结模块）
            try:
                from common.L5_0_core.memory_governance import (
                    get_available_ram_gb as _avail_g,
                    get_process_rss_gb as _rss_g,
                )

                _free_p3, _low_p3 = _avail_g(), float(_mr_cfg.get("in_step_low_free_gb", 6.0))
                if _free_p3 is not None and _free_p3 < _low_p3:
                    import gc as _gc3

                    _rss0, _objs3 = _rss_g(), _gc3.collect()
                    _oc = _mr_cfg.get("offload_top") or {}
                    _n3, _min_b = int(_oc.get("n", 2)), int(_oc.get("min_param_bytes", 50_000_000))
                    _off_mb, _cand3 = 0.0, []
                    if _n3 > 0:
                        _eng3 = getattr(self, "_training_engine", None)
                        _comps3 = getattr(_eng3, "_trainable_components", {}) or {}
                        for _cn3, _cm3 in _comps3.items():
                            if not isinstance(_cm3, torch.nn.Module):
                                continue
                            _lb = getattr(_cm3, "liquid_bridge", None)
                            _ext = [getattr(_cm3, k, None) for k in ("_bound_upper", "_bound_lower")]
                            _bkeys = ("_bound_concept_storage", "_bound_matrix", "_bound_hardening")
                            _ext += [getattr(_lb, a, None) for a in _bkeys]
                            _skip = set(
                                id(p)
                                for m in _ext
                                if m is not None and hasattr(m, "parameters")
                                for p in m.parameters()
                            )
                            _b = sum(
                                p.numel() * p.element_size()
                                for p in _cm3.parameters()
                                if id(p) not in _skip and not p.requires_grad
                            )
                            if _b >= _min_b:
                                _cand3.append((_b, _cm3, _skip))
                        _cand3.sort(key=lambda t: -t[0])
                        for _b, _cm3, _skip in _cand3[:_n3]:
                            for p in _cm3.parameters():
                                if id(p) in _skip or p.requires_grad:
                                    continue
                                _mb = p.numel() * p.element_size() / 1048576.0
                                _off_mb += _mb
                                p.data = torch.empty(0)
                        _gc3.collect()
                    _d_mb = max(0.0, (_rss0 - _rss_g())) * 1024.0
                    _thr = float(_oc.get("min_effective_mb", 50.0))
                    # [P720 诚实性修复] 候选集为空 = offload 结构性 no-op（训练参数全为
                    # requires_grad=True，冻结参数未达 min_param_bytes）。此时 gc.collect 的
                    # rss_delta 不能包装成 reclaim_ok——它只是 P726 例行 gc，不是 offload 回收。
                    if _n3 > 0 and len(_cand3) == 0:
                        _tag = "no_op_offload_empty"
                    else:
                        _tag = "reclaim_ineffective" if _d_mb < _thr else "reclaim_ok"
                    self._logger.info(
                        "[P866-P3] %s: free=%.2fGB<%.1f gc_objs=%d rss_delta=%.1fMB "
                        "offload_targets=%d offload=%.1fMB (step=%d)",
                        _tag,
                        _free_p3,
                        _low_p3,
                        _objs3,
                        _d_mb,
                        min(_n3, len(_cand3)) if _n3 > 0 else 0,
                        _off_mb,
                        self._current_step,
                    )
            except Exception as e:
                _logger.warning("unified_train_step 操作失败: %s", e)

            # [P720] 步级内存遥测 + 归位三连（配置化，默认关闭）
            # (1) E1 判据：活张量 nbytes 是否随步增长（区分真持有 vs arena 不归还 OS）；
            # (2) 步尾归位三连：empty_cache + msvcrt._heapmin + SetProcessWorkingSetSize(-1,-1)，
            #     测前后 WS/PrivateCommit 差值与 rec_cost（步耗时代价）。
            try:
                _ptel = (_mr_cfg.get("step_telemetry") or {}) if _mr_cfg else {}
                _prec = (_mr_cfg.get("allocator_reclaim") or {}) if _mr_cfg else {}
                _tel_on = bool(_ptel.get("enabled", False))
                _rec_on = bool(_prec.get("enabled", False))
                if _tel_on or _rec_on:
                    import gc as _gc720
                    import psutil as _ps720

                    _p720 = _ps720.Process()
                    _mi0 = _p720.memory_info()
                    _ws_before = _mi0.rss / 1048576.0
                    _vc_before = _mi0.vms / 1048576.0
                    _live_mb = -1.0
                    if _tel_on:
                        _b = 0
                        for _o in _gc720.get_objects():
                            try:
                                if isinstance(_o, torch.Tensor):
                                    _b += _o.numel() * _o.element_size()
                            except Exception as e:
                                _logger.warning("unified_train_step 操作失败: %s", e)
                        _live_mb = _b / 1048576.0
                    _xpu_alloc = -1.0
                    _xpu_resv = -1.0
                    try:
                        if hasattr(torch, "xpu") and torch.xpu.is_available():
                            _xpu_alloc = torch.xpu.memory_allocated() / 1048576.0
                            _xpu_resv = torch.xpu.memory_reserved() / 1048576.0
                    except Exception as e:
                        _logger.warning("unified_train_step 操作失败: %s", e)
                    try:
                        from common.L3_0_base.os_abstraction import win32_ctypes as _w32_720

                        _st720 = _w32_720.mem_status()
                        _free720 = (
                            (_st720[1] / (1024**3)) if _st720 else (_ps720.virtual_memory().available / (1024**3))
                        )
                    except Exception:
                        _free720 = _ps720.virtual_memory().available / (1024**3)
                    _reclaim_log = ""
                    if _rec_on:
                        _t_rec0 = _t0.time()
                        try:
                            if (
                                _prec.get("empty_cache_xpu", True)
                                and hasattr(torch, "xpu")
                                and torch.xpu.is_available()
                            ):
                                torch.xpu.empty_cache()
                        except Exception as e:
                            _logger.warning("unified_train_step 操作失败: %s", e)
                        try:
                            if _prec.get("heapmin", True) and os.name == "nt":
                                import ctypes as _ct720

                                _ct720.CDLL("msvcrt")._heapmin()
                        except Exception as e:
                            _logger.warning("unified_train_step 操作失败: %s", e)
                        try:
                            if _prec.get("trim_working_set", True) and os.name == "nt":
                                import ctypes as _ct720b
                                from ctypes import wintypes as _wt720

                                _k32 = _ct720b.windll.kernel32
                                _k32.GetCurrentProcess.restype = _wt720.HANDLE
                                _k32.SetProcessWorkingSetSize.argtypes = (
                                    _wt720.HANDLE,
                                    _ct720b.c_size_t,
                                    _ct720b.c_size_t,
                                )
                                _h720 = _k32.GetCurrentProcess()
                                _trim_ws = _ct720b.c_size_t(-1).value
                                _k32.SetProcessWorkingSetSize(_h720, _trim_ws, _trim_ws)
                        except Exception as e:
                            _logger.warning("unified_train_step 操作失败: %s", e)
                        _t_rec1 = _t0.time()
                        _mi1 = _p720.memory_info()
                        _reclaim_log = " reclaim: dWS=%.1fMB dCommit=%.1fMB rec_cost=%.3fs" % (
                            _ws_before - _mi1.rss / 1048576.0,
                            _vc_before - _mi1.vms / 1048576.0,
                            _t_rec1 - _t_rec0,
                        )
                    _step_wall = _t0.time() - _step_t0
                    self._logger.info(
                        "[P720-T] step=%d ws=%.1fMB commit=%.1fMB live_tensors=%.1fMB "
                        "xpu_alloc=%.1fMB xpu_resv=%.1fMB free=%.2fGB step_wall=%.2fs%s",
                        self._current_step,
                        _ws_before,
                        _vc_before,
                        _live_mb,
                        _xpu_alloc,
                        _xpu_resv,
                        _free720,
                        _step_wall,
                        _reclaim_log,
                    )
            except Exception as e:
                _logger.warning("unified_train_step 操作失败: %s", e)

            # [P72/ss_fix3] holdout 闸门判定点：真实 holdout 候选指标尚未接入 → skipped，
            # 不伪造指标/不默认通过；评估模型接入后把候选指标传入 _p72_holdout_judge。
            try:
                _holdout_report = self._p72_holdout_judge(batch)
            except Exception as _he72:  # noqa: BLE001
                _holdout_report = {"enabled": False,
                                   "reason": f"judge 调用失败: {str(_he72)[:80]}"}

            return {
                "trained_components": trained_count,
                "total_loss": round(total_loss, 4),
                "step": self._current_step,
                "status": "ok",
                "component_losses": component_losses,
                "buffer_size": len(data_buffer) if data_buffer else 0,
                "holdout_report": _holdout_report,
            }
        except Exception as e:
            self._logger.error("[P299] 训练步失败: %s", str(e)[:200])
            return {"error": "train_step_failed: " + str(e)[:100], "step": getattr(delegate, "_train_steps", 0)}

    def _start_neural_train_scheduler(self, interval_s: float = 8.0):
        """[P563] 神经训练调度器：数据驱动轻量单组件训练（真实感知数据入缓冲才训）。

        16GB 内存约束：不调 unified_train_step 全量 80 组件（实测 1GB→16GB 卡死），
        收敛为五感知模态各自轻量 train_step（前向+loss，毫秒级）。
        全脑框架完善后回归 unified_train_step 统一训练。
        """
        import threading
        import time as _time

        try:
            interval_s = float(interval_s)
        except Exception:
            interval_s = 8.0
        if getattr(self, "_neural_scheduler_started", False):
            return
        import torch as _torch

        def _tick():
            # 轻量感知训练计数（每模态独立计步）
            _audio_step = [0]
            _vision_step = [0]
            _touch_step = [0]
            _wifi_step = [0]
            _vision_skip = [0]  # [P563] 虚拟模式累计跳过计数（视觉训练步）
            # [P879-14] 跨模态对齐：跨分支共享真实帧/真实 mel 句柄 + 对齐计步/节拍
            _chw = None
            _mel = None
            _align_step = [0]
            _beat = [0]
            while True:
                try:
                    _time.sleep(interval_s)
                    _beat[0] += 1  # [P879-14] 对齐分支每 2 拍一次
                    # [P644] 数据缓冲：统一走模块级共享单例（此前 fresh=buffer B 致分裂），
                    # 强制 get_shared_data_buffer() 使 P563 hw 样本也进 A、采样即命中。
                    from common.L4_0_engines.training.whole_brain.whole_brain_data_buffer import get_shared_data_buffer

                    db = get_shared_data_buffer()
                    self._data_buffer = db

                    # ── ① 听觉：感知循环真实环境音（AUDIO_PERCEPTION 缓冲）→ mel → 训练 ──
                    try:
                        from common.L4_0_engines.cognitive.perception.loops.audio import AUDIO_PERCEPTION

                        _buf = getattr(AUDIO_PERCEPTION, "_pool_audio_buffer", None) or getattr(
                            AUDIO_PERCEPTION, "_audio_buffer", None
                        )
                        enc = getattr(self, "audio_encoder", None)
                        if _buf and enc is not None:
                            wav = _buf[-1]
                            if wav is not None and len(wav) >= 1600:  # 至少 ~0.1s 真实环境音
                                mel = enc._waveform_to_mel(wav)
                                if mel.dim() == 2:
                                    mel = mel.unsqueeze(0)
                                _mel = mel  # [P879-14] 供音义对齐分支复用真实环境音
                                _audio_step[0] += 1
                                # [P1004] 改纯观测：本线程直调 train_step 不 backward/不 step，
                                # 名义上的"训练步"实为前向读数（权重不动）。包 no_grad 截断
                                # 计算图，避免与统一优化器重复建图；真训练由统一主回路承担。
                                try:
                                    with _torch.no_grad():
                                        _r = enc.train_step({"audio": mel}, _audio_step[0])
                                        _loss = getattr(_r, "loss", None)
                                        _loss_v = float(_loss.item()) if hasattr(_loss, "item") else float(_loss or 0.0)
                                except Exception as _ae2:  # noqa: BLE001
                                    _loss_v = float("nan")
                                if _audio_step[0] % 10 == 0:
                                    self._logger.info(
                                        "[P1004] 听觉观测(no_grad): step=%d loss=%.4f (真实环境音; 真训练走统一优化器)",
                                        _audio_step[0],
                                        _loss_v,
                                    )
                    except Exception as _ae:
                        self._logger.debug("[P563] 听觉感知跳过: %s", str(_ae)[:80])

                    # ── ② 视觉：真实摄像头帧；虚拟模式放行真实屏幕截图(P761槽)/配置本地图像 ──
                    try:
                        from common.L4_0_engines.vision.sources.camera_eye import CAMERA_EYE

                        v_enc = getattr(self, "vision_encoder", None)
                        # [P563 禁假红线 L6] 虚拟模式门控保持：_frame_buffer 内为虚拟/订阅
                        # 合成帧，禁止冒充真实摄像头帧喂养训练。本次仅新增"真实采集源"放行：
                        # P761 后台桌面截图预编码槽（capture_screen 真实截屏，非合成）或配置
                        # 显式开启的本地图像目录真实文件；randn/噪声/合成帧一律不进入（禁假不变）。
                        # [P363] 开关/新鲜度/目录走 perception.p563_vision_real_source 配置。
                        _chw = None  # (3,64,64) float32 归一化 CHW 张量（真实源）
                        _src_label = None  # camera|screen_frame|local_image_dir（如实标注）
                        _src_note = ""
                        _cam_ts = 0.0  # [R8-B2] 摄像头帧时间戳（新鲜度/去重/打标基准，0=无元数据）
                        if getattr(CAMERA_EYE, "_virtual_mode", True):
                            _vs_cfg = {}
                            try:
                                from common.L1_0_definitions.constants.path_constants import config_get as _sys_cfg

                                _vs_cfg = _sys_cfg("perception", "p563_vision_real_source", default={}) or {}
                            except Exception as e:
                                _logger.warning("_tick 操作失败: %s", e)
                            _vs_enabled = bool(_vs_cfg.get("enabled", True))
                            _vs_max_age = float(_vs_cfg.get("precook_max_age_s", 5.0))
                            # ① 优先：P761 真实屏幕截图预编码槽（后台已截屏+64x64归一化）
                            if _vs_enabled:
                                _slot = None
                                try:
                                    _slot = CAMERA_EYE.get_p761_precook(max_age_s=_vs_max_age)
                                except Exception as _e761:
                                    self._logger.debug("[P563] P761槽读取失败: %s", str(_e761)[:80])
                                if _slot is not None:
                                    try:
                                        import numpy as _np_vs

                                        _raw = _slot.get("images")
                                        if hasattr(_raw, "detach"):
                                            _arr = _raw.detach().cpu().numpy()
                                        else:
                                            _arr = _np_vs.asarray(_raw, dtype=_np_vs.float32)
                                        if _arr.ndim == 4:
                                            _arr = _arr[0]
                                        _chw = _torch.from_numpy(_np_vs.ascontiguousarray(_arr, dtype=_np_vs.float32))
                                        _src_label = "screen_frame"
                                        _src_note = "真实屏幕帧"
                                    except Exception as _e761b:
                                        self._logger.debug("[P563] P761槽帧解析失败: %s", str(_e761b)[:80])
                                        _chw = None
                            # ② 可选兜底：配置显式开启的本地图像目录真实文件（默认空目录=关闭）
                            if _chw is None and _vs_enabled:
                                _vs_local_dir = str(_vs_cfg.get("local_image_dir", "") or "").strip()
                                if _vs_local_dir:
                                    try:
                                        import os as _os_vs
                                        from common.L5_0_core.path_canon import path_canon
                                        from PIL import Image as _PIL_vs
                                        import numpy as _np_vs2

                                        _d = path_canon.canonicalize(_vs_local_dir)
                                        _exts = tuple(
                                            e.lower()
                                            for e in (_vs_cfg.get("local_image_ext") or ["png", "jpg", "jpeg", "bmp"])
                                        )
                                        _files = [
                                            f for f in _os_vs.listdir(_d) if f.lower().rsplit(".", 1)[-1] in _exts
                                        ]
                                        if _files:
                                            _cur = int(getattr(self, "_p563_local_img_cursor", 0)) % len(_files)
                                            self._p563_local_img_cursor = _cur + 1
                                            _im = (
                                                _PIL_vs.open(_os_vs.path.join(_d, _files[_cur]))
                                                .convert("RGB")
                                                .resize((64, 64))
                                            )
                                            _arr = _np_vs2.asarray(_im, dtype=_np_vs2.float32) / 255.0
                                            _chw = _torch.from_numpy(
                                                _np_vs2.ascontiguousarray(
                                                    _np_vs2.transpose(_arr, (2, 0, 1)), dtype=_np_vs2.float32
                                                )
                                            )
                                            _src_label = "local_image_dir"
                                            _src_note = "本地图像"
                                    except Exception as _eld:
                                        self._logger.debug("[P563] 本地图像源跳过: %s", str(_eld)[:80])
                            # [R8-B 2026-10-27] 真实摄像头缓冲最高优先级（放最后，覆盖前源）：
                            # RTSP 帧持续推入 CAMERA_EYE._frame_buffer（camera/rgb 订阅，
                            # 禁假闸门豁免），配置开关 prefer_camera_buffer=true 后 P563 视觉步
                            # 吃真实摄像头帧（复用物理分支归一化逻辑，零新管线）。
                            if _vs_enabled and _vs_cfg.get("prefer_camera_buffer"):
                                # [R8-B2] 摄像头帧元数据：时间戳（新鲜度闸基准）+ 来源
                                # （写侧 camera_eye._on_pool_frame 同锁记录；无元数据=旧代码
                                # 或从未写帧，按不新鲜处理，回退屏幕帧）
                                _cam_ts = float(getattr(CAMERA_EYE, "_frame_ts", 0.0) or 0.0)
                                _cam_src = str(getattr(CAMERA_EYE, "_frame_source", "") or "")
                                # [R8-B2] 新鲜度闸：沿用 P761 桌面路径 precook_max_age_s=5s
                                # 既有惯例（非拍脑袋）——RTSP 断流/陈旧帧不喂训练（帧龄超限
                                # 视为残留旧帧，回退屏幕帧）。live 流 12fps 帧龄恒 ≤~0.1s。
                                _cam_max_age = float(_vs_cfg.get("camera_frame_max_age_s", 5.0))
                                _cam_age = (_time.time() - _cam_ts) if _cam_ts > 0 else 999.0
                                _frame_buf = getattr(CAMERA_EYE, "_frame_buffer", None)
                                if _frame_buf is None:
                                    # 断流警示：配置要求摄像头帧但缓冲为空 → 回退屏幕帧并明示
                                    self._logger.info(
                                        "[R8-B] prefer_camera_buffer: 缓冲为空，回退屏幕帧（RTSP 可能断流）"
                                    )
                                elif _cam_age > _cam_max_age:
                                    # 陈旧帧回退（诚实记录，不喂过期帧训练）
                                    self._logger.info(
                                        "[R8-B2] prefer_camera_buffer: 缓冲帧过期 (age=%.1fs>%.1fs src=%s)，回退屏幕帧",
                                        _cam_age,
                                        _cam_max_age,
                                        _cam_src or "(无ts)",
                                    )
                                elif _cam_ts > 0 and _cam_ts == float(getattr(self, "_p563_last_cam_ts", 0.0) or 0.0):
                                    # [R8-B2] 帧去重：与上轮同一帧（RTSP 断流后缓冲静止）
                                    # → 跳过摄像头取帧，防准重复样本重复梯度
                                    self._logger.debug(
                                        "[R8-B2] prefer_camera_buffer: 帧未更新(ts=%.3f)，跳过本轮摄像头取帧", _cam_ts
                                    )
                                elif _frame_buf is not None and hasattr(_frame_buf, "shape") and _frame_buf.size > 0:
                                    import numpy as _np_vb
                                    import torch.nn.functional as _F_vb

                                    _tb = _torch.from_numpy(_np_vb.asarray(_frame_buf, dtype=_np_vb.float32))
                                    if _tb.dim() == 3 and _tb.shape[-1] in (1, 3):
                                        _tb = _tb.permute(2, 0, 1)
                                    if _tb.dim() == 3 and _tb.shape[0] in (1, 3):
                                        _tb = _tb / 255.0 if float(_tb.max()) > 1.0 else _tb
                                        _tb = _F_vb.interpolate(
                                            _tb.unsqueeze(0), size=(64, 64), mode="bilinear", align_corners=False
                                        ).squeeze(0)
                                        _chw = _tb
                                        _src_label = "camera"
                                        _src_note = "真实摄像头帧"
                                        # [R8-B2] 记录本帧 ts 供下轮去重判定
                                        self._p563_last_cam_ts = _cam_ts
                            # 虚拟模式且无真实源 → 保持原累计跳过（fail-closed，不产假帧）
                            if _chw is None:
                                _vision_skip[0] += 1
                                if _vision_skip[0] % _P563_VIRTUAL_SKIP_LOG_EVERY == 0:
                                    self._logger.info("[P563] 视觉训练跳过: 虚拟模式（累计跳过=%d）", _vision_skip[0])
                        else:
                            # 物理摄像头帧：原 numpy 归一化/插值路径（保持不变）
                            # [R8-B2] 同步记录帧元数据（供 frame_age_s 打标；新鲜度/去重
                            # 闸暂不应用于物理分支——当前运行 virtual_mode=True 下不可达，
                            # 留待真实本地摄像头接入时按同一参数套用）
                            _cam_ts = float(getattr(CAMERA_EYE, "_frame_ts", 0.0) or 0.0)
                            frame = getattr(CAMERA_EYE, "_frame_buffer", None)
                            if frame is not None and hasattr(frame, "shape") and frame.size > 0:
                                import numpy as np
                                import torch.nn.functional as F

                                t = _torch.from_numpy(np.asarray(frame, dtype=np.float32))
                                if t.dim() == 3 and t.shape[-1] in (1, 3):
                                    t = t.permute(2, 0, 1)
                                if t.dim() == 3 and t.shape[0] in (1, 3):
                                    t = t / 255.0 if float(t.max()) > 1.0 else t
                                    t = F.interpolate(
                                        t.unsqueeze(0), size=(64, 64), mode="bilinear", align_corners=False
                                    ).squeeze(0)
                                    _chw = t
                                    _src_label = "camera"
                                    _src_note = "真实摄像头帧"
                        if _chw is not None and v_enc is not None:
                            img_flat = _chw.reshape(1, -1)
                            # [P871-4 数据契约] 追加 images 原始图像键（CHW (3,64,64)）——
                            # 主统一 batch 采样（P627 keys=['image_flat','source','touch_flat']）
                            # 带原始帧，融合层有真实输入；source 如实标注真实来源，real=True。
                            # [R8-B2] 打标：rotating（云台转动窗口真实状态，仅摄像头源有效）/
                            # frame_age_s（摄像头帧实测年龄，非摄像头源=None）——下游按
                            # source/rotating 过滤批次，区分稳定观测帧与转动帧（可观测性）。
                            _rot_v = False
                            try:
                                from common.L0_0_adapters.hardware.backend.variants.camera_ptz_executor import (
                                    ptz_moving_now,
                                )

                                _rot_v = bool(ptz_moving_now())
                            except Exception as e:
                                _logger.warning("_tick 操作失败: %s", e)  # L8 降级：打标缺失不影响训练写入
                            db.add(
                                {
                                    "image_flat": img_flat,
                                    "images": _chw,
                                    "source": _src_label or "visual_perception",
                                    "real": True,
                                    "rotating": bool(_rot_v and _src_label == "camera"),
                                    "frame_age_s": (
                                        round(_time.time() - _cam_ts, 2)
                                        if _src_label == "camera" and _cam_ts > 0
                                        else None
                                    ),
                                }
                            )
                            _vision_step[0] += 1
                            try:
                                # [P563 方案A] tick 仅前向观测：no_grad 包裹，不 backward、
                                # 不 step——视觉梯度由主循环统一优化器应用（P145 禁独立 backward）。
                                with _torch.no_grad():
                                    _rv = v_enc.train_step({"image_flat": img_flat}, _vision_step[0])
                                    _lv = float(getattr(_rv, "loss", 0.0).item())
                                if _vision_step[0] % 10 == 0:
                                    # [P1004] 可验证来源三元组 src/ts/age，弃用硬编码
                                    # "真实摄像头帧"。只有本帧确由本次摄像头采集（过新鲜度闸
                                    # + 帧去重，_src_label=camera 且 ts>0）才标 real-cam；
                                    # 桌面截屏/本地图显式标 screen-frame/local-img，不冒充
                                    # 摄像头帧；age=-1 表示该源无摄像头时间戳。
                                    if _src_label == "camera" and _cam_ts > 0:
                                        _obs_src = "real-cam"
                                        _obs_age = _time.time() - _cam_ts
                                    elif _src_label == "screen_frame":
                                        _obs_src = "screen-frame"
                                        _obs_age = -1.0
                                    elif _src_label == "local_image_dir":
                                        _obs_src = "local-img"
                                        _obs_age = -1.0
                                    else:
                                        _obs_src = str(_src_label or "none")
                                        _obs_age = -1.0
                                    self._logger.info(
                                        "[P1004] 视觉观测(no_grad): step=%d loss=%.4f src=%s ts=%.3f age=%.2fs (非独立训练步，梯度走统一优化器)",
                                        _vision_step[0],
                                        _lv,
                                        _obs_src,
                                        float(_cam_ts or 0.0),
                                        _obs_age,
                                    )
                            except Exception as _ve:
                                self._logger.debug("[P563] 视觉观测跳过: %s", str(_ve)[:80])
                    except Exception as _e2:
                        self._logger.debug("[P563] 视觉感知跳过: %s", str(_e2)[:80])

                    # ── ③ 触觉：笔记本触摸板真实光标轨迹（ctypes 原生，无依赖）──
                    try:
                        import ctypes

                        _user32 = ctypes.windll.user32
                        t_enc = getattr(self, "touch_encoder", None)
                        if t_enc is not None:

                            class _POINT(ctypes.Structure):
                                _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

                            _pt = _POINT()
                            if _user32.GetCursorPos(ctypes.byref(_pt)):
                                _sx = max(1, _user32.GetSystemMetrics(0))
                                _sy = max(1, _user32.GetSystemMetrics(1))
                                _traj = list(getattr(self, "_touch_traj", []))
                                _traj.append((_pt.x / _sx, _pt.y / _sy))
                                if len(_traj) > 16:
                                    _traj = _traj[-16:]
                                self._touch_traj = _traj
                                if len(_traj) >= 2:  # 有实际移动才训练（静止不重复注入）
                                    _pad = [(0.5, 0.5)] * (16 - len(_traj)) + _traj
                                    _tf = _torch.as_tensor(_pad, dtype=_torch.float32).reshape(1, -1)
                                    db.add({"touch_flat": _tf, "source": "touch_perception", "real": True})
                                    _touch_step[0] += 1
                                    try:
                                        # [P1004] 改纯观测：本线程不 backward/不 step，
                                        # no_grad 截断计算图，真训练由统一主回路承担。
                                        with _torch.no_grad():
                                            _rt = t_enc.train_step({"touch_flat": _tf}, _touch_step[0])
                                            _lt = float(getattr(_rt, "loss", 0.0).item())
                                        if _touch_step[0] % 10 == 0:
                                            self._logger.info(
                                                "[P1004] 触觉观测(no_grad): step=%d loss=%.4f (真实触摸板轨迹; 真训练走统一优化器)",
                                                _touch_step[0],
                                                _lt,
                                            )
                                    except Exception as _te:
                                        self._logger.debug("[P563] 触觉观测跳过: %s", str(_te)[:80])
                    except Exception as _tfe:
                        self._logger.debug("[P563] 触觉感知跳过: %s", str(_tfe)[:80])

                    # ── ④ WiFi 波段：真实 RSSI（netsh wlan，Windows 原生）──
                    try:
                        import subprocess

                        w_enc = getattr(self, "wifi_encoder", None)
                        if w_enc is not None:
                            _cf = getattr(
                                subprocess, "CREATE_NO_WINDOW", 0
                            )  # [P879] 弹窗治理延续：P563 tick 内 netsh 不弹控制台窗
                            _r = subprocess.run(
                                ["netsh", "wlan", "show", "interfaces"],
                                capture_output=True,
                                text=True,
                                timeout=5,
                                creationflags=_cf,
                            )
                            _sig = None
                            for _line in _r.stdout.splitlines():
                                if "信号" in _line or "Signal" in _line:
                                    _part = _line.split(":")[-1].replace("%", "").strip()
                                    try:
                                        _sig = float(_part)
                                    except ValueError:
                                        _sig = None
                                    if _sig is not None:
                                        break
                            if _sig is not None:
                                _v = _torch.full((1, 64), max(0.0, min(1.0, _sig / 100.0)), dtype=_torch.float32)
                                db.add({"wifi_csi": _v, "source": "band_perception", "real": True})
                                _wifi_step[0] += 1
                                try:
                                    _rw = w_enc.train_step({"wifi_csi": _v}, _wifi_step[0])
                                    _lw = float(getattr(_rw, "loss", 0.0).item())
                                    if _wifi_step[0] % 10 == 0:
                                        self._logger.info(
                                            "[P563] WiFi训练步: step=%d loss=%.4f (真实RSSI)", _wifi_step[0], _lw
                                        )
                                except Exception as _we:
                                    self._logger.debug("[P563] WiFi训练跳过: %s", str(_we)[:80])
                    except Exception as _wfe:
                        self._logger.debug("[P563] WiFi感知跳过: %s", str(_wfe)[:80])

                    # ── ⑤ [P879-14] 跨模态对齐：真实屏幕帧↔真实语料(图文) /
                    #    真实环境音↔真实语料(音义)。每 2 拍一次；组件 InfoNCE 要求
                    #    B≥2（单样本无负样本，组件自身 paired=False 拒单样本），故各
                    #    维护长度 4 的真实样本队列，攒满才训练（不复制单样本伪造配对）。
                    # [P911] no_grad 已移除：组件 train_step loss 带 grad_fn 返统一引擎
                    #    backward（P145 禁 tick 独立 backward/step）；主遍历路径为主，
                    #    tick 配对路径为辅（B=4 多负样本）；缺侧/未攒满静默跳过。──
                    try:
                        self._p879_14_tick_assemble()
                        _inst = getattr(self, "_p879_14_align_inst", None) or {}
                        # 每拍留存最近一次真实采集帧/环境音。图文走独立取帧
                        # （_p879_14_grab_real_frame：P761 槽/capture_screen 兜底），
                        # 不依赖 P563 方案A 视觉分支的 _chw 变量（方案A 在途重构
                        # 改变量名/时机即断链）；音义复用听觉分支 mel（已稳定）。
                        # 留存最近真实像素/真实音频，非合成、不 randn，供偶数拍攒对。
                        _vf = self._p879_14_grab_real_frame()
                        if _vf is not None:
                            self._p879_14_last_va_frame = _vf.detach()
                        if _mel is not None:
                            self._p879_14_last_na_mel = _mel.detach()
                        if _beat[0] % 2 == 0:
                            _align_step[0] += 1
                            # 图文对齐：最近真实屏幕帧 + P873 真实语料字袋，2 样本队列
                            _va = _inst.get("neuro_visual_alignment")
                            _lf = getattr(self, "_p879_14_last_va_frame", None)
                            if _va is not None and _lf is not None:
                                _tv = self._p879_14_next_corpus_vec(128)
                                if _tv is not None:
                                    try:
                                        _vq = list(getattr(self, "_p879_14_va_q", []))
                                        _frame = _lf if _lf.dim() == 3 else _lf.squeeze(0)
                                        _vq.append((_frame, _tv.detach()))
                                        # [P912] B 4→8 多负样本（P911 §10.4 候选②：
                                        # B=4 负样本仅 3 个信号弱致 J1 严格阈值未达；
                                        # 此处为 _p879_14 攒对字面量，无配置读取通路，
                                        # 按 P363 例外最小化字面改动并注释 P912 引用）
                                        _vq = _vq[-8:]
                                        if len(_vq) >= 8:
                                            # [P911] 移除 no_grad 包裹（R8-C 根因①：
                                            # 注释声称"梯度归主循环"与 no_grad 截断自相矛盾；
                                            # 组件 loss 返统一引擎 backward，P145 不独立 backward）
                                            _imgs = _torch.stack([x[0] for x in _vq])
                                            _txts = _torch.cat([x[1] for x in _vq], dim=0)
                                            _rv = _va.train_step(
                                                {"images": _imgs, "text_features": _txts}, _align_step[0]
                                            )
                                            _lv = float(getattr(_rv, "loss", 0.0).item())
                                            self._p879_14_va_q = []  # 攒满即清，取新鲜对
                                            if _rv.metrics.get("paired"):
                                                if _align_step[0] % 10 == 0:
                                                    self._logger.info(
                                                        "[P879-14] 图文对齐训练步: step=%d loss=%.4f (真实配对)",
                                                        _align_step[0],
                                                        _lv,
                                                    )
                                            else:
                                                self._logger.debug(
                                                    "[P879-14] 图文对齐降级: %s", _rv.metrics.get("skip_reason")
                                                )
                                        else:
                                            self._p879_14_va_q = _vq
                                    except Exception as _ave:
                                        self._logger.debug("[P879-14] 图文对齐跳过: %s", str(_ave)[:80])
                            # 音义对齐：最近真实环境音 mel（确定性均值池化到 128）+ 真实语料
                            _na = _inst.get("neuro_align")
                            _lm = getattr(self, "_p879_14_last_na_mel", None)
                            if _na is not None and _lm is not None:
                                _sv = self._p879_14_next_corpus_vec(128)
                                if _sv is not None:
                                    try:
                                        _m = _lm.detach()
                                        if _m.dim() == 3:
                                            _m = _m.mean(dim=-1)
                                        _m = _m.reshape(-1)
                                        if _m.numel() >= 128:
                                            _m = _m[:128]
                                        else:
                                            _m = _torch.nn.functional.pad(_m, (0, 128 - int(_m.numel())))
                                        _aq = list(getattr(self, "_p879_14_na_q", []))
                                        _aq.append((_m, _sv.detach()))
                                        # [P912] B 4→8 多负样本（同图文队列，见上注释）
                                        _aq = _aq[-8:]
                                        if len(_aq) >= 8:
                                            # [P911] 移除 no_grad 包裹（R8-C 根因①：
                                            # 注释声称"梯度归主循环"与 no_grad 截断自相矛盾；
                                            # 组件 loss 返统一引擎 backward，P145 不独立 backward）
                                            _aud = _torch.stack([x[0] for x in _aq])
                                            _sem = _torch.cat([x[1] for x in _aq], dim=0)
                                            _ra = _na.train_step(
                                                {"audio_features": _aud, "brain_state": _sem}, _align_step[0]
                                            )
                                            _la = float(getattr(_ra, "loss", 0.0).item())
                                            self._p879_14_na_q = []
                                            if _ra.metrics.get("paired"):
                                                if _align_step[0] % 10 == 0:
                                                    self._logger.info(
                                                        "[P879-14] 音义对齐训练步: step=%d loss=%.4f (真实配对)",
                                                        _align_step[0],
                                                        _la,
                                                    )
                                            else:
                                                self._logger.debug(
                                                    "[P879-14] 音义对齐降级: %s", _ra.metrics.get("skip_reason")
                                                )
                                        else:
                                            self._p879_14_na_q = _aq
                                    except Exception as _nae:
                                        self._logger.debug("[P879-14] 音义对齐跳过: %s", str(_nae)[:80])
                    except Exception as _alx:
                        self._logger.debug("[P879-14] 对齐分支异常: %s", str(_alx)[:80])

                except Exception as e:
                    self._logger.warning("[P563] 训练tick异常: %s", str(e)[:150])

        # [P879-14] tick 启动即幂等装配对齐组件（引擎未建则直例化兜底，不阻断调度器）
        try:
            self._p879_14_tick_assemble()
        except Exception as _sa:
            self._logger.debug("[P879-14] tick 启动装配跳过: %s", str(_sa)[:80])

        t = threading.Thread(target=_tick, daemon=True, name="neural-train-scheduler")
        t.start()
        self._neural_scheduler_started = True
        self._logger.info(
            "[P563] 神经训练循环已挂载（数据驱动，间隔=%.1fs，四感知模态：听觉/视觉/触觉/WiFi）", interval_s
        )
