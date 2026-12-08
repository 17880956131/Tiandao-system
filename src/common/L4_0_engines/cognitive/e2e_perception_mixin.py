# -*- coding: utf-8 -*-
"""
E2E 语言桥感知编码器 Mixin — P168 代码长度治理提取

从 e2e_language_bridge.py 提取的感知编码器相关方法：
  - _init_perception_encoders
  - _percept_search_dirs
  - _load_percept_checkpoint
  - _apply_sd_to_module

依赖：self.d_model / self._percept_encoders / self._activation / self._percept_autonomy_cfg
     模块级常量 PERCEPT_SPIKE_DIM / PERCEPT_SPIKE_STEPS（主类定义，Mixin 运行时访问）
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import torch
from typing import Any, Optional

from common.L1_0_definitions.brand import get_logger
from common.L4_0_engines.cognitive.e2e_config_helpers import _load_percept_autonomy_config

logger = get_logger("e2e_perception_mixin")

# [P168 修复] 脉冲编码器维度/时间步常量。
# 原设计是"主类 e2e_language_bridge 定义、Mixin 运行时访问"，但 Mixin 独立加载时裸名
# NameError（且不能反向 import 主类——主类 import 本 Mixin，会循环导入）。故本地定义，
# 值须与 e2e_language_bridge.py 的 PERCEPT_SPIKE_DIM/PERCEPT_SPIKE_STEPS 保持一致。
PERCEPT_SPIKE_DIM = 64
PERCEPT_SPIKE_STEPS = 8


class E2EPerceptionMixin:
    """感知编码器 Mixin：三模态 SpikeTrain 编码器初始化 + 训练产物加载"""

    def _init_perception_encoders(self) -> None:
        """[Phase 8-耦合-感知] 懒加载 SpikeTrain 三模态编码器（失败降级，不 crash）

        复用 Phase 6 已建脉冲编码器（L: 禁止自创）：
          VisualSpikeTrain/AuditorySpikeTrain/TouchSpikeTrain.forward(x)
          → (B, steps, dim) 脉冲张量（可反传）
        """
        try:
            from common.L4_1_models.sensory.spike_encoding import (
                AuditorySpikeTrain,
                TouchSpikeTrain,
                VisualSpikeTrain,
            )
            _encoders = torch.nn.ModuleDict({
                "vision": VisualSpikeTrain(
                    dim=PERCEPT_SPIKE_DIM, steps=PERCEPT_SPIKE_STEPS),
                "audio": AuditorySpikeTrain(
                    dim=PERCEPT_SPIKE_DIM, steps=PERCEPT_SPIKE_STEPS),
                "touch": TouchSpikeTrain(
                    dim=PERCEPT_SPIKE_DIM, steps=PERCEPT_SPIKE_STEPS),
            })
            # 三模态脉冲特征 → d_model 融合投影（可训练），并入同一容器
            _encoders["proj"] = torch.nn.Linear(
                PERCEPT_SPIKE_DIM * 3, self.d_model, bias=True)
            # [感知子空间自治 2026-08-26] 块对角满秩 192→192 自治子空间（每模态 64→64
            # 独立，identifier 初始化）。对应"边界方案 B"：感知不被 192→128 有损投影
            # 歼灭 33.3% 输入自由度；此紧凑 code 可逆，供逆映射/重建（augmented generation）。
            self._percept_autonomy_cfg = _load_percept_autonomy_config()
            if self._percept_autonomy_cfg.get("enabled", False):
                _rank = int(self._percept_autonomy_cfg.get(
                    "rank_per_modal", PERCEPT_SPIKE_DIM))
                _auto_blocks = torch.nn.ModuleList([
                    torch.nn.Linear(_rank, _rank, bias=False) for _ in range(3)
                ])
                for _b in _auto_blocks:
                    torch.nn.init.eye_(_b.weight)
                _encoders["auto_blocks"] = _auto_blocks
                logger.info(
                    "感知子空间自治已激活（块对角满秩 %d→%d，每模态 %d 独立）",
                    _rank * 3, _rank * 3, _rank)
            self._percept_encoders = _encoders
            self._activation["perception"] = {"ok": True, "error": None}
            # [链路断联③ 2026-08-19] 从训练产物加载 spike 编码器权重：
            # 训练侧（brain_train_chain/cold_start）训练三模态编码器并落盘，
            # 推理侧构造后立即尝试加载（L8：无产物/不匹配 → 跳过零回归）
            try:
                n_loaded = self._load_percept_checkpoint()
                if n_loaded:
                    logger.info("感知编码器加载训练产物 %d 个组件权重", n_loaded)
            except Exception as e:  # noqa: BLE001 — L8 降级
                logger.warning("感知编码器训练产物加载失败(降级): %s", str(e)[:100])
            logger.info("感知编码器已激活（vision/audio/touch → 脉冲 → 语义融合）")
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._percept_encoders = torch.nn.ModuleDict()
            self._activation["perception"] = {
                "ok": False, "error": f"{type(e).__name__}: {e}",
            }
            logger.warning("感知编码器激活失败(降级纯文本语义): %s", e)

    # ── [链路断联③ 2026-08-19] 感知编码器训练产物加载 ──

    @staticmethod
    def _percept_search_dirs() -> list:
        """感知训练产物搜索目录：配置驱动 + ModelVersionRegistry 补充（L8 空）"""
        import os as _os
        dirs: list = []
        try:
            import yaml as _yaml
            _cfg = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(
                _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))),
                "configs", "unified_training.yaml")
            if _os.path.exists(_cfg):
                with open(_cfg, "r", encoding="utf-8") as _f:
                    _data = _yaml.safe_load(_f) or {}
                cfg_list = (_data.get("checkpoint_loader", {}) or {}).get(
                    "training_outputs", [])
                if isinstance(cfg_list, list):
                    dirs = [str(d) for d in cfg_list]
        except Exception as _e:  # noqa: BLE001 — L8
            dirs = []
        if not dirs:
            dirs = ["data/checkpoints/cold_start", "data/checkpoints/whole_brain"]
        # ModelVersionRegistry 补充（注册表 metadata.checkpoint_dir，修复①）
        try:
            from common.L4_1_models.base.registry.model_version_registry import (
                ModelVersionRegistry)
            for rec in list(getattr(ModelVersionRegistry(), "_records", {}).values()):
                cdir = (getattr(rec, "metadata", {}) or {}).get("checkpoint_dir")
                if cdir and _os.path.isdir(str(cdir)) and str(cdir) not in dirs:
                    dirs.append(str(cdir))
        except Exception as e:  # noqa: BLE001
            logger.warning("_percept_search_dirs 执行失败: %s", e)
        return dirs

    def _load_percept_checkpoint(self) -> int:
        """从训练产物加载三模态 spike 编码器权重（L8：缺失/不匹配跳过）

        训练产物双格式：
          - 扁平分片（brain_train_chain）：`*{comp_name}*.pt`，state 扁平 {k: v}
          - 嵌套整包（cold_start）：state = {comp_name: {k: v}}
        按 key+shape 匹配 strict=False 加载——形状与推理侧（64/8）一致的
        训练权重才生效，不一致跳过不污染。返回加载组件数。
        """
        import os as _os
        import torch as _torch
        if not self._percept_encoders:
            return 0
        modal_map = {
            "vision": "visual_spike_train",
            "audio": "auditory_spike_train",
            "touch": "touch_spike_train",
        }
        loaded = 0
        for modal, enc in self._percept_encoders.items():
            comp_name = modal_map.get(modal)
            if not comp_name:
                continue
            for d in self._percept_search_dirs():
                if not _os.path.isdir(str(d)):
                    continue
                try:
                    files = sorted(f for f in _os.listdir(str(d))
                                   if f.endswith(".pt") and comp_name in f)
                except Exception as e:  # noqa: BLE001 — L8
                    logger.error("_load_percept_checkpoint 执行失败: %s", e)
                    continue
                for fname in files:
                    try:
                        sd = _torch.load(_os.path.join(str(d), fname),
                                         map_location="cpu")
                    except Exception as e:  # noqa: BLE001 — 单文件损坏跳过
                        logger.error("_load_percept_checkpoint 执行失败: %s", e)
                        continue
                    if not isinstance(sd, dict):
                        continue
                    if comp_name in sd and isinstance(sd[comp_name], dict):
                        sd = sd[comp_name]  # 嵌套整包解包
                    n = self._apply_sd_to_module(enc, sd)
                    if n > 0:
                        loaded += 1
                        self._activation.setdefault("percept_ckpt", {})[modal] = {
                            "file": fname, "matched": n}
                        break  # 每模态加载首个可匹配产物
        return loaded

    @staticmethod
    def _apply_sd_to_module(module: "torch.nn.Module", sd: dict) -> int:
        """按 key+shape 匹配加载 state_dict（strict=False，不匹配跳过）"""
        import torch as _torch
        own = module.state_dict()
        n = 0
        for k, v in sd.items():
            if k not in own:
                continue
            try:
                t = v if isinstance(v, _torch.Tensor) else _torch.as_tensor(v)
            except Exception as e:  # noqa: BLE001
                logger.warning("_apply_sd_to_module 执行失败: %s", e)
                continue
            if tuple(t.shape) != tuple(own[k].shape):
                continue
            try:
                with _torch.no_grad():
                    own[k].copy_(t.detach().cpu())
                n += 1
            except Exception as e:  # noqa: BLE001 — 单参数失败跳过
                logger.warning("_apply_sd_to_module 执行失败: %s", e)
                continue
        return n

# ── [P168 第二批] 感知帧→特征转换方法 ──
    def _frame_to_features(self, frame: Any, device: torch.device) -> Optional[torch.Tensor]:
        """single frame -> feature vector

        [2026-08-27 NPU] 3D image frames use NPU TinyEncoder first, fallback flatten.
        """
        try:
            if frame is None:
                return None
            import numpy as np
            arr = np.asarray(frame, dtype=np.float32)
            if arr.ndim in (3, 4) and arr.shape[-1] in (1, 3, 4):
                try:
                    from common.L4_0_engines.hardware.unified import UnifiedAccelCoordinator
                    uc = UnifiedAccelCoordinator.get_instance()
                    img = arr.transpose(2, 0, 1)[np.newaxis] if arr.ndim == 3 else arr
                    img = (img / 255.0) if img.max() > 1.0 else img
                    nf = uc.execute("perception_encode", None, img.astype(np.float32)).get("output")
                    if nf is not None:
                        ff = np.asarray(nf, dtype=np.float32).ravel()
                        if ff.size > 0:
                            feat = torch.as_tensor(ff, dtype=torch.float32, device=device)
                            feat = feat[:PERCEPT_FEATURE_LIMIT]
                            if feat.numel() > 0:
                                return feat
                except Exception as e:
                    logger.debug("_frame_to_features 执行失败: %s", e)
            arr = arr.ravel()
            if arr.size == 0:
                return None
            arr = arr[:PERCEPT_RAVEL_LIMIT]
            feat = torch.as_tensor(arr, dtype=torch.float32, device=device)
            feat = feat[:PERCEPT_FEATURE_LIMIT]
            return feat if feat.numel() > 0 else None
        except Exception as e:
            logger.debug("percept feat fallback: %s", e)
            return None


    def _audio_to_envelope(self, frame: Any) -> Optional["torch.Tensor"]:
        """音频 AGC + 分帧 RMS 能量 + 分帧 ZCR 频率 → (64,) 音频特征

        背景（真实麦克风验证实锤）：
          ① 波形直接展平喂 SpikeTrain 只取前 64 样本（≈1.5ms@16kHz），
             正弦起始段能量≈0 → LIF 不触发 → 模型"听不到"真实环境声；
          ② 纯 RMS 包络对持续音（纯音乐/鸟叫）全局均匀，归一化后无区分度
             （包络不含频率信息）。
        修复：分帧 [RMS 能量, ZCR 零交叉率] 双通道 → 64 维
          - RMS 保留能量时序（响度起伏/节奏）
          - ZCR 是频率代理（鸟叫低频啁啾 vs 音乐中频 vs 噪声高频，ZCR 不同）
          与 AuditorySpikeTrain.dim=64 对齐，弱信号也能触发脉冲。
        """
        try:
            import numpy as _np
            arr = _np.asarray(frame, dtype=_np.float32).ravel()
            if arr.size == 0:
                return None
            pk = float(_np.abs(arr).max())
            if pk > 1e-6:
                arr = arr / pk  # AGC：响度归一化（听觉系统增益控制）
            n = PERCEPT_AUDIO_ENV_FRAMES
            win = max(1, arr.size // n)
            rms_env = _np.zeros(n, dtype=_np.float32)
            zcr_env = _np.zeros(n, dtype=_np.float32)
            for i in range(n):
                seg = arr[i * win:(i + 1) * win]
                if seg.size == 0:
                    continue
                rms_env[i] = float(_np.sqrt((seg ** 2).mean()))
                sgn = _np.signbit(seg).astype(_np.float32)
                zcr_env[i] = float(_np.mean(
                    _np.abs(_np.diff(sgn)) * 0.5)) if seg.size > 1 else 0.0
            # 各通道独立峰值归一化（保留通道间相对量级）
            for ch in (rms_env, zcr_env):
                c_pk = float(ch.max())
                if c_pk > 1e-6:
                    ch /= c_pk
            env = _np.concatenate([rms_env, zcr_env]).astype(_np.float32)
            return torch.as_tensor(env, dtype=torch.float32)
        except Exception as e:  # noqa: BLE001 — 特征提取失败降级原始帧
            logger.debug("_audio_to_envelope 执行失败: %s", e)
            return None

    def _dual_channel_vision_vec(self, frame: Any, perception: Any,
                                 device: torch.device) -> Optional[torch.Tensor]:
        """[Phase 10-补丁14] 双通道视觉编码（帧细节 + YOLO 语义标签双视角融合）

        优先于 SpikeTrain 视觉脉冲路径；L8 不可用 → None 回退原路径（行为不变）。
        """
        try:
            from common.L4_0_engines.cognitive.dual_channel_vision import (
                DualChannelVisionEncoder,
            )
            enc = DualChannelVisionEncoder.get_instance()
            if enc is None or not enc.ok or not enc.enabled:
                return None
            labels = None
            hud_meta = perception.get("_hud") if isinstance(perception, dict) else None
            if hud_meta and hud_meta.get("vision_hint"):
                labels = hud_meta["vision_hint"]
            vec = enc.forward(frame, labels)
            return vec.to(device) if vec is not None else None
        except Exception as e:  # noqa: BLE001 — L8 降级不 crash
            logger.debug("双通道视觉编码降级(回退 SpikeTrain): %s", e)
            return None

    def _liquid_temporal_vec(self, spk: torch.Tensor,
                             device: torch.device) -> Optional[torch.Tensor]:
        """[Phase 10-补丁27] 液态突触感知时序整合：spk (1,T,F) → (F,)

        节奏/间隔信息在突触级编码（时间平均池化丢失的时间维度）。
        配置驱动（liquid_synapse.yaml）+ L8 降级：不可用 → None（回退原池化）。
        """
        try:
            if not self._liquid_cfg.get("enabled", True):
                return None
            if spk.dim() != 3:
                return None
            if self._liquid_integrator is None:
                import os
                import yaml
                from common.L4_1_models.snn.liquid_synapse import (
                    LiquidSynapseTemporalIntegrator,
                )
                cfg: Dict[str, Any] = {}
                cfg_path = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.dirname(
                        os.path.dirname(os.path.dirname(os.path.abspath(
                            __file__)))))),
                    "configs", "liquid_synapse.yaml")
                # P327: 优先走配置路由（配置文件已迁移到 configs/cognitive/）；
                # 路由不可用时降级为根目录默认路径（L8 自护，不崩）。
                try:
                    from common.L3_0_base.config.config_router import (
                        get_config_path as _get_cfg,
                    )
                    _routed = _get_cfg("liquid_synapse", required=False)
                    if _routed:
                        cfg_path = _routed
                except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
                    logger.debug("_liquid_temporal_vec 执行失败: %s", e)
                if os.path.exists(cfg_path):
                    with open(cfg_path, "r", encoding="utf-8") as f:
                        data = yaml.safe_load(f) or {}
                    cfg = data.get("liquid_synapse", {}) or {}
                pcfg = cfg.get("perception", {}) or {}
                if not cfg.get("enabled", True) or not pcfg.get("enabled", True):
                    self._liquid_cfg = {"enabled": False}
                    self._activation["liquid_synapse"] = {
                        "ok": False, "error": "配置关闭"}
                    return None
                self._liquid_integrator = LiquidSynapseTemporalIntegrator(
                    in_f=int(spk.size(-1)),
                    tau_base=float(pcfg.get("tau_base", 20.0)),
                    tau_min=float(pcfg.get("tau_min", 2.0)),
                    dt=float(pcfg.get("dt", 0.1)),
                    threshold=float(pcfg.get("spike_threshold", 1.0)),
                    beta=float(pcfg.get("beta", 10.0)),
                    decay_stp=float(pcfg.get("decay_stp", 0.95)),
                    facilitation=float(pcfg.get("facilitation", 0.3)),
                    amplitude=float(pcfg.get("amplitude", 0.5)),
                    # [P67] 生长/可学习判据配置透传（yaml 默认关闭，L8 降级零回归）
                    growth_enabled=bool(pcfg.get("growth_enabled", False)),
                    alpha=float(pcfg.get("alpha", 0.25)),
                    growth_threshold=float(pcfg.get("growth_threshold", 0.6)),
                    learn_threshold=bool(pcfg.get("learn_threshold", False)),
                    th_init=float(pcfg.get("th_init", 0.685)),
                    tau=float(pcfg.get("tau", 0.1)),
                    # [P107] Delta Rule 状态记忆透传（yaml 默认关闭，L8 降级零回归）
                    delta_enabled=bool(pcfg.get("delta_enabled", False)),
                    delta_beta=float(pcfg.get("delta_beta", 0.1)),
                    delta_decay=float(pcfg.get("delta_decay", 1.0)),
                    # [P420] 推理期生长开关透传（默认 False：推理可复现，生长仅训练）
                    infer_growth=bool(pcfg.get("infer_growth", False)),
                    # [P987] 真实写入/地址端口开关透传（yaml 默认 false=零回归）
                    delta_write_enabled=bool(pcfg.get("delta_write_enabled", False)),
                    addr_port_enabled=bool(pcfg.get("addr_port_enabled", False)))
                self._activation["liquid_synapse"] = {
                    "ok": True, "error": None}
                logger.info("液态突触感知时序层已激活（in_f=%d）", int(spk.size(-1)))
            # [xpu 2026-08-25] 懒创建后设备对齐：LiquidSynapseTemporalIntegrator
            #   默认落 CPU，而 spk 在 xpu → torch.cat 跨设备报错（降级原池化）。
            #   与 _ensure_percept_device 同语义，避免感知时序层静默降级。
            if self._liquid_integrator is not None:
                _li_p = next(self._liquid_integrator.parameters(), None)
                if _li_p is not None and str(_li_p.device) != str(torch.device(device)):
                    self._liquid_integrator.to(device)
            vec = self._liquid_integrator(spk.to(device))
            if vec is None:
                return None
            return vec.reshape(-1)
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._activation["liquid_synapse"] = {
                "ok": False, "error": f"{type(e).__name__}: {e}"}
            logger.warning("液态突触感知时序层激活失败(降级原池化): %s", e)
            return None

    def _ensure_percept_device(self, device: torch.device) -> None:
        """[xpu 2026-08-25] 感知子图设备对齐：编码器/proj/液态整合器与输入特征同设备。

        根因：_frame_to_features 在 device 上构建特征张量，而 _init_perception_encoders
        构造的编码器/proj、_liquid_temporal_vec 懒建的液态整合器默认落在 CPU；XPU 下
        _xpu_addmm 报 "mat1 is on xpu:0, different from other tensors on cpu"，HUD 语义
        融合/端到端 loss 全降级。CPU-only 环境 device=cpu → 零回归。
        """
        try:
            from common.L2_0_tools.hardware.device_role import same_device
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_ensure_percept_device 执行失败: %s", e)
            same_device = None
        target = torch.device(device)
        for _enc in (self._percept_encoders or {}).values():
            try:
                if _enc is not None and hasattr(_enc, "to"):
                    _p = next(_enc.parameters(), None)
                    if _p is not None and (
                            same_device is None or not same_device(_p.device, target)):
                        _enc.to(target)
            except Exception as _e:  # noqa: BLE001 — 单组件失败降级
                logger.debug("percept_encoder 迁往 %s 失败(降级): %s", target, _e)
        _pp = getattr(self, "_percept_proj", None)
        try:
            if _pp is not None and hasattr(_pp, "to"):
                _p = next(_pp.parameters(), None)
                if _p is not None and (
                        same_device is None or not same_device(_p.device, target)):
                    _pp.to(target)
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("percept_proj 迁往 %s 失败(降级): %s", target, _e)
        # [感知子空间自治 2026-08-26] 块对角自治块同设备迁移（XPU/CPU 一致性）
        _blocks = getattr(self, "_percept_auto_blocks", None)
        try:
            if _blocks is not None:
                for _blk in _blocks:
                    if _blk is not None and hasattr(_blk, "to"):
                        _p = next(_blk.parameters(), None)
                        if _p is not None and (
                                same_device is None or not same_device(_p.device, target)):
                            _blk.to(target)
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("percept_auto_blocks 迁往 %s 失败(降级): %s", target, _e)
        _li = getattr(self, "_liquid_integrator", None)
        try:
            if _li is not None and hasattr(_li, "to"):
                _p = next(_li.parameters(), None)
                if _p is not None and (
                        same_device is None or not same_device(_p.device, target)):
                    _li.to(target)
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("liquid_integrator 迁往 %s 失败(降级): %s", target, _e)


# ── [P168 第三批] 语义增强方法 ──
    def _monitor_self_speech(self, intent_text: str,
                             spoken_text: str) -> Optional[Dict[str, Any]]:
        """[Phase 8-耦合-闭环补齐] 言语自我监控：说→听→纠（布洛卡-韦尼克弓状束）

        流程：
          1. 意图语义 = _text_to_semantic(intent_text)   （想说的，布洛卡区意图）
          2. 自听语义 = _text_to_semantic(spoken_text)   （听到自己说的，韦尼克区理解）
          3. 一致性误差 = ‖意图 − 自听‖（弦弓状束回路的失配信号）
          4. 误差 > 阈值 → 触发修正：生成反向校正信号向量，
             写入 _self_correction 供下一次语言生成调制（自我纠错闭环）。

        类比人类言语自我监控：说话时口误/词不达意 → 听觉反馈失配 → 自我修正。
        """
        try:
            if not intent_text or not spoken_text:
                return None
            device = next(self._four_head.parameters()).device
            intent_vec = self._text_to_semantic(intent_text, device)
            heard_vec = self._text_to_semantic(spoken_text, device)
            error = float((intent_vec - heard_vec).norm().item())
            corrected = error > SELF_SPEECH_ERROR_THRESHOLD
            self._self_monitor = {
                "intent_text": intent_text,
                "spoken_text": spoken_text,
                "error": round(error, 4),
                "consistent": bool(not corrected),
                "corrected": bool(corrected),
            }
            if corrected:
                # 反向校正信号：沿"意图−自听"方向（失配方向），强度=误差
                diff = intent_vec - heard_vec
                self._self_correction = diff / max(diff.norm().item(), 1e-6) * error
            else:
                self._self_correction = None
            return dict(self._self_monitor)
        except Exception as e:  # noqa: BLE001 — L8 降级
            logger.debug("言语自我监控失败(降级): %s", e)
            return None

    def _apply_self_correction(self, sem: torch.Tensor,
                               device: torch.device) -> torch.Tensor:
        """[Phase 8-耦合-闭环补齐] 应用自我校正信号：反向调制语言语义

        上次说出的话与意图失配 → 本次生成叠加校正向量（0.2×修正信号），
        形成"听错 → 修正 → 下次说准"的自我纠错回路。
        """
        if self._self_correction is not None:
            corr = self._self_correction.to(device)
            k = min(sem.numel(), corr.numel())
            sem = sem.clone()
            sem.reshape(-1)[:k] += 0.2 * corr[:k]
        return sem

    def _hint_to_semantic(self, hint_text: Optional[str],
                          device: torch.device) -> Optional[torch.Tensor]:
        """HUD 转译文本 → 语义向量（复用 _text_to_semantic 字符投影）"""
        if not hint_text:
            return None
        vec = torch.zeros(self.d_model, dtype=torch.float32, device=device)
        for ch in str(hint_text)[:64]:
            h = sum(ord(c) for c in ch)
            idx = (h * 2654435761) % self.d_model
            vec[idx] += 1.0
        n = vec.norm()
        if n > 0:
            vec = vec / n
        return vec

    def _hud_enhanced_semantic(self, perception: Any,
                               device: torch.device) -> Optional[torch.Tensor]:
        """[Phase 8-耦合-HUD] 感知语义 + HUD 转译语义 → 融合语义

        融合权重由 hint_ratio 控制（婴儿期 0.8 → 成熟期 0）：
          融合 = (1 - r) * 原始感知语义 + r * HUD 转译语义
        退火至 0 后 = 纯原始感知（HUD 取消，模型自主理解）。
        """
        # [P607] 首次感知才懒激活 HUD/声学/MCP/动作（不进启动链 eager 构造）
        try:
            self._ensure_subsystems_activated()
        except Exception as e:  # noqa: BLE001 — 懒激活失败降级为无 HUD
            logger.debug("_hud_enhanced_semantic 执行失败: %s", e)
        if self._hud is None or not isinstance(perception, dict):
            return None
        try:
            # [2026-08-23 端到端图对齐修复] 顺序修正：先 translate 生成 vision_hint，
            # 再调 _perception_to_semantic——否则后者内部 _dual_channel_vision_vec 读
            # perception["_hud"]["vision_hint"] 永远为空 → 视觉语义分支/fusion_gate.gate
            # 走纯 norm 路径收不到梯度（双通道视觉语义路径实际下线）。translate 只读
            # 感知帧生成提示，与 _perception_to_semantic 无依赖，前移安全。
            self._hud.translate(perception)
            percept_sem = self._perception_to_semantic(perception, device)
            # [Phase 9-MCP] 工具意图（@工具名 或 _tool_request）→ MCP 网关调用 → tool_hint
            if self._mcp is not None and self._mcp.ok:
                self._mcp.maybe_invoke(perception)
            # [Phase 9-MCP P1] 动作请求（_action_request）→ 执行→环境回读 → action_result
            if self._action is not None and self._action.ok:
                self._action.maybe_execute(perception)
            # [Phase 10-补丁15 P0 v2.0] 统一动态激活（R1-R9 合规）
            self._load_component_registry()
            # 意识态驱动自主决策（决策网关已由统一 loader 激活）
            if self._decision is not None:
                self._decision.decide(perception)
            hud_meta = perception.get("_hud") or {}
            ratio = float(hud_meta.get("hint_ratio", 0.0))
            hint_texts = [hud_meta.get("vision_hint"),
                          hud_meta.get("audio_hint"),
                          hud_meta.get("text_hint"),
                          hud_meta.get("video_hint"),
                          hud_meta.get("camera_hint"),
                          hud_meta.get("scene_hint"),
                          hud_meta.get("control_hint"),
                          hud_meta.get("body_hint"),
                          hud_meta.get("self_hint"),
                          hud_meta.get("elements_hint"),
                          hud_meta.get("network_hint"),
                          hud_meta.get("tool_hint"),
                          hud_meta.get("action_result"),
                          hud_meta.get("screen_hint")]  # [手机硬件网关] 手机屏幕内容
            # [Phase 10-补丁15 P0] 词汇动态习得（统一 loader 已激活 vocab_growth）
            if self._vocab_growth is not None:
                all_hints = " ".join([t for t in hint_texts if t])
                if all_hints:
                    self._vocab_growth.observe(all_hints)
            hint_sem = None
            for ht in hint_texts:
                hs = self._hint_to_semantic(ht, device)
                if hs is not None:
                    hint_sem = hs if hint_sem is None else (hint_sem + hs) * 0.5
            if hint_sem is None:
                return percept_sem  # 无转译提示 → 原始感知语义
            if percept_sem is None:
                return hint_sem
            return (1.0 - ratio) * percept_sem + ratio * hint_sem
        except Exception as e:  # noqa: BLE001 — HUD 降级
            logger.warning("HUD 语义融合失败(降级原始感知): %s", e)
            return None


