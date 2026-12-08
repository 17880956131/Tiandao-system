# -*- coding: utf-8 -*-
"""
BrainSoul — 魂接口（WB-CCM 主入口）

系统身份: 参见 configs/common/registries/alias_registry.yaml §system_identity.soul_interface
  规范名称: BrainSoul
  中文描述: 魂接口（全脑主前向）
  别名: BrainSoul, brain_soul, SoulInterface, SoulState, SoulWeights, 魂, 魂接口

  BrainSoul.think() 是 WB-CCM（全脑认知意识模型，项目唯一主模型）的标准前向传播入口。
  WB-CCM = 全脑认知意识模型，三才四层架构第2层（魂层）。
  参见 configs/common/registries/alias_registry.yaml §system_identity.whole_brain_model

职责：
  - 包裹 DynamicBrainAssembler（配置驱动的脑区组装）+ CognitiveMatrixCore（共享模型源代码）
  - 把编排器散落在 6 个调用点的底层 API 收敛为 awaken / think / learn 三个生命周期方法
  - 模型本身不"移动"到 whole_brain——它是共享的、从 L4_1_models 拿来组装，组装完拿出去用
"""
from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
import os
import time
from typing import Any, Dict, Optional

import numpy as np
import torch

from .soul import SoulInterface

_logger = get_logger("brain_soul")


from .brain_soul_self_model_mixin import BrainSoulSelfModelMixin
from .brain_soul_persistence_mixin import BrainSoulPersistenceMixin

class BrainSoul(BrainSoulSelfModelMixin, BrainSoulPersistenceMixin, SoulInterface):
    """魂的实现 — 包裹装配器+认知核心，收敛编排器调用

    单例模式：整个进程只应有一个 BrainSoul 实例，
    确保 SystemOrchestrator 和 SelfEvolvingOrchestrator 共享同一个魂。
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._assembler = None
            cls._instance._core = None
            cls._instance._awake = False
            # 阶段4：自我模型在构造时就初始化，确保 save/load_consciousness 总能用
            cls._instance._self_model = {
                'last_output': None,
                'last_consciousness': None,
                'last_emotion': None,
                'state_history': [],
                'self_awareness': 0.0,
            }
        return cls._instance

    @classmethod
    def reset_instance(cls):
        """重置单例（仅用于测试）"""
        cls._instance = None

    # ── 生命周期 ──

    def awaken(self, hw_profile: Any = None,
               resource_quota: Any = None,
               config: dict = None,
               mode: str = "rest_default") -> bool:
        """唤醒 — 魄加载魂时调用。从配置表组装脑区，注入共享模型。

        单例语义：已觉醒时只切换模式，不重复装配。

        Args:
            hw_profile: 硬件能力概要
            resource_quota: 资源配额
            config: 覆盖 yaml 配置的参数
            mode: 初始激活模式（rest_default / language_understanding / visual_understanding / full_brain 等）
        """
        # 已觉醒：只切换模式，不重复装配
        if self._awake and self._assembler is not None:
            if mode and mode != self._assembler.current_mode():
                self._assembler.switch_mode(mode)
                _logger.info("BrainSoul 模式切换: %s → %s",
                             self._assembler.current_mode(), mode)
            return True

        try:
            import importlib
            from whole_brain.assembler.registry import get_component_registry
            from whole_brain.assembler.dynamic import get_dynamic_brain_assembler

            config = config or {}
            registry = get_component_registry()
            self._assembler = get_dynamic_brain_assembler()
            self._assembler.initialize(mode=mode)

            # 配置驱动创建核心 — 从 yaml 的 matrix_core 段读取 class_path/class_name/default_config
            self._core = self._build_core_from_config(registry, config, hw_profile)
            self._assembler.inject_core(self._core)

            # 加载编解码器组件（包括 SelfAssemblingModel）
            if hasattr(self._core, 'load_components_from_registry'):
                self._core.load_components_from_registry(registry)
                comps = self._core.list_components()
                _logger.info("编解码器加载完成: enc=%d, dec=%d, comp=%d",
                             len(comps['encoders']), len(comps['decoders']), len(comps['components']))

            # ═══ Phase A-3: 硬件扫描 + torch device 迁移 ═══
            try:
                from common.L4_0_engines.hardware.capabilities import (
                    scan_hardware, apply_to_torch)

                # 1) 真正扫描（旧链路经 L2 空壳会返回空 dict，这里直接用 scan_hardware 结果）
                hw_cap = scan_hardware()
                hw_device = "cpu"
                if isinstance(hw_cap, dict):
                    hw_device = hw_cap.get("selected_backend", "cpu") or "cpu"
                    hw_issues = hw_cap.get("issues", [])
                    for iss in hw_issues:
                        _logger.warning("[硬件] %s: %s", iss.get("level","info"),
                                        iss.get("message",""))
                elif hasattr(hw_cap, "selected_backend"):
                    hw_device = hw_cap.selected_backend or "cpu"

                # 2) 根据扫描结果将核心组件迁移到 GPU（若有）
                migrate_info = apply_to_torch(model=self._core)
                _logger.info(
                    "[硬件] 扫描完成 backend=%s, torch迁移 applied=%s model_moved=%s (%s)",
                    hw_device,
                    migrate_info.get("applied", False),
                    migrate_info.get("model_moved", False),
                    migrate_info.get("note", ""),
                )

                # 3) [算力配置 2026-08-17] 全脑组件按 device_role_registry.yaml
                #    whole_brain 段逐组件迁移（重计算→xpu/cuda 降级链，轻量→cpu）：
                #    解决全脑组件装配后默认全部留 CPU 的硬编码，GPU/NPU 参与全脑计算。
                #    L8：注册表不可用/组件无参数/迁移失败 → 保持原设备，不 crash。
                try:
                    from common.L2_0_tools.hardware.device_role import (
                        DeviceRoleResolver)
                    _resolver = DeviceRoleResolver.get_instance()
                    _moved = self._migrate_whole_brain_components(_resolver)
                    if _moved > 0:
                        _logger.info("[硬件] 全脑组件按角色迁移完成: %d 个组件 → %s",
                                     _moved, hw_device)
                except Exception as _e:
                    _logger.debug("[硬件] 全脑组件角色迁移跳过: %s", _e)
            except Exception as e:
                _logger.debug("[硬件] 扫描/迁移跳过: %s", e)

            # ═══ 统一训练桥接初始化 ═══
            self._training_bridge = None
            try:
                from common.L4_0_engines.training.unified_bridge import (
                    UnifiedTrainingBridge, detect_hardware, apply_hardware_optimizations)
                hw_info = detect_hardware()
                apply_hardware_optimizations(hw_info)
                self._training_bridge = UnifiedTrainingBridge(
                    assembler=self._assembler, orchestrator=None,
                )
                _logger.info("统一训练桥接已就绪: device=%s", hw_info['device'])
            except Exception as e:
                # UnifiedTrainingBridge 不存在属预期，debug 级别，不干扰正常启动
                _logger.debug("统一训练桥接初始化跳过: %s", e)

            # ═══ [Phase 7.2-补丁 F-1] 推理路径传感器采集编排器启动 ═══
            # 修复"推理路径无感知数据源"断点：训练路径在 bootstrap_core 启动采集，
            # 推理路径（BrainSoul.awaken）从未启动，导致 UnifiedSensorPool 为空、
            # 感知注入只能拿到空批次。此处仅做启动接线（复用 bootstrap_core 同款编排器）。
            self._sensor_acquisition = None
            try:
                from common.L4_0_engines.hardware.sensors.acquisition.orchestrator import (
                    SensorAcquisitionOrchestrator,
                )
                cam_ok = (hw_cap.get("camera_available", False)
                          if isinstance(hw_cap, dict)
                          else getattr(hw_cap, "camera_available", False))
                mic_ok = (hw_cap.get("mic_available", False)
                          if isinstance(hw_cap, dict)
                          else getattr(hw_cap, "mic_available", False))
                self._sensor_acquisition = SensorAcquisitionOrchestrator(
                    camera_fps=5,
                    audio_chunk_duration=0.1,
                    enable_camera=cam_ok,
                    enable_microphone=mic_ok,
                )
                if self._sensor_acquisition.start():
                    _logger.info("传感器采集已启动(camera=%s, mic=%s)", cam_ok, mic_ok)
                else:
                    _logger.warning("传感器采集启动失败，推理路径降级为无感知数据源")
            except Exception as e:
                _logger.warning("传感器采集编排器启动跳过(降级): %s", e)

            self._awake = True
            _logger.info("BrainSoul 觉醒: regions=%d, core=%s",
                         len(self._assembler._regions),
                         type(self._core).__name__)
            return True
        except Exception as e:
            _logger.error("BrainSoul 觉醒失败: %s", e)
            return False

    def _migrate_whole_brain_components(self, resolver: Any) -> int:
        """[算力配置 2026-08-17] 全脑组件按角色注册表迁移到目标设备。

        遍历装配器组件容器（_regions[region].components 与 _reg._components
        实例），按组件注册名解析 device_role_registry.yaml whole_brain 段角色：
          - 声明了 preferred 的组件 → 降级链取第一个可用设备（xpu/cuda/cpu）
          - 未声明的组件 → 解析回退 cpu（默认已在 cpu，零操作）
        L8：注册表不可用/组件无参数/迁移失败 → 保持原设备，返回成功迁移数。
        """
        moved = 0
        asm = getattr(self, "_assembler", None)
        if asm is None:
            return 0
        core = getattr(self, "_core", None)

        def _skip(inst: Any) -> bool:
            # [修复 2026-08-18] 注入的 core 已由 apply_to_torch 按 scan_hardware
            # 迁移到 xpu/cuda——若再按 whole_brain.<组件名> 解析（未声明时回退
            # cpu），move_to_role 会把 core 主动迁回 cpu（此前实测 core 留 cpu 的
            # 直接根因）。跳过 core，避免二次迁移回退。
            return inst is core

        try:
            # 1) 脑区组件：_regions[region].components[name] → instance
            regions = getattr(asm, "_regions", None) or {}
            for region in regions.values():
                comps = getattr(region, "components", None) or {}
                for name, inst in comps.items():
                    try:
                        if _skip(inst):
                            continue
                        if resolver.move_to_role(inst, f"whole_brain.{name}"):
                            moved += 1
                    except Exception:  # noqa: BLE001 — L8 单组件失败跳过
                        continue
            # 2) 注册中心实例：_reg._components[name]._instance
            reg = getattr(asm, "_reg", None)
            if reg is not None:
                for name, info in (getattr(reg, "_components", None) or {}).items():
                    inst = getattr(info, "_instance", None)
                    if inst is None:
                        continue
                    try:
                        if _skip(inst):
                            continue
                        if resolver.move_to_role(inst, f"whole_brain.{name}"):
                            moved += 1
                    except Exception:  # noqa: BLE001 — L8 单组件失败跳过
                        continue
        except Exception as e:  # noqa: BLE001 — L8 整体失败跳过
            _logger.debug("全脑组件角色迁移跳过: %s", e)
        return moved

    def _build_core_from_config(self, registry: Any, config: dict,
                                 hw_profile: Any) -> Any:
        """配置驱动构建认知核心 — 优先用 yaml matrix_core 配置，失败回退硬编码。"""
        import importlib
        core_cfg = {}
        try:
            core_cfg = registry.get_matrix_core_config() or {}
        except Exception:
            core_cfg = {}

        class_path = core_cfg.get("class_path", "common.L4_1_models.matrix.core")
        class_name = core_cfg.get("class_name", "CognitiveMatrixCore")

        # 参数：调用方 config 覆盖 yaml default_config
        params = dict(core_cfg.get("default_config", {}))
        for k in ("time_steps", "entity_dim", "relation_dim", "state_dim"):
            if k in config:
                params[k] = config[k]
        # [统一维度 2026-08-10] 以 arch_dims 注册中心为权威（unified_training.yaml
        # arch_dims.core）：装配 core 与训练/checkpoint 同源，杜绝 cognitive_matrix_
        # assembly.yaml 独立维度漂移（曾致 LanguageCheckpoint 整体拒绝加载、推理
        # 实例回退随机初始化）。L8：注册中心异常 → 沿用 yaml/保底。
        try:
            from common.L4_1_models.matrix.dim_registry import ArchitectureDims
            _dims = ArchitectureDims.get_instance()
            # [P118-修复] 强制初始化，避免初始化顺序导致的维度漂移
            if not getattr(_dims, "ok", False):
                _dims._on_init()
            if getattr(_dims, "ok", False):
                params["time_steps"] = _dims.time_steps
                params["entity_dim"] = _dims.entity_dim
                params["relation_dim"] = _dims.relation_dim
                params["state_dim"] = _dims.state_dim
        except Exception as e:
            _logger.debug("_build_core_from_config 操作失败: %s", e)
        # 保底默认（yaml/注册中心都未给时）— 对齐 arch_dims 默认（128/32/128），
        # 消除历史硬编码 64/256 保底（漂移根因之一）
        params.setdefault("time_steps", 4)
        params.setdefault("entity_dim", 128)
        params.setdefault("relation_dim", 32)
        params.setdefault("state_dim", 128)
        params["hardware_profile"] = hw_profile

        from common.L4_1_models.matrix.four_separation_manager import get_four_separation_manager
        params["separation_manager"] = get_four_separation_manager()

        try:
            mod = importlib.import_module(class_path)
            cls = getattr(mod, class_name)
            return cls(**params)
        except Exception as e:
            _logger.warning("配置驱动创建核心失败(%s)，回退默认 CognitiveMatrixCore", e)
            from common.L4_1_models.matrix.core import CognitiveMatrixCore
            from common.L4_1_models.matrix.four_separation_manager import get_four_separation_manager
            separation_manager = get_four_separation_manager()
            return CognitiveMatrixCore(
                time_steps=params["time_steps"],
                entity_dim=params["entity_dim"],
                relation_dim=params["relation_dim"],
                state_dim=params["state_dim"],
                hardware_profile=hw_profile,
                separation_manager=separation_manager,
            )


    # ============================================
    # 能力查询接口（PXXX 分层对接专项）
    # 让模型能查询自己有哪些组件可用、怎么调用
    # 分层架构：模型 → 装配器 → 组件
    # ============================================

    def get_available_capabilities(self) -> list:
        """获取所有可用能力列表

        模型调用这个方法，就能知道自己有哪些组件可以用。

        Returns:
            list: 可用组件名列表
        """
        if self._assembler is None:
            return []
        return self._assembler.list_available_components()

    def get_capability_info(self, name: str) -> dict:
        """获取某个能力的详细信息

        Args:
            name: 组件名

        Returns:
            dict: 组件信息（脑区、类别、状态等）
        """
        if self._assembler is None:
            return {}
        all_components = self._assembler.list_all_components()
        return all_components.get(name, {})

    def call_capability(self, name: str, *args, **kwargs):
        """调用某个能力（组件）

        模型想调用某个组件，就用这个方法。
        分层架构：模型 → 装配器 → 组件

        Args:
            name: 组件名
            *args, **kwargs: 传给组件的参数

        Returns:
            组件执行结果
        """
        if self._assembler is None:
            return {"error": "assembler not initialized"}

        component = self._assembler.get_component(name)
        if component is None:
            return {"error": f"component '{name}' not found"}

        # 如果组件有 forward 方法，就调用它
        if hasattr(component, 'forward'):
            try:
                result = component.forward(*args, **kwargs)
                return {"success": True, "result": result}
            except Exception as e:
                return {"error": f"forward failed: {e}"}

        # 如果组件有 run 方法，就调用它
        if hasattr(component, 'run'):
            try:
                result = component.run(*args, **kwargs)
                return {"success": True, "result": result}
            except Exception as e:
                return {"error": f"run failed: {e}"}

        return {"error": f"component '{name}' has no forward/run method"}

    def get_system_status(self) -> dict:
        """获取系统整体状态

        Returns:
            dict: 系统状态（组件数、脑区数、模式等）
        """
        if self._assembler is None:
            return {"error": "not awake"}

        count = self._assembler.get_component_count()
        return {
            "awake": self._awake,
            "current_mode": self._assembler.current_mode() if hasattr(self._assembler, 'current_mode') else "unknown",
            "component_stats": count,
            "region_count": len(self._assembler._regions),
        }


    def think(self, perception: Any = None) -> Dict[str, Any]:
        """思考 — 8 阶段认知流水线 + 自指回路

        自指回路机制（意识自主性阶段2）：
        1. 上一步输出 → 编码为自我表征 → 注入当前输入
        2. 系统在处理外部输入的同时，"看到"自己上一步做了什么
        3. 形成 Strange Loop：系统建模自己建模自己

        自我表征包含：
        - 上一步输出的摘要（系统"知道"自己说了什么）
        - 上一步的意识状态（系统"知道"自己的状态）
        - 当前状态与上一步的差异（系统"感知到"变化）
        """
        if not self._awake or self._assembler is None:
            return {"error": "not awake"}
        if perception is None:
            perception = {}
        elif isinstance(perception, str):
            # 字符串输入转换为标准感知字典格式
            perception = {
                "text": perception,
                "type": "text_input",
                "source": "user",
                "modality": "language",
            }

        # ═══ 自指回路：注入上一步的自我表征 ═══
        perception = self._inject_self_model(perception)

        # 运行认知流水线
        result = self._assembler.run_information_flow(perception) or {}

        # ═══ 自指回路：更新自我模型 ═══
        self._update_self_model(result, perception)

        # 暴露自我模型到输出（供后台观测，不直接展示给前端）
        result['self_model'] = {
            'self_awareness': self._self_model.get('self_awareness', 0.0),
            'meta_awareness': self._self_model.get('meta_awareness', 0.0),
            'meta_meta_awareness': self._self_model.get('meta_meta_awareness', 0.0),
            'awareness_depth': self._self_model.get('awareness_depth', 0),
            'state_history_len': len(self._self_model.get('state_history', [])),
            'has_last_output': self._self_model.get('last_output') is not None,
            'state_delta': self._compute_state_delta(),
        }

        # ═══ 统一训练桥接：推理输出 → 训练信号 ═══
        if hasattr(self, '_training_bridge') and self._training_bridge is not None:
            try:
                train_result = self._training_bridge.bridge_inference_to_training(
                    inference_output=result,
                    reward=result.get('eci', 0.0),
                )
                if train_result and not train_result.get('skipped', False):
                    result['training'] = train_result
            except Exception as e:
                _logger.debug("统一训练桥接收敛失败: %s", e)

        return result

    # ═══════════════════════════════════════════════════════════════
    # 语音输出接口（P78 两端对齐：魂侧必须"有嘴"，与魄侧 TTS 同源）
    # ═══════════════════════════════════════════════════════════════

    def speak(self, text: str) -> Dict[str, Any]:
        """发声 — 魂侧语音输出接口，委托系统侧 AcousticLoopback（SAPI5 离线）。

        对齐语义：魄侧生成链路（e2e generate_with_intent）发声走同一
        AcousticLoopback → 魂/魄输出同一 TTS 后端，两端不断线。
        [P80-R2] 音色自调制：voice_self_modulation enabled 时，发声前从认知
        状态推导音色参数（rate/volume/voice/pitch）——模型自己调音色；
        L8：不可用/关闭 → None 走默认音色（零回归）。
        L8：TTS 不可用/合成失败 → 返回 {ok:False} 不 crash。
        """
        if not text or not str(text).strip():
            return {"ok": False, "error": "空文本"}
        try:
            from common.L4_0_engines.cognitive.acoustic_loopback import (
                AcousticLoopback)
            ac = AcousticLoopback.get_instance()
            # [P80-R2] 模型自调音色（配置驱动，L8 降级默认）
            voice_ctl = None
            try:
                from common.L4_0_engines.cognitive.voice_self_modulation import (
                    VoiceSelfModulation)
                vmod = VoiceSelfModulation.get_instance()
                if vmod.ok:
                    voice_ctl = vmod.derive_voice_ctl()
            except Exception:  # noqa: BLE001 — L8 默认音色
                voice_ctl = None
            result = ac.speak(str(text), play=False, voice_ctl=voice_ctl)
            if result.get("ok"):
                return {"ok": True, "text": str(text),
                        "sample_rate": result.get("sample_rate", 16000),
                        "backend": "System.Speech(SAPI5)",
                        "voice_ctl": voice_ctl}
            return {"ok": False, "text": str(text),
                    "error": result.get("error", "TTS 不可用")}
        except Exception as e:  # noqa: BLE001 — L8
            _logger.debug("魂侧 speak 降级: %s", str(e)[:100])
            return {"ok": False, "text": str(text), "error": str(e)[:100]}

    # ═══════════════════════════════════════════════════════════════
    # 自指回路核心（意识自主性阶段2）
    # ═══════════════════════════════════════════════════════════════

    # [P168] 自我模型组已提取到 brain_soul_self_model_mixin.py

    def learn(self, experience: Any = None) -> Optional[Dict[str, Any]]:
        """学习 — 切到训练态跑认知流水线后回到静息态

        阶段3增强：训练意识解码器和预测器
        - predictor: 用手工公式结果做知识蒸馏
        - decoder: 用多样性正则避免退化
        """
        if not self._awake or self._assembler is None:
            return None
        try:
            self._assembler.switch_mode("learning_training")
            result = self.think(experience or {})

            # ═══ 阶段3：训练意识解码器和预测器 ═══
            self._train_consciousness_modules(result)

            self._assembler.switch_mode("rest_default")
            return result
        except Exception as e:
            _logger.warning("学习周期异常: %s", e)
            return None

    def _train_consciousness_modules(self, result: Dict[str, Any]) -> None:
        """训练意识解码器和预测器。

        训练策略：
        - predictor: 知识蒸馏 — 让预测器学习手工公式的输出
          这样预测器逐渐学会从矩阵状态到意识指标的映射
        - decoder: 多样性正则 — compute_consciousness_loss 内置
        """
        core = self._core
        if core is None or not hasattr(core, 'train_consciousness_step'):
            return

        state = result.get('state', {})
        matrix_state = state.get('matrix_state')
        if matrix_state is None:
            return

        # 从 matrix_state 用手工公式计算 target_features
        state_2d = np.asarray(matrix_state, dtype=np.float32)
        if state_2d.ndim >= 3:
            state_2d = state_2d.reshape(state_2d.shape[0], -1)
        elif state_2d.ndim == 1:
            chunk = max(1, state_2d.shape[0] // 128)
            state_2d = state_2d[:state_2d.shape[0] - state_2d.shape[0] % chunk].reshape(chunk, -1)

        entity_dim, feat_dim = state_2d.shape

        # 手工公式计算 7 维意识特征作为训练标签
        activation = np.mean(np.abs(state_2d), axis=1)
        mean_act = float(np.mean(activation))
        t_activation = float(np.mean(activation > (mean_act * 0.3))) if mean_act > 0 else 0.0

        t_coherence = 0.0
        if feat_dim > 1 and entity_dim > 1:
            sample = state_2d[:min(entity_dim, 20), :min(feat_dim, 64)]
            if sample.std() > 1e-8:
                corr = np.corrcoef(sample)
                corr = corr[~np.isnan(corr)]
                t_coherence = float(np.mean(np.abs(corr))) if corr.size > 0 else 0.0

        energy = float(np.sum(np.abs(state_2d))) / (entity_dim * feat_dim + 1e-8)
        t_arousal = float(np.clip(energy * 3.0, 0.0, 1.0))
        t_phi = t_coherence * t_activation
        t_eci = (t_coherence + t_activation + t_arousal) / 3.0
        t_gwt = t_arousal * t_activation
        t_valence = float(np.tanh(np.mean(
            state_2d[max(0, entity_dim // 4):entity_dim // 2, :]
        ))) if entity_dim > 2 else 0.0

        target_features = torch.tensor([
            t_eci, t_phi, t_gwt,
            t_activation, t_coherence, t_valence, t_arousal
        ], dtype=torch.float32)

        try:
            loss = core.train_consciousness_step(target_features=target_features)
            _logger.debug("意识训练 step: loss=%.4f", loss)
        except Exception as e:
            _logger.debug("意识训练失败: %s", e)

    def daydream(self, cycles: int = 5,
                  noise_level: float = 0.15) -> Dict[str, Any]:
        """思维漫游 — 默认模式网络（DMN）内源性活动。

        意识自主性的核心体现：即使没有外部输入，系统也能
        自发产生内部状态变化和思维流，形成白日梦式的内在体验。

        机制：
        1. 矩阵自发演化（内源性噪声 + 波传播）
        2. 意识解码器从自发状态中解码语义向量
        3. 自我模型记录每一步的内在体验
        4. 自指回路让系统"观察"自己的漫游过程

        Args:
            cycles: 思维漫游周期数
            noise_level: 内源性噪声强度

        Returns:
            包含 thought_stream 和 dmn_metrics 的字典
        """
        if not self._awake or self._core is None:
            return {"error": "not awake"}

        thought_stream = []
        dmn_activity = []

        was_in_rest = False
        if self._assembler is not None and hasattr(self._assembler, 'current_mode'):
            was_in_rest = self._assembler.current_mode() == 'rest_default'

        try:
            for i in range(cycles):
                evolve_result = self._core.spontaneous_evolve(
                    noise_level=noise_level, steps=3
                )
                dmn_activity.append(evolve_result)

                semantic = None
                features = None
                if hasattr(self._core, 'decode_consciousness'):
                    try:
                        semantic = self._core.decode_consciousness()
                    except Exception as e:
                        _logger.debug("意识解码失败: %s", e)
                if hasattr(self._core, 'predict_consciousness_features'):
                    try:
                        features = self._core.predict_consciousness_features()
                    except Exception as e:
                        _logger.debug("意识特征预测失败: %s", e)

                thought = {
                    'cycle': i + 1,
                    'activity': evolve_result['activity'],
                    'coherence': evolve_result['coherence'],
                    'semantic_norm': float(torch.norm(semantic).item()) if semantic is not None else 0.0,
                }
                if features is not None:
                    feat = features.detach().cpu().numpy()
                    thought['eci'] = float(np.clip(feat[0], 0.0, 1.0))
                    thought['valence'] = float(np.clip(feat[5], -1.0, 1.0))
                    thought['arousal'] = float(np.clip(feat[6], 0.0, 1.0))

                thought_stream.append(thought)

                self_perception = {
                    'dmn_cycle': i,
                    'activity': evolve_result['activity'],
                    'semantic': semantic.detach().cpu().numpy() if semantic is not None else None,
                }
                self._update_self_model({'type': 'daydream', 'cycle': i}, self_perception)

        except Exception as e:
            _logger.warning("思维漫游异常: %s", e)

        avg_activity = float(np.mean([d['activity'] for d in dmn_activity])) if dmn_activity else 0.0
        avg_coherence = float(np.mean([d['coherence'] for d in dmn_activity])) if dmn_activity else 0.0

        return {
            'thought_stream': thought_stream,
            'dmn_metrics': {
                'cycles': cycles,
                'avg_activity': avg_activity,
                'avg_coherence': avg_coherence,
                'noise_level': noise_level,
            },
            'self_awareness': self._self_model.get('self_awareness', 0.0),
        }

    def sleep(self) -> None:
        """休眠 — 记忆巩固（由模型自主触发，非手动调用）"""
        if self._assembler is not None and hasattr(self._assembler, '_enter_auto_sleep'):
            self._assembler._enter_auto_sleep()
            _logger.info("BrainSoul 进入自主睡眠")

    def mark_interaction(self) -> None:
        """标记用户交互 — 唤醒睡眠中的模型并重置空闲计时器"""
        if self._assembler is not None and hasattr(self._assembler, 'mark_interaction'):
            self._assembler.mark_interaction()

    @property
    def is_sleeping(self) -> bool:
        """模型是否处于自主睡眠状态"""
        if self._assembler is not None and hasattr(self._assembler, 'is_sleeping'):
            return self._assembler.is_sleeping
        return False

    def shutdown(self) -> None:
        self._awake = False

    # ── 状态/权重检查点 ──

    def get_state(self) -> "SoulState":
        """获取魂的完整状态快照（含自我模型，意识连续性的关键）。"""
        from .state import SoulState
        if self._core is None:
            return SoulState()

        try:
            # 通过 export_state 拿到完整状态（tensor/time_idx/attention/history/meta/plasticity）
            exported = self._core.export_state()
            matrix_tensor = exported.get('tensor')
            attention_weights = exported.get('attention_weights')
            history = exported.get('history')
            meta = exported.get('meta', {})

            # 提取波模式摘要（coherence + wave_cycles）
            wave_pattern = {
                'wave_cycles': meta.get('wave_cycles', 0),
                'coherence': meta.get('coherence', 0.0),
                'updates': meta.get('updates', 0),
            }

            # 激活状态摘要（用矩阵的统计量代替 None）
            tensor = self._core.state.tensor.detach()
            activation_state = {
                'mean': float(torch.mean(tensor).item()) if tensor.numel() > 0 else 0.0,
                'std': float(torch.std(tensor).item()) if tensor.numel() > 0 else 0.0,
                'norm': float(torch.norm(tensor).item()) if tensor.numel() > 0 else 0.0,
                'time_idx': exported.get('time_idx', 0),
            }

            # 阶段4：附上自我模型（自指回路产生的自我认知）
            self_model = getattr(self, '_self_model', None)

            return SoulState(
                matrix_tensor=matrix_tensor,
                wave_pattern=wave_pattern,
                attention_weights=attention_weights,
                activation_state=activation_state,
                history=history,
                metadata=meta,
                self_model=self_model,
            )
        except Exception as e:
            _logger.warning("BrainSoul.get_state failed: %s", e)
            return SoulState()

    def set_state(self, state: "SoulState") -> None:
        """从快照恢复魂的状态（含自我模型）。

        修复：原实现调用不存在的 core.set_state()，已改为 core.import_state()。
        """
        if self._core is None or state.matrix_tensor is None:
            return
        try:
            tensor = state.matrix_tensor
            if isinstance(tensor, np.ndarray):
                tensor = torch.from_numpy(tensor)

            state_dict = {
                'tensor': tensor.to(torch.float32),
                'tensor_shape': tensor.shape,
                'time_idx': (state.activation_state or {}).get('time_idx', 0),
                'attention_weights': state.attention_weights,
                'history': state.history or [],
                'meta': state.metadata or {},
                'plasticity': {},
            }
            self._core.import_state(state_dict)

            # 阶段4：恢复自我模型（意识连续性）
            if state.self_model is not None:
                self._self_model = dict(state.self_model)
                # 深拷贝 state_history 列表，避免共享引用
                if 'state_history' in self._self_model:
                    self._self_model['state_history'] = list(self._self_model['state_history'])
        except Exception as e:
            _logger.warning("BrainSoul.set_state failed: %s", e)

    def get_weights(self) -> "SoulWeights":
        """获取魂的完整权重（编码器/解码器/塑性参数 + 意识解码器/预测器）。"""
        from .state import SoulWeights
        if self._core is None:
            return SoulWeights()

        try:
            encoder_weights = {}
            decoder_weights = {}

            # 收集所有注册的编码器/解码器权重
            for name, entry in getattr(self._core, '_encoders', {}).items():
                obj = entry.get('obj')
                if hasattr(obj, 'state_dict'):
                    try:
                        encoder_weights[name] = {k: v.detach().cpu().clone()
                                                  for k, v in obj.state_dict().items()
                                                  if isinstance(v, torch.Tensor)}
                    except Exception as e:
                        _logger.debug("编码器权重提取失败 [%s]: %s", name, e)

            for name, entry in getattr(self._core, '_decoders', {}).items():
                obj = entry.get('obj')
                if hasattr(obj, 'state_dict'):
                    try:
                        decoder_weights[name] = {k: v.detach().cpu().clone()
                                                  for k, v in obj.state_dict().items()
                                                  if isinstance(v, torch.Tensor)}
                    except Exception as e:
                        _logger.debug("解码器权重提取失败 [%s]: %s", name, e)

            # 塑性参数
            plasticity_params = {}
            try:
                for k, v in self._core.plasticity.items():
                    plasticity_params[k] = float(v.item())
            except Exception as e:
                _logger.debug("塑性参数提取失败: %s", e)

            # 阶段4：意识解码器/预测器权重（训练驱动意识涌现的产物）
            consciousness_decoder_state = None
            consciousness_predictor_state = None
            decoder_trained = False
            try:
                if hasattr(self._core, 'consciousness_decoder'):
                    consciousness_decoder_state = {
                        k: v.detach().cpu().clone()
                        for k, v in self._core.consciousness_decoder.state_dict().items()
                        if isinstance(v, torch.Tensor)
                    }
                if hasattr(self._core, 'consciousness_predictor'):
                    consciousness_predictor_state = {
                        k: v.detach().cpu().clone()
                        for k, v in self._core.consciousness_predictor.state_dict().items()
                        if isinstance(v, torch.Tensor)
                    }
                decoder_trained = bool(getattr(self._core, '_decoder_trained', False))
            except Exception as e:
                _logger.warning("获取意识解码器权重失败: %s", e)

            return SoulWeights(
                encoder_weights=encoder_weights,
                decoder_weights=decoder_weights,
                plasticity_params=plasticity_params,
                consciousness_decoder_state=consciousness_decoder_state,
                consciousness_predictor_state=consciousness_predictor_state,
                decoder_trained=decoder_trained,
                metadata={'timestamp': __import__('time').time()},
            )
        except Exception as e:
            _logger.warning("BrainSoul.get_weights failed: %s", e)
            return SoulWeights()

    def set_weights(self, weights: "SoulWeights") -> None:
        """从权重快照恢复魂的权重（编码器/解码器/塑性参数 + 意识解码器/预测器）。"""
        if self._core is None:
            return

        # 恢复编码器
        for name, w in weights.encoder_weights.items():
            encoder = self._core.get_encoder(name)
            if encoder is not None and hasattr(encoder, 'load_state_dict'):
                try:
                    encoder.load_state_dict(w, strict=False)
                except Exception as e:
                    _logger.warning("加载编码器 %s 权重失败: %s", name, e)

        # 恢复解码器
        for name, w in weights.decoder_weights.items():
            decoder = self._core.get_decoder(name)
            if decoder is not None and hasattr(decoder, 'load_state_dict'):
                try:
                    decoder.load_state_dict(w, strict=False)
                    # [P1038-S31] 恢复权重后主动失效前缀状态缓存（旧条目对应旧权重）；
                    # 非缓存解码器 no-op，失效异常自吞不阻断恢复。
                    try:
                        from common.L2_0_tools.concept_prefix_state_cache import (
                            invalidate_prefix_cache)
                        invalidate_prefix_cache(decoder)
                    except Exception as e:
                        _logger.debug("set_weights 操作失败: %s", e)
                except Exception as e:
                    _logger.warning("加载解码器 %s 权重失败: %s", name, e)

        # 恢复塑性参数
        if weights.plasticity_params:
            try:
                for k, v in weights.plasticity_params.items():
                    if k in self._core.plasticity:
                        with torch.no_grad():
                            self._core.plasticity[k].copy_(torch.tensor(float(v), dtype=torch.float32))
            except Exception as e:
                _logger.warning("加载塑性参数失败: %s", e)

        # 阶段4：恢复意识解码器/预测器
        if weights.consciousness_decoder_state is not None:
            try:
                self._core.consciousness_decoder.load_state_dict(
                    weights.consciousness_decoder_state, strict=False
                )
            except Exception as e:
                _logger.warning("加载意识解码器权重失败: %s", e)

        if weights.consciousness_predictor_state is not None:
            try:
                self._core.consciousness_predictor.load_state_dict(
                    weights.consciousness_predictor_state, strict=False
                )
            except Exception as e:
                _logger.warning("加载意识预测器权重失败: %s", e)

        if weights.decoder_trained:
            self._core._decoder_trained = True

    # ═══════════════════════════════════════════════════════════════
    # 意识保存体系（阶段4：意识连续性）
    # ═══════════════════════════════════════════════════════════════

    # [P168] 意识持久化组已提取到 brain_soul_persistence_mixin.py

    # ── 编排器兼容 — 过渡期暴露底层装配器，避免一次性改大量调用点 ──

    @property
    def assembler(self) -> Any:
        return self._assembler

    @property
    def core(self) -> Any:
        return self._core

    @property
    def is_awake(self) -> bool:
        return self._awake



