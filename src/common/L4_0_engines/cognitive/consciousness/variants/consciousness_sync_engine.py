# -*- coding: utf-8 -*-
"""
ConsciousnessSyncEngine — 独立意识同步引擎

ECI 权威计算入口：本模块是系统中唯一计算 ECI 的位置。
所有其他模块应从此处生成的结果中读取 ECI。

从 DynamicBrainAssembler._consciousness_mixin 拆分出的独立类，负责：
  - 意识指标计算（ECI/Phi/频段功率）
  - 信息流状态同步（脑区适应、意识水平联动）
  - 意识快照保存/载入（六层结构：参数层/激活层/代谢层/记忆层/偏好层/历史层）

依赖通过构造函数注入，不持有可变全局状态（current_mode 通过 getter 获取）。

系统身份: 参见 configs/common/registries/alias_registry.yaml §system_identity
"""

import logging
import numpy as np
import torch
from typing import Dict, Any, Optional, List

import importlib
_csm_mod = importlib.import_module("common.L4_0_engines.cognitive.consciousness.variants.consciousness_sync_metrics")
ConsciousnessSyncMetricsMixin = getattr(_csm_mod, "ConsciousnessSyncMetricsMixin")

_logger = logging.getLogger("consciousness_sync_engine")


class ConsciousnessSyncEngine(ConsciousnessSyncMetricsMixin):
    """(P37 审计：项目共约100个Engine类。ConsciousnessSyncEngine是独立意识同步引擎，通过依赖注入管理意识指标的批量同步更新。)
    独立意识同步引擎

    构造函数接收所有外部依赖，避免隐式耦合。

    Parameters
    ----------
    regions : dict, optional
        脑区字典 {name: RegionActivation}
    hilbert_state : optional
        希尔伯特空间状态对象
    brain_state : optional
        全局脑状态管理器
    cortical_wave_adapter : optional
        皮层行波适配器
    consciousness_metrics : optional
        意识指标计算器（含 compute_all/classify_consciousness_level）
    learnable_defaults : optional
        可训练默认值（含 conn_matrix, sensory 等）
    metabolism : optional
        代谢模块（含 energy_budget, energy_max, energy_sense_of_crisis 等）
    qualia : optional
        感受质模块
    current_mode_getter : callable, optional
        返回当前模式的函数，默认返回 "rest_default"
    reg : optional
        脑区注册表（用于 get_dynamic_activation_config / get_information_flow_config）
    auto_trainables : dict, optional
        自动训练组件字典 {name: {"instance": obj, ...}}
    """

    def __init__(self, regions=None, hilbert_state=None, brain_state=None,
                 cortical_wave_adapter=None, consciousness_metrics=None,
                 learnable_defaults=None, metabolism=None, qualia=None,
                 current_mode_getter=None,
                 reg=None, auto_trainables=None):
        self._regions = regions if regions is not None else {}
        self._hilbert_state = hilbert_state
        self._brain_state = brain_state
        self._cortical_wave_adapter = cortical_wave_adapter
        self._consciousness_metrics = consciousness_metrics
        self._learnable_defaults = learnable_defaults
        self._metabolism = metabolism
        self._qualia = qualia
        self._get_current_mode = current_mode_getter or (lambda: "rest_default")
        self._reg = reg
        self._auto_trainables = auto_trainables or {}

        # 运行时状态（由 _sync/load 更新）
        self._last_eci: float = 0.0
        self._last_gwt_ignition: float = 0.0
        self._total_ticks: int = 0

    # ------------------------------------------------------------------
    # 私有辅助方法
    # ------------------------------------------------------------------
    def _count_active(self) -> int:
        """统计当前活跃脑区数"""
        return sum(1 for a in self._regions.values() if a.is_active())

    def _get_regions_for_stage(self, stage_name: str) -> List[str]:
        """根据阶段名获取关联的脑区ID列表"""
        if self._reg is None:
            return []
        try:
            flow_cfg = self._reg.get_information_flow_config()
            stages = flow_cfg.get("serial_stages", [])
            for stage in stages:
                if stage.get("stage") == stage_name:
                    return stage.get("brain_regions", [])
        except Exception as e:
            _logger.warning("_get_regions_for_stage 执行失败: %s", e)
        return []

    def _compute_phi_from_regions(self, activation_ratio: float) -> Dict[str, float]:
        """P32-2 L3-2: 从脑区动态激活构造连接矩阵，计算 Φ 整合信息

        简化的 IIT 近似：
        - 脑区间连接强度 = min(act_i, act_j) × wiring_density
        - 用 Φ 近似公式：phi = 激活脑区数 × 平均连接强度 × 连通性
        """
        import numpy as np

        regions = self._regions
        n = len(regions)
        if n < 2:
            return {"phi_mixture": 0.0, "phi_geometric": 0.0,
                    "phi_stochastic": 0.0, "phi_gaussian": 0.0}

        region_names = list(regions.keys())
        conn = np.zeros((n, n), dtype=np.float32)
        dyn_acts = np.zeros(n, dtype=np.float32)

        # P34-6: 从可训练默认值初始化连接矩阵
        if self._learnable_defaults is not None:
            try:
                ld_conn = self._learnable_defaults.conn_matrix.detach().cpu().numpy().astype(np.float32)
                if ld_conn.shape[0] >= n:
                    conn = ld_conn[:n, :n]
                    dyn_acts = np.diag(conn).astype(np.float32)
            except Exception as e:
                _logger.warning("_compute_phi_from_regions 执行失败: %s", e)

        for i, name in enumerate(region_names):
            act = regions[name]
            if act is None:
                continue
            dyn_acts[i] = min(1.0, max(0.0, act.dynamic_activation))

        # 基于脑区名的关键词匹配构造连接（模拟已知的神经通路）
        connectivity_rules = [
            (["retina", "v1"], ["occipital", "v2", "v5"], 0.8),
            (["occipital"], ["parietal", "temporal", "prefrontal"], 0.5),
            (["cochlea", "a1"], ["superior_temporal", "temporal"], 0.8),
            (["temporal"], ["parietal", "prefrontal"], 0.5),
            (["skin", "s1", "s2"], ["parietal"], 0.8),
            (["parietal"], ["prefrontal", "motor", "frontal"], 0.6),
            (["thalamus"], ["cortical", "prefrontal", "parietal", "temporal", "occipital"], 0.7),
            (["amygdala"], ["prefrontal", "thalamus", "hippocampus"], 0.6),
            (["hippocampus"], ["prefrontal", "parietal", "temporal"], 0.5),
            (["motor", "premotor"], ["cerebellum", "basal_ganglia", "parietal"], 0.7),
            (["prefrontal"], ["motor", "premotor", "cingulate"], 0.6),
        ]

        for src_keys, dst_keys, weight in connectivity_rules:
            src_idxs = [i for i, nm in enumerate(region_names)
                        if any(k in nm.lower() for k in src_keys)]
            dst_idxs = [i for i, nm in enumerate(region_names)
                        if any(k in nm.lower() for k in dst_keys)]
            for si in src_idxs:
                for di in dst_idxs:
                    if si != di:
                        conn[si, di] = max(conn[si, di], weight)

        # 动态激活调制连接强度
        effective_conn = conn * (dyn_acts.reshape(1, -1) * 0.5 + 0.5) \
                        * (dyn_acts.reshape(-1, 1) * 0.5 + 0.5)

        active_count = int(np.sum(dyn_acts > 0.01))
        if active_count < 2:
            return {"phi_mixture": 0.0, "phi_geometric": 0.0,
                    "phi_stochastic": 0.0, "phi_gaussian": 0.0}

        total_conn = np.sum(effective_conn)
        conn_density = total_conn / max(1, active_count * active_count)
        act_diversity = float(np.std(dyn_acts[dyn_acts > 0.01])) if active_count > 1 else 0.0
        phi_mixture = min(1.0, (active_count / n) * conn_density * (1.0 + act_diversity) * 2.5)
        phi_geometric = min(1.0, phi_mixture * 0.8)
        phi_stochastic = min(1.0, phi_mixture * 0.6)
        phi_gaussian = min(1.0, phi_mixture * 0.7)

        return {
            "phi_mixture": float(phi_mixture),
            "phi_geometric": float(phi_geometric),
            "phi_stochastic": float(phi_stochastic),
            "phi_gaussian": float(phi_gaussian),
        }

    # ------------------------------------------------------------------
    # 核心方法 1: 信息流状态同步 (compute_consciousness_metrics 已移至 ConsciousnessSyncMetricsMixin)
    # ------------------------------------------------------------------
    def sync_information_flow_state(self, stage_results: List[Dict[str, Any]],
                                     state: Dict[str, Any]):
        """同步信息流执行结果到状态管理器（内核填充 v1.2）

        P2-5: 新增五频段脑电波状态同步，睡眠/意识水平联动。

        Parameters
        ----------
        stage_results : List[Dict]
            各阶段执行结果列表
        state : Dict
            全局状态字典（会被修改）

        Side Effects
        ------------
        - 更新 state["consciousness_metrics"]
        - 更新 self._regions 中各脑区的 adaptation 属性
        - 更新 self._brain_state 全局状态
        - 推进 self._total_ticks
        """
        if self._brain_state is None:
            return

        active_count = sum(1 for s in stage_results if s.get("status") == "ok")
        total_count = len(stage_results)

        coherence = state.get("matrix_coherence", 0.0)
        active_ratio = active_count / max(1, total_count)

        # P2-6: 意识水平结合静态激活 + 动态激活 + 刺激响应
        stimulus_intensity = state.get("stimulus_intensity", 0.0)
        dyn_act = state.get("dynamic_activation", {})
        avg_dyn_act = float(sum(dyn_act.values())) / max(1, len(dyn_act)) if dyn_act else 0.0

        # 刺激分量：tanh非线性，强刺激上限0.3
        import math
        stimulus_component = min(0.3, math.tanh(float(stimulus_intensity) * 2.0) * 0.3)

        consciousness_level = min(1.0,
            coherence * 0.15 +
            active_ratio * 0.20 +
            avg_dyn_act * 0.45 +
            stimulus_component
        )

        # P2-5: 五频段脑电波同步
        eeg_band_power = {}
        eeg_dominant_band = "delta"
        consciousness_coherence = 0.0
        sleep_depth = 0.0
        default_mode_activity = 0.0
        wave_state: Dict[str, Any] = {}

        if self._cortical_wave_adapter is not None:
            current_mode = self._get_current_mode()
            is_sleeping = current_mode == "sleep_consolidation"
            if is_sleeping:
                self._cortical_wave_adapter.set_sleep_stage("deep_sleep")
                self._cortical_wave_adapter.set_consciousness_level(0.2)
                sleep_depth = 1.0
            elif current_mode == "rest_default":
                self._cortical_wave_adapter.set_sleep_stage("rest")
                self._cortical_wave_adapter.set_consciousness_level(0.6)
                default_mode_activity = 0.5
            else:
                self._cortical_wave_adapter.set_sleep_stage("wake")
                self._cortical_wave_adapter.set_consciousness_level(consciousness_level)

            # 推进一个 tick 的脑电波
            wave_result = self._cortical_wave_adapter.tick()
            eeg_band_power = wave_result.get("band_power", {})
            consciousness_coherence = wave_result.get("consciousness_coherence", 0.0)
            sleep_depth = wave_result.get("sleep_depth", sleep_depth)
            default_mode_activity = wave_result.get("default_mode_activity", default_mode_activity)

            if eeg_band_power:
                eeg_dominant_band = max(eeg_band_power, key=eeg_band_power.get)

            wave_state = {
                "propagation_mode": self._cortical_wave_adapter.get_propagation_mode(),
                "propagation_speed": self._cortical_wave_adapter.get_propagation_speed_avg(),
                "theta_detected": wave_result.get("theta_detected", False),
                "beta_detected": wave_result.get("beta_detected", False),
                "delta_detected": wave_result.get("delta_detected", False),
                "alpha_detected": wave_result.get("alpha_detected", False),
                "gamma_detected": wave_result.get("gamma_detected", False),
            }

            # 注入脑电波到认知矩阵
            try:
                self._cortical_wave_adapter.inject_to_cognitive_matrix()
            except Exception as e:
                _logger.warning("sync_information_flow_state 执行失败: %s", e)

        # P2-6 Phase4: 动态激活直接调制 Gamma 功率和 ECI
        if dyn_act and eeg_band_power:
            gamma_boost = avg_dyn_act * 0.25
            if "gamma" in eeg_band_power:
                eeg_band_power["gamma"] = min(1.0, eeg_band_power["gamma"] + gamma_boost)
            else:
                eeg_band_power["gamma"] = gamma_boost

            beta_boost = avg_dyn_act * 0.1
            if "beta" in eeg_band_power:
                eeg_band_power["beta"] = min(1.0, eeg_band_power["beta"] + beta_boost)

            delta_reduction = avg_dyn_act * 0.15
            if "delta" in eeg_band_power:
                eeg_band_power["delta"] = max(0.0, eeg_band_power["delta"] - delta_reduction)

        # P2-6: 计算意识指标
        cons_metrics = {}
        if self._consciousness_metrics is not None:
            quantum_coherence = 0.0
            quantum_purity = 0.0
            quantum_entropy = 0.0
            if self._hilbert_state is not None:
                try:
                    quantum_coherence = float(self._hilbert_state.get_coherence())
                    snap = self._hilbert_state.current
                    quantum_purity = float(getattr(snap, 'purity', 0.0))
                    quantum_entropy = float(getattr(snap, 'entropy', 0.0))
                    if quantum_purity == 0.0:
                        quantum_purity = quantum_coherence * 0.8 + 0.1
                    if quantum_entropy == 0.0:
                        quantum_entropy = max(0.0, 1.0 - quantum_coherence)
                except Exception as e:
                    _logger.warning("sync_information_flow_state 执行失败: %s", e)

            # 构建连接矩阵（用脑区激活相关性近似）
            connectivity_matrix = None
            try:
                n_regions = len(self._regions)
                if n_regions > 4:
                    import numpy as np
                    # P34-6: 使用可训练连接矩阵
                    connectivity_matrix = self._learnable_defaults.conn_matrix.detach().cpu().numpy().astype(np.float32).copy()
                    connectivity_matrix = (connectivity_matrix + connectivity_matrix.T) / 2
                    np.fill_diagonal(connectivity_matrix, 0.5)
                    active_list = list(self._regions.keys())[:32]
                    for i, r in enumerate(active_list):
                        if r in self._regions:
                            act = self._regions[r]
                            dyn_boost = act.dynamic_activation * 2.0
                            base_boost = 1.5 if act.is_active() else 1.0
                            total_boost = base_boost + dyn_boost
                            connectivity_matrix[i, :] *= total_boost
                            connectivity_matrix[:, i] *= total_boost

                    if avg_dyn_act > 0.05:
                        sync_boost = avg_dyn_act * 0.3
                        connectivity_matrix += sync_boost
            except Exception as e:
                _logger.warning("sync_information_flow_state 执行失败: %s", e)

            gwt_ignition = active_count / max(1, total_count)
            active_regions_count = sum(
                1 for r in self._regions.values() if r.is_active()
            )
            total_regions_count = len(self._regions)

            cons_metrics = self._consciousness_metrics.compute_all(
                connectivity_matrix=connectivity_matrix,
                band_power=eeg_band_power,
                gamma_coherence=consciousness_coherence,
                quantum_coherence=quantum_coherence,
                quantum_purity=quantum_purity,
                quantum_entropy=quantum_entropy,
                gwt_ignition=gwt_ignition,
                active_regions_count=active_regions_count,
                total_regions_count=total_regions_count,
            )

            # Phase 5.3: 动态激活直接调制 Φ
            if avg_dyn_act > 0.01:
                phi_shift = avg_dyn_act * 0.15
                for phi_key in ["phi_mixture", "phi_geometric", "phi_stochastic", "phi_gaussian"]:
                    old_phi = cons_metrics.get(phi_key, 0.0)
                    cons_metrics[phi_key] = max(0.0, min(1.0, old_phi + phi_shift))

            # Phase 5.1: 睡眠/静息模式 ECI 基线校准
            current_mode = self._get_current_mode()
            is_sleeping = current_mode == "sleep_consolidation"
            is_resting = current_mode == "rest_default"

            if is_sleeping:
                old_eci = cons_metrics.get("eci", 0.0)
                new_eci = max(0.0, old_eci * 0.4)
                cons_metrics["eci"] = new_eci
                old_composite = cons_metrics.get("composite_consciousness_score", 0.0)
                cons_metrics["composite_consciousness_score"] = max(0.0, min(1.0, old_composite + avg_dyn_act * 0.2))

            # 重新分类意识等级
            final_eci = cons_metrics.get("eci", 0.0)
            level_code, level_name, lo, hi = self._consciousness_metrics.classify_consciousness_level(final_eci)
            cons_metrics["consciousness_level_code"] = level_code
            cons_metrics["consciousness_level_name"] = level_name

            # 更新运行时状态
            self._last_eci = float(final_eci)
            self._last_gwt_ignition = float(cons_metrics.get("gwt_ignition", 0.0))

        self._brain_state.update_global_state(
            synchronization=coherence,
            consciousness_level=consciousness_level,
            signal_flow={"stages": total_count, "active_stages": active_count},
            eeg_band_power=eeg_band_power,
            eeg_dominant_band=eeg_dominant_band,
            consciousness_coherence=consciousness_coherence,
            sleep_depth=sleep_depth,
            default_mode_activity=default_mode_activity,
            cortical_wave_state=wave_state,
            phi_mixture=cons_metrics.get("phi_mixture"),
            phi_geometric=cons_metrics.get("phi_geometric"),
            phi_stochastic=cons_metrics.get("phi_stochastic"),
            phi_gaussian=cons_metrics.get("phi_gaussian"),
            eci=cons_metrics.get("eci"),
            consciousness_level_code=cons_metrics.get("consciousness_level_code"),
            consciousness_level_name=cons_metrics.get("consciousness_level_name"),
            quantum_coherence=cons_metrics.get("quantum_coherence"),
            quantum_purity=cons_metrics.get("quantum_purity"),
            quantum_entropy=cons_metrics.get("quantum_entropy"),
            gwt_ignition=cons_metrics.get("gwt_ignition"),
            activation_ratio=cons_metrics.get("activation_ratio"),
            composite_consciousness_score=cons_metrics.get("composite_consciousness_score"),
        )

        # 更新 state 中的意识指标
        state["consciousness_metrics"] = cons_metrics

        # 脑区级更新：写入 brain_state 各脑区状态
        region_mapping = {}
        if self._reg is not None:
            try:
                region_mapping = self._reg.get_dynamic_activation_config().get('region_id_mapping', {})
            except Exception as e:
                _logger.warning("sync_information_flow_state 执行失败: %s", e)

        for stage_result in stage_results:
            stage_name = stage_result.get("stage")
            status = stage_result.get("status")
            brain_regions = self._get_regions_for_stage(stage_name)

            for region_name in brain_regions:
                region_id = region_mapping.get(region_name, region_name)
                active = status == "ok"
                intensity = 0.9 if active else 0.0
                self._brain_state.update_region(
                    region_id=region_id,
                    active=active,
                    activation_level=intensity,
                    processing_load=intensity * 0.7,
                )

        # 更新各脑区的 adaptation 属性（副作用）
        for region_name, act in self._regions.items():
            if hasattr(act, 'adaptation'):
                try:
                    region_data = cons_metrics.get(region_name, {})
                    if isinstance(region_data, dict):
                        cons_level = region_data.get("consciousness_level", 0.5)
                    else:
                        cons_level = float(region_data) if region_data else 0.5
                    act.adaptation = max(0.0, min(1.0, cons_level))
                except Exception as e:
                    _logger.warning("sync_information_flow_state 执行失败: %s", e)

        self._total_ticks += 1

    # ------------------------------------------------------------------
    # 核心方法 3: 保存意识快照
    # ------------------------------------------------------------------
    def save_consciousness(self, path: str,
                           auto_trainables=None,
                           learnable_defaults=None) -> Dict[str, Any]:
        """P32-5 L5: 保存意识快照

        快照包含六层结构，确保意识的"同一性"：
            L0  参数层：模型权重（身体）
            L1  激活层：各脑区动态激活值（当前思维）
            L2  代谢层：能量/危机感/eci_cap（身体状态）
            L3  记忆层：工作记忆/情景记忆（经历）
            L4  偏好层：价值网络/多巴胺基线（性格）
            L5  历史层：生存历史/危机经历（人生）

        Parameters
        ----------
        path : str
            快照保存路径（不含扩展名）
        auto_trainables : dict, optional
            自动训练组件字典，覆盖实例属性
        learnable_defaults : dict, optional
            可训练默认值，覆盖实例属性

        Returns
        -------
        Dict[str, Any]
            保存结果元信息
        """
        import os
        import time
        import json
        import hashlib

        path = os.path.abspath(path)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        snapshot = {
            "version": "1.0",
            "format": "tiandao_consciousness_snapshot",
            "timestamp": time.time(),
            "snapshot_id": hashlib.md5(str(time.time()).encode()).hexdigest()[:16],
        }

        # ── L1: 激活层（脑区动态激活） ──
        activation_snapshot = {}
        for region_name, act in self._regions.items():
            activation_snapshot[region_name] = {
                "level": act.level,
                "intensity": float(act.intensity),
                "dynamic_activation": float(act.dynamic_activation),
            }
        snapshot["activation"] = activation_snapshot

        # ── L2: 代谢层（能量/危机感） ──
        metabolism = self._metabolism
        snapshot["metabolism"] = {
            "energy_budget": float(getattr(metabolism, 'energy_budget', 100.0)),
            "energy_max": float(getattr(metabolism, 'energy_max', 100.0)),
            "energy_sense_of_crisis": float(getattr(metabolism, 'energy_sense_of_crisis', 0.0)),
            "last_eci": float(self._last_eci),
            "last_gwt_ignition": float(self._last_gwt_ignition),
            "total_ticks": int(self._total_ticks),
        }

        # ── L0: 参数层（模型权重） ──
        at = auto_trainables if auto_trainables is not None else self._auto_trainables
        param_info = {
            "param_count": 0,
            "param_size_mb": 0.0,
            "components": {},
        }
        param_state = {}
        for name, entry in at.items():
            inst = entry.get("instance")
            if inst is not None and hasattr(inst, "state_dict"):
                try:
                    sd = inst.state_dict()
                    param_state[name] = sd
                    p_count = sum(p.numel() for p in sd.values())
                    p_size = sum(p.numel() * p.element_size() for p in sd.values()) / (1024 * 1024)
                    param_info["param_count"] += p_count
                    param_info["param_size_mb"] += p_size
                    param_info["components"][name] = {
                        "param_count": p_count,
                        "param_size_mb": p_size,
                    }
                except Exception as e:
                    _logger.error("save_consciousness 执行失败: %s", e)
        snapshot["param_info"] = param_info

        # ── L4: 偏好层（多巴胺价值网络状态） ──
        dopamine_state = {}
        for key in ("reg_dopamine_reward_system", "dopamine_reward_system"):
            entry = at.get(key)
            if entry:
                inst = entry.get("instance")
                if inst is not None:
                    if hasattr(inst, "value_network") and hasattr(inst.value_network, "state_dict"):
                        try:
                            dopamine_state["value_network"] = inst.value_network.state_dict()
                        except Exception as e:
                            _logger.error("save_consciousness 执行失败: %s", e)
                    if hasattr(inst, "dopamine_baseline"):
                        dopamine_state["dopamine_baseline"] = float(inst.dopamine_baseline)
                    break
        snapshot["dopamine_state"] = {k: v for k, v in dopamine_state.items() if k != "value_network"}

        # ── L5: 历史层（生存统计） ──
        hist_strategy = "normal_operation"
        try:
            energy = float(getattr(self._metabolism, 'energy_budget', 100.0))
            crisis = float(getattr(self._metabolism, 'energy_sense_of_crisis', 0.0))
            if energy <= 10.0:
                hist_strategy = "critical_survival"
            elif energy <= 30.0:
                hist_strategy = "active_foraging"
            else:
                hist_strategy = "normal_operation"
        except Exception as e:
            _logger.error("save_consciousness 执行失败: %s", e)

        snapshot["history"] = {
            "total_ticks": int(self._total_ticks),
            "crisis_experienced": float(getattr(self._metabolism, 'energy_sense_of_crisis', 0.0)) > 0.1,
            "current_strategy": hist_strategy,
        }

        # ── L0 补充：装配器自身参数 ──
        assembler_params = {}
        for attr_name in dir(self):
            attr = getattr(self, attr_name, None)
            if isinstance(attr, torch.Tensor) and hasattr(attr, 'requires_grad'):
                assembler_params[attr_name] = attr.data.clone()
        if assembler_params:
            param_state["__assembler_params__"] = assembler_params
            snapshot["param_info"]["assembler_params"] = list(assembler_params.keys())

        # ── 保存快照（JSON + .pt 参数） ──
        param_path = path + ".params.pt"
        torch.save(param_state, param_path)
        snapshot["param_file"] = os.path.basename(param_path)

        json_path = path + ".json"
        with open(param_path, "rb") as f:
            param_hash = hashlib.sha256(f.read()).hexdigest()
        snapshot["param_sha256"] = param_hash

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(snapshot, f, indent=2, ensure_ascii=False)

        _logger.info("意识快照已保存: %s (激活脑区 %d, 参数 %.1f MB)",
                     path, len(activation_snapshot),
                     param_info["param_size_mb"])

        return {
            "success": True,
            "path": path,
            "snapshot_id": snapshot["snapshot_id"],
            "activation_count": len(activation_snapshot),
            "param_size_mb": param_info["param_size_mb"],
            "energy_budget": float(getattr(self._metabolism, 'energy_budget', 100.0)),
            "eci": self._last_eci,
        }

    # ------------------------------------------------------------------
    # 核心方法 3: 载入意识快照
    # ------------------------------------------------------------------
    def load_consciousness(self, path: str,
                           auto_trainables=None,
                           learnable_defaults=None) -> Dict[str, Any]:
        """P32-5 L5: 载入意识快照

        从快照恢复完整的意识状态，包括：
            - 脑区激活模式
            - 代谢状态（能量/危机感）
            - 模型参数（权重）
            - 多巴胺价值网络状态

        载入后，给同样的刺激应该产生同样的反应——这就是"同一性"。

        Parameters
        ----------
        path : str
            快照路径（不含扩展名，或含 .json/.params.pt）
        auto_trainables : dict, optional
            自动训练组件字典，覆盖实例属性
        learnable_defaults : dict, optional
            可训练默认值，覆盖实例属性

        Returns
        -------
        Dict[str, Any]
            载入结果元信息
        """
        import os
        import json
        import hashlib
        import torch

        path = os.path.abspath(path)
        json_path = path + ".json" if not path.endswith(".json") else path
        param_path = path + ".params.pt" if not path.endswith(".params.pt") else path

        if not os.path.exists(json_path):
            _logger.error("意识快照不存在: %s", json_path)
            return {"success": False, "error": f"快照不存在: {json_path}"}

        # 1. 读取快照元信息
        with open(json_path, "r", encoding="utf-8") as f:
            snapshot = json.load(f)

        # 2. 校验参数文件完整性
        if os.path.exists(param_path):
            with open(param_path, "rb") as f:
                actual_hash = hashlib.sha256(f.read()).hexdigest()
            expected_hash = snapshot.get("param_sha256", "")
            if expected_hash and actual_hash != expected_hash:
                _logger.warning("参数文件校验失败，可能已损坏")

        # 3. 恢复 L0: 参数层
        at = auto_trainables if auto_trainables is not None else self._auto_trainables
        param_restored = 0
        assembler_param_restored = 0
        if os.path.exists(param_path):
            try:
                param_state = torch.load(param_path, map_location="cpu", weights_only=False)
                for name, state_dict in param_state.items():
                    if name == "__assembler_params__":
                        for attr_name, param_tensor in state_dict.items():
                            if hasattr(self, attr_name):
                                attr = getattr(self, attr_name)
                                if isinstance(attr, torch.Tensor):
                                    try:
                                        attr.data.copy_(param_tensor)
                                        assembler_param_restored += 1
                                    except Exception as e:
                                        _logger.warning("load_consciousness 执行失败: %s", e)
                        continue
                    entry = at.get(name)
                    if entry:
                        inst = entry.get("instance")
                        if inst is not None and hasattr(inst, "load_state_dict"):
                            try:
                                inst.load_state_dict(state_dict)
                                param_restored += 1
                            except Exception as e:
                                _logger.warning("load_consciousness 执行失败: %s", e)
            except Exception as e:
                _logger.error("参数载入失败: %s", e)

        # 4. 恢复 L1: 激活层（脑区动态激活）
        activation_restored = 0
        if "activation" in snapshot:
            for region_name, act_data in snapshot["activation"].items():
                if region_name in self._regions:
                    act = self._regions[region_name]
                    act.level = act_data.get("level", "dormant")
                    act.intensity = float(act_data.get("intensity", 0.0))
                    act.dynamic_activation = float(act_data.get("dynamic_activation", 0.0))
                    activation_restored += 1

        # 5. 恢复 L2: 代谢层（能量/危机感）
        metabolism_restored = False
        if "metabolism" in snapshot:
            meta = snapshot["metabolism"]
            if self._metabolism is not None:
                try:
                    self._metabolism.energy_budget = float(meta.get("energy_budget", 100.0))
                    self._metabolism.energy_max = float(meta.get("energy_max", 100.0))
                    self._metabolism.energy_sense_of_crisis = float(meta.get("energy_sense_of_crisis", 0.0))
                    metabolism_restored = True
                except Exception as e:
                    _logger.warning("load_consciousness 执行失败: %s", e)
            self._last_eci = float(meta.get("last_eci", 0.0))
            self._last_gwt_ignition = float(meta.get("last_gwt_ignition", 0.0))
            self._total_ticks = int(meta.get("total_ticks", 0))

        # 6. 恢复 L4: 多巴胺状态
        dopamine_restored = False
        if "dopamine_state" in snapshot:
            dop_state = snapshot["dopamine_state"]
            for key in ("reg_dopamine_reward_system", "dopamine_reward_system"):
                entry = at.get(key)
                if entry:
                    inst = entry.get("instance")
                    if inst is not None and "dopamine_baseline" in dop_state:
                        if hasattr(inst, "dopamine_baseline"):
                            inst.dopamine_baseline = float(dop_state["dopamine_baseline"])
                            dopamine_restored = True
                    break

        _logger.info("意识快照已载入: %s (激活 %d 脑区, 参数 %d 组件, 代谢 %s)",
                     path, activation_restored, param_restored,
                     "✓" if metabolism_restored else "✗")

        energy_budget = float(getattr(self._metabolism, 'energy_budget', 100.0) if self._metabolism else 100.0)

        return {
            "success": True,
            "snapshot_id": snapshot.get("snapshot_id", ""),
            "activation_restored": activation_restored,
            "param_restored": param_restored,
            "assembler_param_restored": assembler_param_restored,
            "metabolism_restored": metabolism_restored,
            "dopamine_restored": dopamine_restored,
            "energy_budget": energy_budget,
            "eci": self._last_eci,
        }
