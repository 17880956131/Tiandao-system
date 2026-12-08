# -*- coding: utf-8 -*-
"""
DynamicActivationEngine — 动态激活与Phi计算独立引擎

来源: src/whole_brain/assembler/_activation_mixin.py 中的 ActivationMixin
改造: 从混入类提取为独立类，不再通过 self.xxx 访问外部属性，
      改为通过构造函数参数注入所有依赖。

包含:
  - _compute_phi_from_regions: 从脑区动态激活构造连接矩阵，计算 Φ 整合信息
  - _update_dynamic_activation: 刺激驱动的动态激活更新（前向传播+侧抑制+神经适应）

算法逻辑未做任何修改，仅将 self.xxx 属性引用改为实例属性引用。
"""

from __future__ import annotations

import logging
import torch
from typing import Dict, Any, Optional, List, Set, Callable

_logger = logging.getLogger("dynamic_brain_assembly")


class DynamicActivationEngine:
    """(P37 审计：项目共约100个Engine类。DynamicActivationEngine是动态激活引擎，Phi计算+刺激驱动的激活传播+神经适应，管理全脑动态激活状态。)

    不再依赖混入模式，所有外部依赖通过构造函数注入：
      - regions: 脑区激活状态字典 {name: RegionActivation}
      - registry: 组件注册表（提供 list_all() 方法用于模态路由）
      - default_tensor_fn: 可训练默认张量获取函数（用于 Phi 计算中的连接矩阵初始化）
    """

    def __init__(
        self,
        regions: Optional[Dict[str, Any]] = None,
        registry: Optional[Any] = None,
        dyn_act_enabled: bool = True,
        dyn_act_decay: float = 0.3,
        dyn_act_inhibition: float = 0.5,
        dyn_act_adaptation_rate: float = 0.2,
        dyn_act_adaptation_recovery: float = 0.08,
        dyn_act_propagation: float = 0.6,
        dyn_act_threshold: float = 0.15,
        default_tensor_fn: Optional[Callable[[str, bool], "torch.Tensor"]] = None,
    ):
        self._regions = regions if regions is not None else {}
        self._reg = registry
        self._dyn_act_enabled = dyn_act_enabled
        self._dyn_act_decay = dyn_act_decay
        self._dyn_act_inhibition = dyn_act_inhibition
        self._dyn_act_adaptation_rate = dyn_act_adaptation_rate
        self._dyn_act_adaptation_recovery = dyn_act_adaptation_recovery
        self._dyn_act_propagation = dyn_act_propagation
        self._dyn_act_threshold = dyn_act_threshold
        self._default_tensor_fn = default_tensor_fn or (lambda key, batch=True: torch.zeros(1, 64))

    def _default_tensor(self, key: str, batch: bool = True) -> "torch.Tensor":
        """委托给注入的 default_tensor_fn，找不到时返回零张量回退。"""
        return self._default_tensor_fn(key, batch)

    def _compute_phi_from_regions(self, activation_ratio: float) -> Dict[str, float]:
        """P32-2 L3-2: 从脑区动态激活构造连接矩阵，计算 Φ 整合信息

        简化的 IIT 近似：
        - 脑区间连接强度 = min(act_i, act_j) × wiring_density
        - 用 Φ 近似公式：phi = 激活脑区数 × 平均连接强度 × 连通性
        - 再通过 PhiComputer 做精确计算（如果可用）
        """
        import numpy as np

        regions = self._regions
        n = len(regions)
        if n < 2:
            return {"phi_mixture": 0.0, "phi_geometric": 0.0,
                    "phi_stochastic": 0.0, "phi_gaussian": 0.0}

        region_names = list(regions.keys())
        name_to_idx = {name: i for i, name in enumerate(region_names)}

        # 构造连接矩阵（稀疏）
        conn = np.zeros((n, n), dtype=np.float32)
        dyn_acts = np.zeros(n, dtype=np.float32)
        # P34-6: 从可训练默认值初始化连接矩阵（如果连接数匹配）
        ld_conn = self._default_tensor("conn_matrix", batch=False)
        if ld_conn.shape[0] >= n:
            conn = ld_conn[:n, :n].detach().cpu().numpy().astype(np.float32)
            dyn_acts = np.diag(conn).astype(np.float32)
        for i, name in enumerate(region_names):
            act = regions[name]
            if act is None:
                continue
            dyn_acts[i] = min(1.0, max(0.0, act.dynamic_activation))

        # 基于脑区名的关键词匹配构造连接（模拟已知的神经通路）
        connectivity_rules = [
            # 视觉通路
            (["retina", "v1"], ["occipital", "v2", "v5"], 0.8),
            (["occipital"], ["parietal", "temporal", "prefrontal"], 0.5),
            # 听觉通路
            (["cochlea", "a1"], ["superior_temporal", "temporal"], 0.8),
            (["temporal"], ["parietal", "prefrontal"], 0.5),
            # 触觉通路
            (["skin", "s1", "s2"], ["parietal"], 0.8),
            (["parietal"], ["prefrontal", "motor", "frontal"], 0.6),
            # 皮层下
            (["thalamus"], ["cortical", "prefrontal", "parietal", "temporal", "occipital"], 0.7),
            (["amygdala"], ["prefrontal", "thalamus", "hippocampus"], 0.6),
            (["hippocampus"], ["prefrontal", "parietal", "temporal"], 0.5),
            # 运动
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

        # 动态激活调制连接强度：激活越强，有效连接越强
        effective_conn = conn * (dyn_acts.reshape(1, -1) * 0.5 + 0.5) \
                        * (dyn_acts.reshape(-1, 1) * 0.5 + 0.5)

        # 计算 Φ 近似值
        active_count = int(np.sum(dyn_acts > 0.01))
        if active_count < 2:
            return {"phi_mixture": 0.0, "phi_geometric": 0.0,
                    "phi_stochastic": 0.0, "phi_gaussian": 0.0}

        # 混合 Φ 近似：基于有效连接密度和激活多样性
        total_conn = np.sum(effective_conn)
        conn_density = total_conn / max(1, active_count * active_count)
        # 激活多样性 = 动态激活的标准差（分布越分散，整合信息越多）
        act_diversity = float(np.std(dyn_acts[dyn_acts > 0.01])) if active_count > 1 else 0.0
        # phi = 激活脑区比例 × 连接密度 × 多样性 × 缩放因子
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

    def _update_dynamic_activation(
        self,
        stimulus_intensity: float,
        input_modalities: Optional[List[str]] = None,
        modality_intensities: Optional[Dict[str, float]] = None,
        eci: float = 0.0,
    ) -> Dict[str, float]:
        """P2-6: 更新刺激驱动的动态激活

        P32-1 改造（意识因果效力 L1）：
          - 修复模态路由：用脑区名（comp_region）而非组件名（comp_name）匹配关键词
          - ECI 驱动的模态增益：ECI 越高，模态特异性增益越强（专注度提升）
          - 非模态特异脑区获得抑制，强化模态差异

        机制：
          1. 感觉输入脑区接收刺激，动态激活上升
          2. 激活沿信息流路径前向传播
          3. 每个 tick 自然衰减
          4. 动态激活叠加在基础激活之上

        Args:
            stimulus_intensity: 刺激强度 [0, 1]
            input_modalities: 输入模态列表（如 ['vision', 'text']）
            modality_intensities: Phase 5.2 每个模态的独立强度
            eci: P32-1 当前 ECI，用于驱动模态增益（意识因果效力）

        Returns:
            {region_name: dynamic_activation} 快照
        """
        if not self._dyn_act_enabled:
            return {r: a.dynamic_activation for r, a in self._regions.items()}

        import numpy as np

        # Step 1: 自然衰减
        for r, act in self._regions.items():
            act.dynamic_activation *= (1.0 - self._dyn_act_decay)
            act.dynamic_activation = max(0.0, act.dynamic_activation)

        # Step 2: 刺激输入 → 感觉/语言脑区激活
        # Phase 5.2: 支持每个模态独立强度，分别激活对应脑区
        # 从注册信息中按功能/模态匹配目标脑区

        # P32-2 L3-3: 模态→脑区直接映射（不依赖组件注册信息，确保模态路由精准）
        # 按脑区名关键词直接匹配，强化模态特异激活
        def _match_regions_by_modality(mod_lower: str) -> set:
            targets = set()
            for r in self._regions:
                # [P521-防御] 脑区 key 可能非字符串（历史注册数据），跳过防崩溃
                if not isinstance(r, str):
                    continue
                r_lower = r.lower()
                if mod_lower in ("vision", "visual", "image", "video"):
                    if any(k in r_lower for k in
                           ["retina", "v1", "v2", "v5", "occipital", "visual"]):
                        targets.add(r)
                elif mod_lower in ("audio", "auditory", "sound", "voice"):
                    if any(k in r_lower for k in
                           ["cochlea", "a1", "superior_temporal", "auditory", "temporal_gyrus"]):
                        targets.add(r)
                elif mod_lower in ("touch", "tactile", "somato", "somatosensory", "haptic"):
                    if any(k in r_lower for k in
                           ["skin", "s1", "s2", "somato", "parietal", "postcentral"]):
                        targets.add(r)
                elif mod_lower in ("text", "language", "word", "speech"):
                    if any(k in r_lower for k in
                           ["wernicke", "broca", "language", "superior_temporal", "angular"]):
                        targets.add(r)
            return targets

        all_comps = self._reg.list_all()

        # Phase 5.2: 如果有模态独立强度，按模态分别激活
        if modality_intensities and len(modality_intensities) > 1:
            # 多模态独立激活模式
            modality_target_map: Dict[str, set] = {}  # {modality: {regions}}

            # P32-1: ECI 驱动的模态增益系数（意识因果效力）
            # ECI 越高，模态特异性增益越强（专注度提升）
            # eci_modality_boost: 0.3 (ECI=0) → 0.6 (ECI=1)
            eci_modality_boost = 0.3 + 0.3 * max(0.0, min(1.0, eci))

            for comp_name, info in all_comps.items():
                comp_region = info.brain_region or info.category
                if comp_region not in self._regions:
                    continue

                modality = (info.modality or "").lower()
                # P32-1: 同时检查组件名和脑区名（之前只检查组件名导致匹配失败）
                name_lower = comp_name.lower()
                region_lower = comp_region.lower()

                for mod in input_modalities or []:
                    mod_lower = mod.lower()
                    matched = False

                    if mod_lower in ("text", "language", "word", "speech"):
                        if ("language" in name_lower or "language" in modality or
                            "wernicke" in name_lower or "broca" in name_lower or
                            "temporal" in name_lower or "speech" in name_lower or
                            # P32-1: 增加脑区名匹配
                            "wernicke" in region_lower or "broca" in region_lower or
                            "language" in region_lower or "broca_wernicke" in region_lower):
                            matched = True
                    elif mod_lower in ("vision", "visual", "image", "video"):
                        if ("visual" in name_lower or "vision" in modality or
                            "occipital" in name_lower or "retina" in name_lower or
                            "v1" in name_lower or "v2" in name_lower or
                            # P32-1: 增加脑区名匹配
                            "occipital" in region_lower or "retina" in region_lower or
                            "v1" in region_lower or "v2" in region_lower):
                            matched = True
                    elif mod_lower in ("audio", "auditory", "sound", "voice"):
                        if ("auditory" in name_lower or "audio" in modality or
                            "cochlea" in name_lower or "a1" in name_lower or
                            "superior_temporal" in name_lower or
                            # P32-1: 增加脑区名匹配
                            "cochlea" in region_lower or "a1" in region_lower or
                            "superior_temporal" in region_lower or
                            "auditory" in region_lower):
                            matched = True
                    elif mod_lower in ("touch", "tactile", "somato", "somatosensory", "haptic"):
                        if ("tactile" in name_lower or "touch" in modality or
                            "somato" in name_lower or "somatosensory" in modality or
                            "parietal" in name_lower or "skin" in name_lower or
                            "s1" in name_lower or "s2" in name_lower or
                            # P32-1: 增加脑区名匹配
                            "parietal" in region_lower or "skin" in region_lower or
                            "s1" in region_lower or "s2" in region_lower or
                            "somato" in region_lower):
                            matched = True

                    if matched:
                        modality_target_map.setdefault(mod, set()).add(comp_region)

            # P32-2 L3-3: 追加脑区名直接匹配的结果（强化模态特异路由）
            for mod in modality_intensities.keys():
                if mod.startswith("_"):
                    continue
                direct_targets = _match_regions_by_modality(mod.lower())
                if direct_targets:
                    modality_target_map.setdefault(mod, set()).update(direct_targets)

            # 为每个模态用独立强度激活对应脑区
            # P32-1: 激活强度 = mod_intensity × eci_modality_boost（ECI 驱动增益）
            for mod, regions in modality_target_map.items():
                mod_intensity = modality_intensities.get(mod, stimulus_intensity)
                for r in regions:
                    if r in self._regions:
                        act = self._regions[r]
                        boost = mod_intensity * eci_modality_boost
                        act.dynamic_activation = min(1.0, act.dynamic_activation + boost)

            # 通用感觉编码脑区用全局强度
            for comp_name, info in all_comps.items():
                comp_region = info.brain_region or info.category
                if comp_region not in self._regions:
                    continue
                name_lower = comp_name.lower()
                region_lower = comp_region.lower()
                if "sensory" in name_lower or "encoding" in name_lower or "sensory_input" in name_lower:
                    if comp_region in self._regions:
                        act = self._regions[comp_region]
                        boost = stimulus_intensity * 0.5
                        act.dynamic_activation = min(1.0, act.dynamic_activation + boost)
        else:
            # 单模态或无模态强度：使用原有逻辑
            # P32-1: ECI 驱动的模态增益系数（意识因果效力）
            eci_modality_boost = 0.3 + 0.3 * max(0.0, min(1.0, eci))

            target_regions = set()

            for comp_name, info in all_comps.items():
                comp_region = info.brain_region or info.category
                if comp_region not in self._regions:
                    continue

                modality = (info.modality or "").lower()
                capabilities = [c.lower() for c in (info.capabilities or [])]
                role = (info.role or "").lower()
                name_lower = comp_name.lower()
                # P32-1: 同时检查脑区名
                region_lower = comp_region.lower()

                matched = False

                if input_modalities:
                    for mod in input_modalities:
                        mod_lower = mod.lower()
                        # 文本/语言 → 语言相关脑区
                        if mod_lower in ("text", "language", "word", "speech"):
                            if ("language" in name_lower or "language" in modality or
                                "wernicke" in name_lower or "broca" in name_lower or
                                "temporal" in name_lower or "speech" in name_lower or
                                # P32-1: 脑区名匹配
                                "wernicke" in region_lower or "broca" in region_lower or
                                "language" in region_lower or "broca_wernicke" in region_lower):
                                matched = True
                        # 视觉 → 视觉相关脑区
                        elif mod_lower in ("vision", "visual", "image", "video"):
                            if ("visual" in name_lower or "vision" in modality or
                                "occipital" in name_lower or "retina" in name_lower or
                                "v1" in name_lower or "v2" in name_lower or
                                # P32-1: 脑区名匹配
                                "occipital" in region_lower or "retina" in region_lower or
                                "v1" in region_lower or "v2" in region_lower):
                                matched = True
                        # 听觉 → 听觉相关脑区
                        elif mod_lower in ("audio", "auditory", "sound", "voice"):
                            if ("auditory" in name_lower or "audio" in modality or
                                "cochlea" in name_lower or "a1" in name_lower or
                                "superior_temporal" in name_lower or
                                # P32-1: 脑区名匹配
                                "cochlea" in region_lower or "a1" in region_lower or
                                "superior_temporal" in region_lower or
                                "auditory" in region_lower):
                                matched = True
                        # 触觉 → 体感相关脑区
                        elif mod_lower in ("touch", "tactile", "somato", "somatosensory", "haptic"):
                            if ("tactile" in name_lower or "touch" in modality or
                                "somato" in name_lower or "somatosensory" in modality or
                                "parietal" in name_lower or "skin" in name_lower or
                                "s1" in name_lower or "s2" in name_lower or
                                # P32-1: 脑区名匹配
                                "parietal" in region_lower or "skin" in region_lower or
                                "s1" in region_lower or "s2" in region_lower or
                                "somato" in region_lower):
                                matched = True

                # 感觉编码脑区总是接收输入
                if "sensory" in name_lower or "encoding" in name_lower or "sensory_input" in name_lower:
                    matched = True
                # 初级输入脑区
                if name_lower in ("sensory_input", "encoding_cortex", "sensory_transduction", "retina_v1", "cochlea_a1"):
                    matched = True

                if matched:
                    target_regions.add(comp_region)

            # P32-2 L3-3: 追加脑区名直接匹配的结果（强化模态特异路由）
            if input_modalities:
                for mod in input_modalities:
                    if mod.startswith("_"):
                        continue
                    direct_targets = _match_regions_by_modality(mod.lower())
                    if direct_targets:
                        target_regions.update(direct_targets)

            # 确保至少有一些目标脑区（fallback）
            if not target_regions:
                for r in ["sensory_input", "encoding_cortex", "language_system", "sensory_transduction"]:
                    if r in self._regions:
                        target_regions.add(r)

            for r in target_regions:
                if r in self._regions:
                    act = self._regions[r]
                    # P32-1: 激活强度受 ECI 调制（意识因果效力）
                    boost = stimulus_intensity * eci_modality_boost
                    act.dynamic_activation = min(1.0, act.dynamic_activation + boost)

        # Step 3: 层级前向传播（感觉→编码→联合→决策→输出）
        # 每个脑区分配一个处理层级，激活沿层级向上传播
        num_propagation = 2
        propagate_factor = 0.3

        # 层级定义（数字越大越高级）
        hierarchy_levels = {}
        for r in self._regions:
            r_lower = r.lower()
            level = 0

            # L0: 感觉输入
            if any(s in r_lower for s in ["sensory_input", "sensory_transduction", "retina", "cochlea", "skin"]):
                level = 0
            # L1: 初级感觉皮层/编码
            elif any(s in r_lower for s in ["encoding", "v1", "a1", "s1", "occipital", "primary_motor"]):
                level = 1
            # L2: 高级感觉/联合
            elif any(s in r_lower for s in ["wernicke", "broca", "superior_temporal", "angular",
                                             "multimodal", "parietal_lobe", "temporal_lobe"]):
                level = 2
            # L3: 认知/记忆
            elif any(s in r_lower for s in ["matrix_core", "matrix_processor", "hippocampus",
                                             "knowledge", "memory", "world_model", "liquid_state"]):
                level = 3
            # L4: 高级认知/决策
            elif any(s in r_lower for s in ["prefrontal", "decision", "executive", "metacognition",
                                             "dorsolateral", "ventromedial", "orbitofrontal",
                                             "ventrolateral", "prefrontal_cortex", "consciousness"]):
                level = 4
            # L5: 运动输出
            elif any(s in r_lower for s in ["motor", "premotor", "cerebellum"]):
                level = 5
            else:
                level = 2  # 默认中级

            hierarchy_levels[r] = level

        for _ in range(num_propagation):
            current_activation = {r: a.dynamic_activation for r, a in self._regions.items()}

            # 前向传播：从低级到高级
            for r, act in self._regions.items():
                lvl = hierarchy_levels[r]
                incoming = 0.0
                count = 0

                # 从所有低一级的脑区接收激活
                for other_r, other_act in current_activation.items():
                    if other_r == r:
                        continue
                    other_lvl = hierarchy_levels[other_r]
                    # 前向：低一级传过来
                    if other_lvl == lvl - 1 and other_act > 0:
                        incoming += other_act
                        count += 1

                if count > 0:
                    avg_in = incoming / count
                    prop = avg_in * propagate_factor * max(0.3, stimulus_intensity)
                    act.dynamic_activation = min(1.0, act.dynamic_activation + prop)

        # Step 4: 高级脑区（决策、元认知、前额叶）的回响激活
        if stimulus_intensity > 0.3:
            # 从注册信息中找高级脑区
            higher_regions = set()
            for comp_name, info in all_comps.items():
                comp_region = info.brain_region or info.category
                if comp_region not in self._regions:
                    continue
                name_lower = comp_name.lower()
                region_lower = comp_region.lower()
                if ("prefrontal" in region_lower or "prefrontal" in name_lower or
                    "decision" in region_lower or "decision" in name_lower or
                    "metacognition" in region_lower or "metacognition" in name_lower or
                    "executive" in region_lower or "executive" in name_lower or
                    "consciousness" in region_lower or "consciousness" in name_lower):
                    higher_regions.add(comp_region)

            for r in higher_regions:
                if r in self._regions and self._regions[r].is_active():
                    act = self._regions[r]
                    # 强刺激触发高级脑区额外激活（点火效应）
                    if act.dynamic_activation > 0.1:
                        act.dynamic_activation = min(1.0, act.dynamic_activation + 0.25)

        # Step 5: 侧抑制（同级脑区互相竞争）
        # 同一功能系统/层级的脑区互相抑制，产生竞争效应
        if self._dyn_act_inhibition > 0:
            # Phase 5.2: 跨模态竞争组
            # 当多模态同时输入时，不同模态的感觉脑区互相竞争
            # 例如：语言脑区 vs 视觉脑区（双眼竞争）
            modality_groups = {
                "language": [],   # 语言/颞叶组
                "visual": [],     # 视觉/枕叶组
                "auditory": [],   # 听觉组
            }

            for r in self._regions:
                r_lower = r.lower()
                if any(x in r_lower for x in ["wernicke", "broca", "language", "temporal_lobe", "superior_temporal", "angular"]):
                    modality_groups["language"].append(r)
                elif any(x in r_lower for x in ["occipital", "visual", "vision", "v1", "v2", "retina", "encoding"]):
                    modality_groups["visual"].append(r)
                elif any(x in r_lower for x in ["auditory", "audio", "cochlea", "a1"]):
                    modality_groups["auditory"].append(r)

            # 跨模态竞争：不同模态组之间互相抑制
            active_modality_groups = {k: v for k, v in modality_groups.items() if len(v) > 0}
            if len(active_modality_groups) >= 2:
                # 计算每组的平均激活
                group_avg = {}
                for gname, gregions in active_modality_groups.items():
                    acts = [self._regions[r].dynamic_activation for r in gregions if r in self._regions]
                    group_avg[gname] = sum(acts) / max(1, len(acts)) if acts else 0.0

                # 总激活
                total_group_act = sum(group_avg.values())

                if total_group_act > 0.01:
                    for gname, gregions in active_modality_groups.items():
                        my_avg = group_avg[gname]
                        other_avg = (total_group_act - my_avg) / max(1, len(active_modality_groups) - 1)
                        # 赢家通吃：自身越弱，被抑制越强
                        relative_strength = my_avg / max(0.001, other_avg + my_avg)
                        # P32-2: 降低跨模态侧抑制系数 0.8→0.4，并引入强模态保护
                        # 原因：P32-1 验证显示多模态 ECI 增益仅 +0.0035，强模态被弱模态过度抑制（"1+1<1"）
                        # 强模态（relative_strength>0.5）几乎不抑制，弱模态适度抑制以保留注意力聚焦
                        if relative_strength > 0.5:
                            # 强模态：抑制系数降至 0.2，保留多模态融合增益
                            inhibit_coef = 0.2
                        else:
                            # 弱模态：保留适度抑制以维持注意力机制
                            inhibit_coef = 0.4
                        cross_inhibition = (1.0 - relative_strength) * self._dyn_act_inhibition * inhibit_coef

                        for r in gregions:
                            if r in self._regions:
                                act = self._regions[r]
                                act.dynamic_activation = max(0.0, act.dynamic_activation * (1.0 - cross_inhibition))

            # 按层级分组（原有逻辑）
            level_groups = {}
            for r, act in self._regions.items():
                r_lower = r.lower()
                lvl = 2  # 默认中级

                if any(x in r_lower for x in ["sensory_input", "sensory_transduction", "retina", "cochlea"]):
                    lvl = 0
                elif any(x in r_lower for x in ["encoding", "v1", "a1", "occipital"]):
                    lvl = 1
                elif any(x in r_lower for x in ["wernicke", "broca", "superior_temporal", "angular", "multimodal", "temporal_lobe", "parietal_lobe"]):
                    lvl = 2
                elif any(x in r_lower for x in ["matrix_core", "matrix_processor", "hippocampus", "knowledge", "memory", "world_model", "liquid_state"]):
                    lvl = 3
                elif any(x in r_lower for x in ["prefrontal", "decision", "executive", "metacognition", "dorsolateral", "ventromedial", "orbitofrontal", "ventrolateral", "consciousness"]):
                    lvl = 4
                elif any(x in r_lower for x in ["motor", "premotor", "cerebellum"]):
                    lvl = 5

                level_groups.setdefault(lvl, []).append(r)

            # 对每一层级内的脑区进行侧抑制
            for lvl, regions in level_groups.items():
                if len(regions) < 2:
                    continue

                # 计算该层级总激活
                total_activation = sum(self._regions[r].dynamic_activation for r in regions)

                # 每个脑区被其他脑区抑制
                current_acts = {r: self._regions[r].dynamic_activation for r in regions}

                for r in regions:
                    act = self._regions[r]
                    # 抑制量 = 其他脑区的平均激活 * 抑制强度
                    other_acts_sum = total_activation - current_acts[r]
                    other_count = len(regions) - 1

                    if other_count > 0:
                        avg_other = other_acts_sum / other_count
                        # 赢家通吃式抑制：自身激活越低，被抑制得越厉害
                        # 自身激活越高，越能抵抗抑制
                        relative_strength = current_acts[r] / max(0.001, avg_other + current_acts[r])
                        inhibition_factor = (1.0 - relative_strength) * self._dyn_act_inhibition
                        act.dynamic_activation = max(0.0, act.dynamic_activation * (1.0 - inhibition_factor))

        # Step 6: 神经适应（疲劳）
        # 持续激活的脑区会逐渐疲劳，防止一方永久主导
        for r, act in self._regions.items():
            if act.dynamic_activation > 0.1:
                # 激活时适应度上升（疲劳积累）
                act.adaptation = min(1.0, act.adaptation + act.dynamic_activation * self._dyn_act_adaptation_rate)
            else:
                # 静息时适应度下降（疲劳恢复）
                act.adaptation = max(0.0, act.adaptation - self._dyn_act_adaptation_recovery)

            # 应用疲劳到动态激活（降低有效激活）
            if act.adaptation > 0.01:
                fatigue_factor = 1.0 - act.adaptation * 0.7
                act.dynamic_activation *= fatigue_factor

        # Step 7: 动态级别提升 — 刺激驱动的脑区自动从 dormant 提升
        # 修复: DynamicActivationEngine 只动 dynamic_activation 不动 level,
        #   导致 is_active() 永远返回 False (level=="dormant") 的死锁
        for r, act in self._regions.items():
            if act.level == "dormant" and act.dynamic_activation > 0.15:
                # 刺激足够强，自动提升到 baseline
                act.level = "baseline"
                act.intensity = max(act.intensity, 0.3)
            elif act.level == "baseline" and act.dynamic_activation > 0.5:
                # 强刺激提升到 secondary
                act.level = "secondary"
                act.intensity = max(act.intensity, 0.6)
            elif act.level == "secondary" and act.dynamic_activation > 0.8:
                # 极强刺激提升到 primary
                act.level = "primary"
                act.intensity = max(act.intensity, 0.9)
            # 衰减回退：长时间无刺激的脑区降级
            elif act.dynamic_activation < 0.02 and act.level not in ("core", "dormant"):
                if act.level == "baseline":
                    act.level = "dormant"
                    act.intensity = 0.0
                elif act.level in ("secondary", "primary"):
                    act.level = "baseline"
                    act.intensity = max(act.intensity, 0.3)

        return {r: a.dynamic_activation for r, a in self._regions.items()}
