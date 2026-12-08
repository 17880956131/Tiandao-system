# -*- coding: utf-8 -*-
"""
天道认知 — 组件输入准备 Mixin
================================================
ComponentIOInputMixin: ComponentIORouter 的输入准备扩展

提取自 component_io_router.py（P168 长文件拆分，2026-09-19）
原位置：src/common/L4_0_engines/cognitive/component_io_router.py 行 565-1063
"""
from __future__ import annotations
from typing import Any, Dict, Optional, Tuple

import inspect
import numpy as np
import torch
import logging
_logger = logging.getLogger(__name__)

# [P521-修复] P168 拆分时漏迁 IS_TORCH（原定义在 component_io_router 顶部，
# 本文件大量引用；此处本地定义避免反向 import 循环依赖）
IS_TORCH = True

# [P586] 融合特征键（命中即视为"已编码特征向量"，绝不按原始感官透传）。
#   state 里这些键是短向量（几十~几百维），需 tensor 化 + 补 batch 维 + 维度对齐后喂神经组件。
_FEATURE_KEYS = frozenset({
    "fused", "unified_fused", "fused_features", "semantic_vector",
    "visual_encoded", "audio_encoded", "touch_encoded", "encoded",
    "visual_semantic_vector", "visual_memory_trace", "language_latent",
    "matrix_state", "sleep_consolidation_trace",
})
# [P586] 1D float ndarray 长度 >= 此阈值才视为原始音频波形（采样点）；低于此视为融合特征短向量。
#   实证：原始 audio=(8000,) >> 1024 >> fused=(64,) 特征。int16 一律按 PCM 原始音频。
_RAW_WAVEFORM_MIN_SAMPLES = 1024


class ComponentIOInputMixin:
    """组件输入准备 Mixin

    负责：根据组件类型准备正确的输入格式
    """

    @staticmethod
    def _classify_1d_ndarray_as_raw_audio(input_key: str, arr: np.ndarray) -> bool:
        """[P586] 判别 1D ndarray 是"原始音频波形"还是"融合特征短向量"。

        原始音频波形是长 1D 采样点序列（数千点）；融合特征是短向量（几十~几百维）。
        此前启发式把二者一概判为音频，导致 (64,) 融合特征被原样透传、不转 tensor/不对齐，
        ComposedComponent 收到 ndarray 后 x=None 静默返回零张量（P583 根因）。

        判别优先级：
          1. int16 → 一律 PCM 原始音频（特征从不为 int16）；
          2. input_key 命中 _FEATURE_KEYS → 一律特征向量（非原始感官）；
          3. 长度 >= _RAW_WAVEFORM_MIN_SAMPLES → 原始波形；否则 → 特征短向量。
        """
        if arr.dtype == np.int16:
            return True
        if input_key and input_key in _FEATURE_KEYS:
            return False
        try:
            return arr.shape[0] >= _RAW_WAVEFORM_MIN_SAMPLES
        except (AttributeError, IndexError) as e:
            _logger.warning("_classify_1d_ndarray_as_raw_audio 执行失败: %s", e)
            return False

    def _align_to_expected_dim(self, component: Any, target_method: str,
                               t: "torch.Tensor") -> "torch.Tensor":
        """[P586] 把融合特征张量末维对齐到组件第一层期望输入维（pad 补零 / crop 截断）。

        与 Path1（神经组件默认回退）的 Shape 自适应同口径：目标维由
        `_detect_expected_input_dim` 从组件自身第一层 Linear 推导（非硬编码），
        当前维 < 期望维补零、> 期望维截断。探测失败/异常则原样返回（不阻塞主链）。
        """
        if not (IS_TORCH and isinstance(t, torch.Tensor)):
            return t
        try:
            expected_dim = self._detect_expected_input_dim(component, target_method)
            if not expected_dim or expected_dim <= 0:
                return t
            current_dim = t.shape[-1] if t.dim() >= 1 else 0
            if current_dim == expected_dim or current_dim <= 0:
                return t
            if current_dim < expected_dim:
                pad = torch.zeros(
                    *t.shape[:-1], expected_dim - current_dim, device=t.device)
                return torch.cat([t, pad], dim=-1)
            return t[..., :expected_dim]
        except Exception as e:
            _logger.warning("_align_to_expected_dim 执行失败: %s", e)
            return t

    def _prepare_component_input(
        self, component: Any, state: Dict[str, Any],
        target_method: str = "",
    ) -> tuple:
        """根据组件类型准备正确的输入格式

        Args:
            component: 组件实例
            state: 状态字典
            target_method: 已知的调用方法名（可选，优先于自动检测）

        Returns:
            (args, kwargs) 元组，可直接用于 component.method(*args, **kwargs)
        """

        def _to_tensor(data):
            if not IS_TORCH:
                return None
            if data is None:
                return None
            if isinstance(data, torch.Tensor):
                return data.float()
            if isinstance(data, np.ndarray):
                if data.dtype == np.object_:
                    try:
                        data = np.array(data.tolist(), dtype=np.float32)
                    except (ValueError, TypeError) as e:
                        _logger.warning("_to_tensor 执行失败: %s", e)
                        return None
                return torch.from_numpy(data.astype(np.float32)).float()
            if isinstance(data, (list, tuple)):
                try:
                    return torch.tensor(data).float()
                except (ValueError, TypeError) as e:
                    _logger.warning("_to_tensor 执行失败: %s", e)
                    return None
            if isinstance(data, (int, float)):
                return torch.tensor([data]).float()
            return None

        def _tensor_or_default(data, default):
            # None 判断等价替代 `_to_tensor(x) or default`——
            # 多元素 Tensor 的 `or` 布尔求值会抛 RuntimeError（P594 管线恢复后触发）
            t = _to_tensor(data)
            return t if t is not None else default

        # ── 0. input_key 契约路由（优先于类型自动探测）──
        # 从注册表查找该组件的 input_key，如果 state 中存在对应产物，优先使用
        if self._reg is not None:
            try:
                comp_name = None
                for k, v in self._reg._components.items():
                    if getattr(v, '_instance', None) is component:
                        comp_name = k
                        break
                if comp_name:
                    comp_info = self._reg.get(comp_name)
                    if comp_info and comp_info.invoke:
                        input_key = comp_info.invoke.get("input_key", "")
                        if input_key and input_key in state:
                            routed_data = state[input_key]
                            # 如果目标是 forward(sensory_inputs: Dict) 且 input_key 是单个值，
                            # 构建包含所有可用感官编码的字典
                            if target_method == "forward" or (not target_method and hasattr(component, 'forward')):
                                try:
                                    sig = inspect.signature(getattr(component, 'forward'))
                                    params = list(sig.parameters.keys())
                                    if params and params[0] in ("sensory_inputs", "inputs", "input"):
                                        # 收集所有已编码的感官信号
                                        sensory_dict = {}
                                        for sk in ("visual_encoded", "audio_encoded",
                                                    "touch_encoded", "unified_fused",
                                                    "fused", "encoded"):
                                            if sk in state:
                                                t = _to_tensor(state[sk])
                                                if t is not None:
                                                    sensory_dict[sk] = t
                                        if sensory_dict:
                                            return [sensory_dict], {}
                                except (ValueError, TypeError) as e:
                                    _logger.warning("_prepare_component_input 执行失败: %s", e)
                            # 单tensor输入路由 — 但对原始感官数据保持ndarray类型
                            # （视觉编码器需要原始BGR图像做cv2.resize/归一化，音频编码器需要原始波形）
                            is_raw_sensory = False
                            if isinstance(routed_data, np.ndarray):
                                # 判断是否为原始图像(HWC uint8/float)或音频波形(1d float)
                                if routed_data.ndim == 3 and routed_data.shape[-1] in (1, 3, 4):
                                    is_raw_sensory = True  # 图像：HWC格式
                                elif routed_data.ndim == 1 and routed_data.dtype in (np.float32, np.float64, np.int16):
                                    # [P586] 1D ndarray 须区分"融合特征短向量"与"原始音频长波形"，
                                    #   不再一概判为音频透传——融合特征走 tensor 化+补维+维度对齐。
                                    is_raw_sensory = self._classify_1d_ndarray_as_raw_audio(
                                        input_key, routed_data)

                            if is_raw_sensory:
                                # 原始感官数据直接传递，不转tensor（组件自己预处理）
                                if routed_data.ndim == 1:
                                    return [routed_data], {}
                                else:
                                    return [routed_data], {}

                            routed_tensor = _to_tensor(routed_data)
                            if routed_tensor is not None:
                                if IS_TORCH and routed_tensor.dim() == 1:
                                    routed_tensor = routed_tensor.unsqueeze(0)
                                # [P586] 融合特征短向量按子组件第一层期望输入维对齐（pad/crop）。
                                #   此前 Path0 直接返回 tensor 不对齐，(1,64) 喂 Linear(128,64)
                                #   维度不匹配抛异常，被 ComposedComponent.forward try/except 静默吞掉。
                                routed_tensor = self._align_to_expected_dim(
                                    component, target_method, routed_tensor)
                                # ── 感知上下文自动注入 ──
                                # 如果目标方法还接受 sensory_context / audio_context 参数，
                                # 自动从 state 中提取 visual_encoded / audio_encoded 注入
                                extra_kwargs = {}
                                try:
                                    sig = inspect.signature(getattr(component, target_method, component.forward))
                                    param_names = set(sig.parameters.keys())
                                    if "sensory_context" in param_names and "visual_encoded" in state:
                                        ctx = _to_tensor(state["visual_encoded"])
                                        if ctx is not None:
                                            extra_kwargs["sensory_context"] = ctx
                                    if "audio_context" in param_names and "audio_encoded" in state:
                                        aud = state["audio_encoded"]
                                        if isinstance(aud, dict):
                                            aud = aud.get("audio_features", aud)
                                        ctx_a = _to_tensor(aud)
                                        if ctx_a is not None:
                                            extra_kwargs["audio_context"] = ctx_a
                                    if "consciousness_state" in param_names and "semantic_vector" in state:
                                        sem = _to_tensor(state["semantic_vector"])
                                        if sem is not None:
                                            extra_kwargs["consciousness_state"] = sem
                                except Exception as e:
                                    _logger.warning("_prepare_component_input 执行失败: %s", e)
                                if extra_kwargs:
                                    return [routed_tensor], extra_kwargs
                                return [routed_tensor], {}
            except Exception as e:
                _logger.warning("_prepare_component_input 执行失败: %s", e)

        # ── 1. 确定目标方法 ──
        if not target_method:
            if IS_TORCH:
                import torch.nn as _nn
                overridden_forward = (
                    hasattr(component, 'forward')
                    and type(component).forward is not _nn.Module.forward
                )
            else:
                overridden_forward = hasattr(component, 'forward')

            if overridden_forward and callable(component.forward):
                target_method = 'forward'
            else:
                for alt in ('generate', 'decode', 'infer', 'compute', 'run', 'process', 'reason', 'predict', 'step', 'update', 'act', 'fuse', 'retrieve', 'evaluate', 'initialize'):
                    if hasattr(component, alt) and callable(getattr(component, alt)):
                        target_method = alt
                        break

        if not target_method or not hasattr(component, target_method):
            return [state], {}

        try:
            sig = inspect.signature(getattr(component, target_method))
            params = list(sig.parameters.keys())
        except (ValueError, TypeError) as e:
            _logger.warning("_prepare_component_input 执行失败: %s", e)
            return [state], {}

        # ── 2. 组件类型专用路由（所有组件类型）──
        cn = None
        reg = self._reg
        if reg is not None:
            for k, v in reg._components.items():
                if getattr(v, '_instance', None) is component:
                    cn = k
                    break

        # initialize() 方法
        if target_method == 'initialize':
            try:
                if not hasattr(component, '_initialized'):
                    component._initialized = False
                getattr(component, 'initialize')()
            except Exception as e:
                _logger.warning("_prepare_component_input 执行失败: %s", e)
            return [], {}

        # 决策引擎适配
        if target_method == 'decide' and 'analysis' in params:
            class _AnalysisAdapter:
                def __init__(self, d):
                    self._d = d
                    self.regions = d.get('regions', [])
                    for k, v in d.items():
                        if not hasattr(self, k):
                            setattr(self, k, v)
            return [_AnalysisAdapter(state)], {}

        # 认知语言生成器
        if target_method == 'generate' and 'user_query' in params:
            text = state.get("text", "")
            if not isinstance(text, str):
                text = str(text) if text is not None else ""
            cognitive_state = state.get("cognitive_state", state)
            return [text], {"cognitive_state": cognitive_state}

        # NLG 解码器适配
        if target_method in ('decode', 'generate') and len(params) >= 2:
            second_param = params[1]
            sig2 = sig.parameters.get(second_param)
            if sig2 and sig2.annotation != inspect.Parameter.empty:
                ann2 = str(sig2.annotation)
                if 'Dict' in ann2 or 'dict' in ann2 or 'cognitive' in second_param.lower():
                    cognitive_signal = state.get("cognitive_signal", state.get("emotion", {}))
                    if not isinstance(cognitive_signal, dict):
                        cognitive_signal = {"value": float(cognitive_signal) if cognitive_signal else 0.0}
                    dialog_context = state.get("dialog_context", state.get("text", ""))
                    if IS_TORCH:
                        import torch as _t
                        main_tensor = _t.randn(1, 64)
                        return [main_tensor], {"cognitive_signal": cognitive_signal, "dialog_context": str(dialog_context)}
                    return [state], {"cognitive_signal": cognitive_signal, "dialog_context": str(dialog_context)}

        # 脉冲编码组件 — [Phase 6.5 P0-1] 修正 touch 错误路由到 vision 的 bug
        if cn in ('visual_spike_train', 'auditory_spike_train', 'touch_spike_train',
                  'spiking_cnn', 'spiking_rnn'):
            # 按模态正确映射 state_key：visual→vision, auditory→audio, touch→touch
            if cn == 'auditory_spike_train':
                state_key = 'audio'
            elif cn == 'touch_spike_train':
                state_key = 'touch'
            else:
                state_key = 'vision'
            raw_data = state.get(state_key)
            if raw_data is not None and isinstance(raw_data, dict):
                raw_data = raw_data.get(state_key) or raw_data.get('vision') or raw_data.get('data') or list(raw_data.values())[0]
            t = _to_tensor(raw_data)
            if t is not None:
                return [t], {}
            return [self._default_tensor("sensory")], {}

        # LIF 神经元
        if cn in ('lif_neuron_array', 'adaptive_lif_neuron'):
            t = _to_tensor(state.get('vision'))
            if t is not None:
                if IS_TORCH and t.dim() == 1:
                    t = t.unsqueeze(0)
                return [t], {}
            return [self._default_tensor("sensory")], {}

        # VLA 融合
        if target_method == 'fuse' and len(params) >= 2 and cn != 'chinese_semantic_fusion':
            vision_feat = _to_tensor(state.get('vision'))
            if vision_feat is None:
                vision_feat = self._default_tensor("sensory")
            language_feat = _to_tensor(state.get('encoded', {}).get('language'))
            if language_feat is None:
                language_feat = self._default_tensor("sensory")
            if IS_TORCH:
                if vision_feat.dim() == 1:
                    vision_feat = vision_feat.unsqueeze(0)
                if language_feat.dim() == 1:
                    language_feat = language_feat.unsqueeze(0)
            return [vision_feat, language_feat], {}

        # 中文语义融合
        if target_method == 'fuse' and 'pinyin' in params:
            text = state.get('text', '')
            pinyin = state.get('pinyin', text)
            concept_id = state.get('concept_id', text)
            # pinyin 期望 List[Tuple[str, int]]
            if isinstance(pinyin, str):
                pinyin = [(pinyin, 0)]
            return [pinyin, str(text), str(concept_id)], {}

        # 世界模型组件
        if cn in ('sana_flow_matching_predictor', 'sana_flow_state_attention',
                  'sana_glumbconv_encoder', 'sana_flow_condition_enhancer',
                  'model_predictive_control'):
            wm_tensor = _tensor_or_default(state.get('fused'), self._default_tensor("sensory"))
            if IS_TORCH and wm_tensor is not None and wm_tensor.dim() == 1:
                wm_tensor = wm_tensor.unsqueeze(0)
            call_kwargs: Dict[str, Any] = {}
            if 'horizon' in params:
                call_kwargs['horizon'] = 1
            if 'condition' in params and params[0] != 'condition':
                call_kwargs['condition'] = wm_tensor
            if 'state' in params and params[0] != 'state':
                call_kwargs['state'] = wm_tensor
            return [wm_tensor], call_kwargs

        # JEPA 编码器
        if target_method == 'forward' and 'visual_obs' in params:
            visual_obs = _to_tensor(state.get('vision'))
            if visual_obs is not None:
                if IS_TORCH and visual_obs.dim() == 1:
                    visual_obs = visual_obs.unsqueeze(0)
                return [visual_obs], {}

        # ── [P608] 视觉/世界模型家族专用路由（只加分支，不动既有路径）──
        # 注意：禁止 `tensor or default` 写法（torch 张量布尔歧义），一律 None 显式判断。
        def _pick_tensor(keys):
            for k in keys:
                t = _to_tensor(state.get(k))
                if t is not None:
                    return t
            return self._default_tensor("sensory")

        # 多假设世界模型：双张量必选输入（CSI 假设 latent + 当前世界状态）
        # csi/state 均 128 维（不取 state['state']，那是 unified 的 256 维）
        if cn == 'multi_hypothesis_world_model':
            csi = _pick_tensor(('wifi_csi_latent', 'csi_latent'))
            st = _pick_tensor(('fused', 'state'))
            if IS_TORCH:
                # 对齐模型权重所在设备（create_instance 可能把模型放到非 CPU 设备）
                try:
                    _dev = next(component.parameters()).device
                    csi = csi.to(_dev); st = st.to(_dev)
                except StopIteration as e:
                    _logger.warning("_prepare_component_input 执行失败: %s", e)
                if csi.dim() == 1:
                    csi = csi.unsqueeze(0)
                if st.dim() == 1:
                    st = st.unsqueeze(0)
            return [csi, st], {}

        # 世界模型物理校准：纯 NumPy 轨迹校准，需 (T, D) 2D 轨迹
        # （physics_fn=None 时 physics_params/initial_state 未用，已在 .py 给默认）
        if cn == 'world_model_calibration':
            traj = _pick_tensor(('fused', 'state'))
            if IS_TORCH and traj is not None:
                traj = traj.detach().cpu().numpy()
            if isinstance(traj, np.ndarray) and traj.ndim == 1:
                traj = traj.reshape(1, -1)   # 1D → (T=1, D) 轨迹
            return [traj], {}

        # 像素世界模型后端：8 维认知状态 → 下一状态（action 未实际使用，已在 .py 给默认）
        if cn == 'pixel_world_model_backend':
            cur = _pick_tensor(('pixel_state', 'fused'))
            if IS_TORCH and cur is not None:
                cur = cur.detach().cpu().numpy()
            return [cur], {}

        # [P608] 扩散预测器：predict(state: 1D ndarray, horizon=1) -> (256,) ndarray。
        # 内部 np.pad/np.sqrt 只认 ndarray（上轮实测 predict(torch张量) 崩）→ 显式
        # detach.cpu.numpy() + flatten 1D（对齐 numpy 语义，参照设备对齐写法）。
        if cn == 'diffusion_predictor':
            st = _pick_tensor(('state', 'fused'))
            if IS_TORCH and st is not None:
                st = st.detach().cpu().numpy()
            st = np.asarray(st, dtype=np.float32).reshape(-1)   # 强制 1D
            return [st], {}

        # 意识门控
        if target_method == 'evaluate' and 'frequency_data' in params:
            fd = _tensor_or_default(state.get('frequency_data'), self._default_tensor("freq_data"))
            kd = _tensor_or_default(state.get('knowledge_data'), self._default_tensor("freq_data"))
            nd = _tensor_or_default(state.get('neural_data'), self._default_tensor("freq_data"))
            nnf = _tensor_or_default(state.get('neural_net_features'), self._default_tensor("freq_data"))
            nns = state.get('neural_net_score', 0.5)
            if isinstance(nns, torch.Tensor):
                nns = nns.item()
            scenario = state.get('scenario', 'default')
            return [fd, kd, nd, nnf, float(nns), str(scenario)], {}

        # 多参数组件
        if target_method == 'update' and 'graph_feat' in params:
            vf = _tensor_or_default(state.get('visual_feat'), self._default_tensor("sensory"))
            gf = vf.clone() if IS_TORCH else vf.copy() if vf is not None else self._default_tensor("sensory")
            imf = vf.clone() if IS_TORCH else vf.copy() if vf is not None else self._default_tensor("sensory")
            return [vf, gf, imf], {}

        if target_method == 'update' and 'post_spikes' in params:
            pre = _tensor_or_default(state.get('pre_spikes'), self._learnable_defaults.stdp_pre.unsqueeze(0))
            post = _tensor_or_default(state.get('post_spikes'), self._learnable_defaults.stdp_post.unsqueeze(0))
            weights = _tensor_or_default(state.get('weights'), self._learnable_defaults.stdp_weights)
            return [pre, post, weights], {}

        if target_method == 'retrieve':
            qe = _tensor_or_default(state.get('query_embedding'), self._default_tensor("sensory"))
            candidates = state.get('candidates', [])
            if not candidates and IS_TORCH:
                # P34-6: 使用可训练默认值替代 torch.randn(64)
                base_query = self._learnable_defaults.query_embedding
                candidates = [base_query + torch.randn(64) * 0.01 for _ in range(3)]
            top_k = state.get('top_k', 3)
            return [qe, candidates, top_k], {}

        if target_method == 'process' and 'data' in params:
            mt = _tensor_or_default(state.get('fused'), self._default_tensor("sensory"))
            return [{'input': mt, 'state': state}], {}

        if target_method == 'forward' and 'candidate_weights' in params:
            cw = _tensor_or_default(state.get('candidate_weights'), self._default_tensor("freq_data"))
            dl = _tensor_or_default(state.get('dopamine_level'), self._learnable_defaults.dopamine_level)
            reward = _tensor_or_default(state.get('reward'), self._learnable_defaults.reward)
            done = state.get('done', False)
            return [cw, dl, reward, done], {}

        if target_method == 'forward' and 'modalities' in params:
            modalities = {
                'vision': _tensor_or_default(state.get('vision'), self._default_tensor("sensory")),
                'language': _tensor_or_default(state.get('text'), self._default_tensor("sensory")),
            }
            return [modalities], {}

        if target_method == 'forward' and 'update_memory' in params:
            mt = _tensor_or_default(state.get('fused'), self._default_tensor("sensory"))
            return [mt], {'update_memory': False}

        # ── 3. 非神经组件默认回退 ──
        is_nn = IS_TORCH and isinstance(component, torch.nn.Module)
        if not is_nn:
            if len(params) == 0:
                return [], {}
            return [state], {}
        # ── 提取可用的 tensor 表示（复用） ──
        fused = state.get("fused")
        encoded = state.get("encoded", {})

        main_tensor = _to_tensor(fused)
        if main_tensor is None and encoded:
            enc_tensors = []
            for v in encoded.values():
                t = _to_tensor(v)
                if t is not None:
                    enc_tensors.append(t)
            if enc_tensors and IS_TORCH:
                main_tensor = torch.cat([t.flatten() for t in enc_tensors])
        if main_tensor is None and IS_TORCH:
            # P34-6: 使用可训练默认值替代 torch.randn(1, 64)
            main_tensor = self._default_tensor("fused")

        # ── Shape 自适应 ──
        if IS_TORCH and main_tensor is not None:
            try:
                expected_dim = self._detect_expected_input_dim(component, target_method)
                if expected_dim is not None:
                    current_dim = main_tensor.shape[-1] if main_tensor.dim() >= 1 else 0
                    if current_dim != expected_dim and expected_dim > 0:
                        if current_dim < expected_dim:
                            pad = torch.zeros(
                                *main_tensor.shape[:-1],
                                expected_dim - current_dim,
                                device=main_tensor.device,
                            )
                            main_tensor = torch.cat([main_tensor, pad], dim=-1)
                        else:
                            main_tensor = main_tensor[..., :expected_dim]
            except Exception as e:
                _logger.warning("_prepare_component_input 执行失败: %s", e)

        # ── 服务型神经组件: 根据参数类型路由 ──
        first_param = params[0] if params else ""
        param_annotation = sig.parameters.get(first_param)

        if param_annotation and param_annotation.annotation != inspect.Parameter.empty:
            annotation_str = str(param_annotation.annotation)

            # numpy 输入: step(observation: np.ndarray)
            if 'ndarray' in annotation_str or 'numpy' in annotation_str:
                if IS_TORCH and isinstance(main_tensor, torch.Tensor):
                    return [main_tensor.detach().cpu().numpy()], {}
                if isinstance(main_tensor, np.ndarray):
                    return [main_tensor], {}
                # P34-6: 使用可训练默认值替代 np.random.randn
                return [self._learnable_defaults.sensory.detach().cpu().numpy().astype(np.float32).reshape(1, -1)], {}

            # 字符串输入: generate(user_query: str)
            if 'str' in annotation_str or 'user_query' in first_param.lower() or 'query' in first_param.lower():
                text = state.get("text", state.get("input", state.get("query", "")))
                if isinstance(text, str):
                    return [text], {}
                if isinstance(text, list):
                    return [" ".join(str(t) for t in text)], {}
                return [str(text)], {}

        # 无参数方法: apply_concept_storage_hardening() -> int
        if len(params) == 0:
            return [], {}

        # ── 根据 forward 参数名决定输入格式 ──
        # 图神经网络: forward(node_features, edge_indices, ...)
        if "node_features" in params and "edge_indices" in params:
            nf = _tensor_or_default(state.get("node_features"), main_tensor)
            if IS_TORCH:
                ei = state.get("edge_indices")
                if ei is None:
                    ei = torch.zeros(2, 1, dtype=torch.long)
                elif isinstance(ei, np.ndarray):
                    ei = torch.from_numpy(ei).long()
                elif isinstance(ei, list):
                    ei = torch.tensor(ei, dtype=torch.long)
                return [nf, ei], {}
            return [nf], {}

        # 语言模型: forward(input_ids, ...)
        if "input_ids" in params and IS_TORCH:
            text = state.get("text", state.get("input", ""))
            if isinstance(text, str) and text:
                tokens = [ord(c) % 32000 for c in text][:128]
                input_ids = torch.tensor([tokens], dtype=torch.long)
            else:
                input_ids = torch.zeros(1, 1, dtype=torch.long)
            return [input_ids], {}

        # 语言模型变体: forward(x) 但内部使用 nn.Embedding
        if IS_TORCH:
            has_embedding = any(
                isinstance(m, torch.nn.Embedding) for m in component.modules()
            )
            if has_embedding:
                text = state.get("text", state.get("input", ""))
                if isinstance(text, str) and text:
                    tokens = [ord(c) % 32000 for c in text][:128]
                    input_ids = torch.tensor([tokens], dtype=torch.long)
                else:
                    input_ids = torch.zeros(1, 1, dtype=torch.long)
                return [input_ids], {}

        # 序列模型: forward(x, ...) 且需要 mask
        if "mask" in params and IS_TORCH:
            x = main_tensor.unsqueeze(0) if main_tensor.dim() == 1 else main_tensor
            mask = torch.ones(x.shape[:2], dtype=torch.long)
            return [x], {"mask": mask}

        # 多模态输入: forward(sensory_inputs)
        if "sensory_inputs" in params or len(params) == 1 and params[0] in ("input", "inputs"):
            return [state], {}

        # 决策引擎适配: decide(analysis) 需要 .regions 属性
        if target_method == 'decide' and 'analysis' in params:
            class _AnalysisAdapter2:
                def __init__(self, d):
                    self._d = d
                    self.regions = d.get('regions', [])
                    for k, v in d.items():
                        if not hasattr(self, k):
                            setattr(self, k, v)
            return [_AnalysisAdapter2(state)], {}

        # NLG 解码器适配: decode(transformer_output, cognitive_signal, ...)
        if target_method in ('decode', 'generate') and len(params) >= 2:
            second_param = params[1]
            sig2 = sig.parameters.get(second_param)
            if sig2 and sig2.annotation != inspect.Parameter.empty:
                ann2 = str(sig2.annotation)
                if 'Dict' in ann2 or 'dict' in ann2 or 'cognitive' in second_param.lower():
                    cognitive_signal = state.get("cognitive_signal", state.get("emotion", {}))
                    if not isinstance(cognitive_signal, dict):
                        cognitive_signal = {"value": float(cognitive_signal) if cognitive_signal else 0.0}
                    dialog_context = state.get("dialog_context", state.get("text", ""))
                    if IS_TORCH and isinstance(main_tensor, torch.Tensor):
                        return [main_tensor], {"cognitive_signal": cognitive_signal, "dialog_context": str(dialog_context)}
                    return [state], {"cognitive_signal": cognitive_signal, "dialog_context": str(dialog_context)}

        # 通用 tensor 输入: forward(x) / forward(input) / forward(...)
        first_param = params[0] if params else "x"
        if first_param in ("x", "input", "inputs", "data", "state", "features"):
            return [main_tensor], {}

        # 回退：传 state dict
        return [state], {}

    # ─────────────────────────────────────────────────────────────────
    # _detect_expected_input_dim
    # ─────────────────────────────────────────────────────────────────

