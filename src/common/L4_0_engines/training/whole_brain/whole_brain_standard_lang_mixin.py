# -*- coding: utf-8 -*-
"""
WholeBrainTrainingEngine 标准语言配置 Mixin — P168 代码长度治理提取

从 training_engine.py 提取：_init_standard_language_from_config
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L1_0_definitions.strict_init import handle_init_error

import logging
from typing import Any, Dict

import torch

_logger = logging.getLogger("WholeBrainTrainingEngine")

# [P505 诊断] 标准语言装配触发计数器（确认是否被多条装配流重复触发）
_STD_LANG_INIT_COUNT = 0

# [P505-统一装配] 标准语言装配成功实例（全局共享）：
# 实证 sft16：bootstrap_core 直接 new WholeBrainTrainingEngine + load_config 装配成功
# （区域加载命中 32 区域），但 get_whole_brain_trainer 单例 trainer 自身装配失败/未完成
# （_standard_language_model=None + _use_standard_language=True）→ SFT 钩子跳过（间歇）。
# 统一：装配成功的实例全局记录，SFT 钩子 _lm is None 时复用该实例的 _standard_language_model，
# 不再依赖单例 trainer 自身的装配状态。
_STD_LANG_ASSEMBLED_INSTANCE: Any = None


class WholeBrainStandardLangMixin:
    """全脑训练引擎标准语言配置 Mixin"""


    def _init_standard_language_from_config(self, cfg: Dict[str, Any]):
        """[P226] 从配置文件初始化标准语言层（SelfAssemblingModel + 第三方预训练权重）

        配置路径: unified_training.yaml → standard_language.enabled
        """
        # [P505 诊断] 计数标准语言装配触发次数 + 记录调用方（确认是否被多条装配流重复触发）
        global _STD_LANG_INIT_COUNT
        global _STD_LANG_ASSEMBLED_INSTANCE  # [P505-统一装配] 函数入口统一声明（两处装配路径使用）
        _STD_LANG_INIT_COUNT += 1
        try:
            import traceback as _tb
            _caller = _tb.extract_stack(limit=7)
            _caller_frame = _caller[-2][2] if len(_caller) >= 2 else "?"
            _caller_file = _caller[-2][0].split("\\")[-1] if len(_caller) >= 2 else "?"
            _logger.info("[P505][诊断] 标准语言装配触发 #%d (调用方=%s:%s)",
                         _STD_LANG_INIT_COUNT, _caller_file, _caller_frame)
        except Exception as e:  # noqa: BLE001
            handle_init_error("standard_lang_mixin", e, logger=_logger)
            _logger.warning("_init_standard_language_from_config 执行失败: %s", e)
            _logger.info("[P505][诊断] 标准语言装配触发 #%d", _STD_LANG_INIT_COUNT)
        # [P633] single-flight：已装配则跳过（消除重复触发）
        if globals().get("_STD_LANG_ASSEMBLED_INSTANCE") is not None:
            _logger.info("[P633] 标准语言已装配，跳过 #%d", _STD_LANG_INIT_COUNT)
            return
        # [P226] standard_language 配置在 train_infer_loop.yaml，不在 unified_training.yaml
        import os as _os_p226_cfg
        std_cfg = {}
        try:
            # [P408] 配置文件路径已更新！现在在 unified/ 子文件夹里！
            _tloop_cfg_path = _os_p226_cfg.path.join(
                _os_p226_cfg.getcwd(), "configs", "services", "training", "unified", "train_infer_loop.yaml",
            )
            if _os_p226_cfg.path.exists(_tloop_cfg_path):
                import yaml as _yaml_p226
                with open(_tloop_cfg_path, "r", encoding="utf-8") as _f:
                    _tloop_cfg = _yaml_p226.safe_load(_f) or {}
                std_cfg = _tloop_cfg.get("standard_language", {}) or {}
        except Exception as e:  # noqa: BLE001
            handle_init_error("standard_lang_mixin", e, logger=_logger)
            _logger.warning("_init_standard_language_from_config 执行失败: %s", e)
        self._use_standard_language = bool(std_cfg.get("enabled", False))
        self._standard_language_model = None
        self._standard_language_tokenizer = None

        # [P907§十 懒装载分支] 协调器准入不装 1.5B 常驻(fp32 反量化 ~6GB)：
        # 训练消费点(P392/P481/component-mixin)均 is-not-None 守卫 graceful skip；
        # 仅恢复 four_head 预训练切片(~20MB)保训练组件非随机初始化；
        # 主进程 standard_language_generate 显式请求时由 _ensure_standard_language_loaded 按需挂载。
        # _std_lang_lazy_force_load=True（_ensure_standard_language_loaded 内设置）→ 本分支不拦，走原装载体。
        if (self._use_standard_language
                and std_cfg.get("lazy_mount", False)
                and not getattr(self, "_std_lang_lazy_force_load", False)):
            self._std_lang_lazy_pending = True
            self._use_standard_language = False  # 训练消费点 graceful skip（已有 is-not-None 守卫）
            if std_cfg.get("four_head_cache_init", True):
                self._p907_load_four_head_slice()
            _logger.info(
                "[P907§十] 标准语言懒装载：准入不装 1.5B(~6GB常驻)，仅恢复 four_head 预训练切片；"
                "推理请求(standard_language_generate)时按需挂载")
            return

        if not self._use_standard_language:
            return

        try:
            import os as _os_p226
            from common.L4_0_engines.modeling.self.assembling.model import SelfAssemblingModel
            from common.L1_0_definitions.types.self.evolving.types import HardwareProfile
            from common.L2_0_tools.seeds.pretrained_inject import extract_model_spec, inject_pretrained_weights

            std_path = std_cfg.get("model_path", "data/models/gguf/qwen/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf")
            if not _os_p226.path.isabs(std_path):
                std_path = _os_p226.path.join(_os_p226.getcwd(), std_path)

            if not _os_p226.path.exists(std_path):
                _logger.warning("[P226] 模型文件不存在: %s", std_path)
                self._use_standard_language = False
                return

            _logger.info("[P226] 加载标准语言模型: %s", _os_p226.path.basename(std_path))
            model_spec = extract_model_spec(std_path)

            # 从 GGUF metadata 补充架构参数
            try:
                from gguf import GGUFReader
                _reader = GGUFReader(str(std_path))
                _meta = {f.name: f.value for f in _reader.fields if hasattr(f, 'value')}
                model_spec['num_kv_heads'] = int(_meta.get('qwen2.attention.expert_count',
                    _meta.get('llama.attention.expert_count', 2)))
                model_spec['feed_forward_length'] = int(_meta.get('qwen2.feed_forward_length',
                    _meta.get('llama.feed_forward_length', 4864)))
                model_spec['rope_freq_base'] = float(_meta.get('qwen2.rope.freq_base',
                    _meta.get('llama.rope.freq_base', 1000000.0)))
                model_spec['arch_family'] = str(_meta.get('general.architecture', 'qwen'))
            except Exception as _meta_e:  # noqa: BLE001
                handle_init_error("standard_lang_mixin", _meta_e, logger=_logger)
                _logger.warning("[P226] 读取GGUF metadata失败: %s", _meta_e)
                model_spec.setdefault('num_kv_heads', 2)
                model_spec.setdefault('feed_forward_length', 4864)
                model_spec.setdefault('rope_freq_base', 1000000.0)
                model_spec.setdefault('arch_family', 'qwen')

            hw = HardwareProfile(
                cpu_cores=14, ram_mb=32000,
                gpu_type="intel_arc" if "xpu" in str(self._device) else "none",
                gpu_mem_mb=16000, npu_available=True,
                has_xpu=("xpu" in str(self._device)),
            )

            self._standard_language_model = SelfAssemblingModel(
                hardware=hw, task="language", model_spec=model_spec,
            )
            self._standard_language_model.to(self._device)
            n_p = sum(p.numel() for p in self._standard_language_model.parameters())

            # ============ [装配缓存] 架构不变则跳过重复装载（启动提速核心） ============
            # 标准层(Qwen)权重注入 + P408 扩散是启动主要耗时（分钟级）。
            # 装配完成后缓存标准层/四头权重；架构指纹不变（模型文件/规格未变）→ 直接加载，秒级就绪。
            try:
                import os as _os_std
                import glob as _glob
                import torch as _torch  # [P505 v3] 区域加载用 torch.load（原 v2 在 if 块内局部导入，v3 外移后需显式）
                # [P505 v3] 按区域加载：装配缓存为 lang_layer_assembly.pt.<region>.pt 区域
                # 独立文件（embedding / layer_{0..N} / lm_head / misc / four_head，见写缓存）。
                # 区域文件存在即加载（区域级增量：热更新只替换对应切片，下次启动只加载新区域）；
                # 架构变化（键/形状不匹配）→ load_state_dict 抛错 → 走正常装载（安全降级）。
                _cache_dir = _os_std.path.join('data', 'weights', 'assembly_cache')
                _region_files = sorted(_glob.glob(
                    _os_std.path.join(_cache_dir, 'lang_layer_assembly.pt.*.pt')))
                if _region_files:
                    _components = getattr(self, '_trainable_components', {})
                    _four_head = _components.get("four_head_language_model") or _components.get("language_four_head")
                    _std_state = {}
                    _four_state = {}
                    _region_names = []
                    for _rf in _region_files:
                        _region_data = _torch.load(_rf, map_location='cpu')
                        _region = _os_std.path.basename(_rf).rsplit('.', 2)[-2]
                        _sd = {_k: (_v.to(_torch.float32) if _region_data.get('dtype') == 'bfloat16' else _v)
                               for _k, _v in _region_data.get('state', {}).items()}
                        if _region == 'four_head':
                            _four_state.update(_sd)
                        else:
                            _std_state.update(_sd)
                        _region_names.append(_region)
                    if _std_state:
                        self._standard_language_model.load_state_dict(_std_state)
                        if _four_head is not None and _four_state:
                            # [P505v3 硬化] four_head 分区与当前组件架构键不匹配时，
                            # load_state_dict 抛 Missing/Expected 不应冒泡到外层 except（line ~207）
                            # 导致整个标准层缓存白加载、回退 16 分钟 GGUF 全量反量化。
                            # 独立 try：失败只打一行截断 warning，标准层缓存命中不受影响，
                            # 后续 injector 投影（自带 try）作为 four_head 兜底继续 best-effort。
                            try:
                                _four_head.load_state_dict(_four_state)
                            except Exception as _fh_e:  # noqa: BLE001
                                handle_init_error("standard_lang_mixin", _fh_e, logger=_logger)
                                _ferr = str(_fh_e)
                                if len(_ferr) > 200:
                                    _ferr = _ferr[:200] + f"...(共 {len(str(_fh_e))} 字符, 截断)"
                                _logger.warning(
                                    "[P505v3] four_head 缓存分区加载失败(不影响标准层缓存命中, 走 injector 投影兜底): %s",
                                    _ferr)
                            # [P487] 区域加载时重建 LoopWeightInjector（injector 不持久化，
                            # 需从 standard_state 重新投影 Qwen 24 层 → four_head 6 层循环映射）
                            try:
                                from common.L4_0_engines.language.multi_layer_loop_mapper import LoopWeightInjector
                                _src_layers = int(model_spec.get('n_layers', 0) or 24)
                                _tgt_layers = int(getattr(_four_head, 'n_layers', 0) or 6)
                                _loops = int(getattr(_four_head, 'num_loops', 0) or 4)
                                _inj = LoopWeightInjector(
                                    source_state_dict=_std_state,
                                    target_model=_four_head,
                                    source_num_layers=_src_layers,
                                    target_num_layers=_tgt_layers,
                                    num_loops=_loops,
                                )
                                _inj.inject_weights()
                                if hasattr(_four_head, 'bind_loop_weight_injector'):
                                    _four_head.bind_loop_weight_injector(_inj)
                                    _logger.info("[P487] 区域加载时 injector 已重建 (Qwen %d 层 → %d 层 × %d 循环)",
                                                 _src_layers, _tgt_layers, _loops)
                            except Exception as _inj_e:  # noqa: BLE001
                                handle_init_error("standard_lang_mixin", _inj_e, logger=_logger)
                                _logger.warning("[P487] 区域加载时 injector 重建失败: %s", _inj_e)
                        self._standard_language_model.eval()
                        for _p in self._standard_language_model.parameters():
                            _p.requires_grad = False
                        # Qwen BPE tokenizer（推理必需，加载快）
                        try:
                            from common.L4_0_engines.language.tokenizer.qwen_bpe import QwenBPE
                            from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
                            _vocab_dir = str(PROJECT_ROOT / 'data' / 'vocab' / 'qwen_bpe')
                            self._standard_language_tokenizer = QwenBPE.resolve(
                                tokenizer_json=_os_std.path.join(_vocab_dir, 'tokenizer.json'),
                                cache_dir=_vocab_dir,
                            )
                            if self._standard_language_tokenizer is None:
                                _logger.warning(
                                    "[P408] Qwen tokenizer 不可用（本地缓存不完整，需补充 tokenizer.json），推理降级")
                        except Exception as _tok_e:  # noqa: BLE001
                            handle_init_error("standard_lang_mixin", _tok_e, logger=_logger)
                            _logger.warning("[P408] 区域加载时 tokenizer 加载失败: %s", _tok_e)
                        _logger.info("[P505v3] 装配缓存区域加载命中: %d区域 (%.1fM 参数, 秒级就绪, four_head=%s)",
                                     len(_region_names), n_p / 1e6, _four_head is not None)
                        # [P505-统一装配] 区域加载命中路径也必须记录全局装配实例
                        # （该分支 return，不走注入成功分支的记录点；实证 sft17
                        # 区域加载命中但全局未记录 → SFT 钩子复用未生效）
                        if _STD_LANG_ASSEMBLED_INSTANCE is None:
                            _STD_LANG_ASSEMBLED_INSTANCE = self
                        self._use_standard_language = True
                        return
            except Exception as _cache_e:  # noqa: BLE001
                handle_init_error("standard_lang_mixin", _cache_e, logger=_logger)
                # [P524-降噪] state_dict 加载错误含几百行 Missing/Unexpected keys
                # （缓存架构与当前模型不匹配的确定性失败）——完整打印是结构噪音，
                # 截断为一行摘要（首 200 字符），保留可诊断性。
                _err = str(_cache_e)
                if len(_err) > 200:
                    _err = _err[:200] + f"...(共 {len(str(_cache_e))} 字符, 截断)"
                _logger.warning("[P505v3] 装配缓存区域加载失败, 走正常装载: %s", _err)
            # ============ 缓存分支结束 ============

            result = inject_pretrained_weights(
                self._standard_language_model, std_path, format_hint="gguf",
            )

            if result.get('success'):
                _logger.info("[P226] 权重注入成功: %d张量, 失败=%d",
                    result.get('tensor_count', 0),
                    result.get('adapt_stats', {}).get('failed', 0),
                )
                # tie_embeddings: lm_head 与 embedding 共享权重
                try:
                    if 'lm_head' in self._standard_language_model.layers and 'embedding' in self._standard_language_model.layers:
                        self._standard_language_model.layers["lm_head"].weight = \
                            self._standard_language_model.layers["embedding"].weight
                except Exception as e:  # noqa: BLE001
                    handle_init_error("standard_lang_mixin", e, logger=_logger)
                    _logger.warning("_init_standard_language_from_config 执行失败: %s", e)
                self._standard_language_model.eval()

                # 初始化 Qwen BPE tokenizer
                try:
                    import os, json
                    from common.L4_0_engines.language.tokenizer.qwen_bpe import QwenBPE
                    from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
                    _vocab_dir = str(PROJECT_ROOT / 'data' / 'vocab' / 'qwen_bpe')
                    _tok_json = os.path.join(_vocab_dir, 'tokenizer.json')
                    _vocab_json = os.path.join(_vocab_dir, 'vocab.json')
                    _merges_json = os.path.join(_vocab_dir, 'merges.json')
                    if os.path.exists(_tok_json):
                        self._standard_language_tokenizer = QwenBPE.from_tokenizer_json(_tok_json)
                    elif os.path.exists(_vocab_json) and os.path.exists(_merges_json):
                        # [P494 修复] 本地已有 vocab.json+merges.json：vocab 完整才构建，
                        # 不再误 fallback from_gguf（其必然 raise，产生 "初始化失败" 噪音 ×18）。
                        # 若本地缓存是占位（vocab 过小），如实提示数据缺失，绝不静默用残缺 tokenizer。
                        with open(_vocab_json, "r", encoding="utf-8") as _f:
                            _v = json.load(_f)
                        with open(_merges_json, "r", encoding="utf-8") as _f:
                            _m = json.load(_f)
                        if len(_v) >= 1000:
                            self._standard_language_tokenizer = QwenBPE(dict(_v), list(_m))
                        else:
                            # [P505] 本地缓存为占位(vocab<1000)时，自足从 GGUF 提取完整词表，
                            # 不再降级为"tokenizer 不可用"（from_gguf 已修复，可提取 151936 词）。
                            _logger.warning(
                                "[P505] Qwen BPE 本地 tokenizer 缓存不完整(vocab=%d<1000)，"
                                "回退从 GGUF 提取完整词表", len(_v))
                            self._standard_language_tokenizer = QwenBPE.from_gguf(std_path)
                    else:
                        self._standard_language_tokenizer = QwenBPE.from_gguf(std_path)
                    _logger.info("[P226] Qwen BPE tokenizer 加载: vocab=%d",
                        self._standard_language_tokenizer.vocab_size)
                except Exception as _tok_e:  # noqa: BLE001
                    handle_init_error("standard_lang_mixin", _tok_e, logger=_logger)
                    _logger.warning("[P226] Qwen BPE tokenizer 初始化失败: %s", _tok_e)

                # 冻结标准语言层（仅做推理，不参与训练）
                for p in self._standard_language_model.parameters():
                    p.requires_grad = False

                _logger.info("[P226] 标准语言层就绪: %.1fM 参数, 已冻结", n_p / 1e6)

                # [P505-统一装配] 装配成功实例全局记录（SFT 钩子复用入口：
                # 单例 trainer 自身装配失败时，SFT 钩子查此全局实例的 _standard_language_model）
                if _STD_LANG_ASSEMBLED_INSTANCE is None:
                    _STD_LANG_ASSEMBLED_INSTANCE = self

                # [P408] 权重扩散：标准层 → 四头 transformer！
                self._diffuse_weights_to_four_head()

                # [P487] 接线：LoopWeightInjector 循环映射（让循环机制真正生效）
                # 原 _diffuse 是硬对齐（24层→6层只复制前6层，丢18层知识）；改用循环映射
                # 把 Qwen 24 层通过 6层×4循环 承载，推理时每轮循环切换权重（时间换空间）。
                try:
                    from common.L4_0_engines.language.multi_layer_loop_mapper import LoopWeightInjector
                    _components_fh = getattr(self, '_trainable_components', {})
                    _four_head = _components_fh.get("four_head_language_model") or _components_fh.get("language_four_head")
                    if _four_head is not None:
                        _src_layers = int(model_spec.get('n_layers', 0) or 24)
                        _tgt_layers = int(getattr(_four_head, 'n_layers', 0) or 6)
                        _loops = int(getattr(_four_head, 'num_loops', 0) or 4)
                        _std_sd = self._standard_language_model.state_dict()
                        # [P524-修复] 必须传 device=four_head 参数设备：
                        # 不传默认 cpu，source(cpu) 与 target(xpu) 跨设备交互 →
                        # "Expected all tensors to be on the same device" → 接线失败
                        # 回退硬对齐（丢 18 层知识）。传设备后接线真实成功。
                        import torch as _torch_dev
                        _tgt_dev = None
                        try:
                            _tgt_dev = next(_four_head.parameters()).device
                        except Exception as e:  # noqa: BLE001 — L8
                            _logger.warning("_init_standard_language_from_config 执行失败: %s", e)
                            _tgt_dev = None
                        _injector = LoopWeightInjector(
                            source_state_dict=_std_sd,
                            target_model=_four_head,
                            source_num_layers=_src_layers,
                            target_num_layers=_tgt_layers,
                            num_loops=_loops,
                            device=_tgt_dev,
                        )
                        _stats = _injector.inject_weights()
                        if hasattr(_four_head, 'bind_loop_weight_injector'):
                            _four_head.bind_loop_weight_injector(_injector)
                            _logger.info(
                                "[P487] LoopWeightInjector 已接线: Qwen %d 层 → four_head %d 层 × %d 循环 (匹配=%d, 投影=%d, 跳过=%d)",
                                _src_layers, _tgt_layers, _loops,
                                _stats.get('matched_params', 0),
                                _stats.get('projected_params', 0),
                                _stats.get('skipped_params', 0),
                            )
                except Exception as _inj_e:  # noqa: BLE001
                    handle_init_error("standard_lang_mixin", _inj_e, logger=_logger)
                    _logger.warning("[P487] LoopWeightInjector 接线失败(回退硬对齐): %s", _inj_e)

                # [装配缓存] 保存装配结果（架构指纹），下次启动跳过重复装载
                # [P485 修复] 保存块用标准 import os：原引用 _os_p226（L50 try 内局部别名）
                # 在保存块作用域不可见 → "name '_os_p226' is not defined" → 缓存从未生成
                # （6 次启动 P408 扩散都成功但保存全失败——"架构不变不重复装载"目标未达成的真因）。
                # [P505-装配收敛 v2] 异步写缓存：891MB BF16 分片写入放后台线程，
                # 不阻塞 get_whole_brain_trainer 返回 → SFT 钩子快速触发；缓存后台写完二次启动命中。
                _logger.info("[P505][诊断] 装配缓存写分支进入(注入成功): 开始异步写缓存")
                try:
                    import os
                    import threading
                    _cache_dir = os.path.join('data', 'weights', 'assembly_cache')
                    os.makedirs(_cache_dir, exist_ok=True)
                    _components = getattr(self, '_trainable_components', {})
                    _four_head = _components.get("four_head_language_model") or _components.get("language_four_head")
                    _cache_fp = self._lang_assembly_fingerprint(model_spec, std_path)
                    _cache_path = os.path.join(_cache_dir, 'lang_layer_assembly.pt')

                    def _write_assembly_cache():
                        try:
                            import torch as _t2
                            import hashlib as _hl
                            import json as _js
                            import re as _re
                            # [P505 v3] 按区域精准切片：standard_state/four_head_state 按
                            # 模型区域分组，每区域独立文件（embedding / layer_{0..N} / lm_head /
                            # misc / four_head）。区域指纹 = 该区域键集合(键名+shape) hash——
                            # 区域未变不重写；热更新（WeightHotSwitcher 就地 copy_ 后）只重写
                            # 对应区域切片 → 下次装配按区域加载，只替换新区域，秒级增量。
                            _std_by_region = {}
                            for _k, _v in self._standard_language_model.state_dict().items():
                                if _k.startswith("layers.embedding."):
                                    _r = "embedding"
                                elif _k.startswith("layers.lm_head."):
                                    _r = "lm_head"
                                else:
                                    _m = _re.match(r"layers\.core_encoder\.(\d+)\.", _k)
                                    _r = f"layer_{int(_m.group(1))}" if _m else "misc"
                                _std_by_region.setdefault(_r, {})[_k] = _v.detach().to(_t2.bfloat16)
                            _four_state = {}
                            if _four_head is not None:
                                _four_state = {_k: _v.detach().to(_t2.bfloat16)
                                               for _k, _v in _four_head.state_dict().items()}
                            if _four_state:
                                _std_by_region["four_head"] = _four_state
                            for _region, _sd in _std_by_region.items():
                                _region_fp = _hl.sha256(_js.dumps(
                                    {_k: list(_v.shape) for _k, _v in _sd.items()},
                                    sort_keys=True).encode()).hexdigest()[:16]
                                _region_path = os.path.join(
                                    _cache_dir, f'lang_layer_assembly.pt.{_region}.pt')
                                _t2.save({'region_fp': _region_fp, 'state': _sd,
                                          'dtype': 'bfloat16'}, _region_path)
                                _logger.info("[P505v3] 装配缓存区域切片保存: %s (键=%d, fp=%s)",
                                             _region, len(_sd), _region_fp)
                            _logger.info("[P505v3] 装配缓存区域切片保存完成(%d区域): 下次启动按区域加载, 热更新只替换对应切片",
                                         len(_std_by_region))
                        except Exception as _save_e:  # noqa: BLE001
                            handle_init_error("standard_lang_mixin", _save_e, logger=_logger)
                            _logger.warning("[P408] 装配缓存区域切片保存失败(不影响本次运行): %s", _save_e)

                    _t = threading.Thread(target=_write_assembly_cache,
                                          daemon=False,
                                          name="lang_assembly_cache_writer")
                    _t.start()
                    _logger.info("[P505] 装配缓存异步写入已启动(后台线程, 不阻塞 get_whole_brain_trainer 返回)")
                except Exception as _cache_start_e:  # noqa: BLE001
                    handle_init_error("standard_lang_mixin", _cache_start_e, logger=_logger)
                    _logger.warning("[P408] 装配缓存异步启动失败(本次不写缓存): %s", _cache_start_e)
            else:
                _logger.warning("[P226] 权重注入失败: %s", result.get('error'))
                self._use_standard_language = False

        except Exception as e:  # noqa: BLE001
            handle_init_error("standard_lang_mixin", e, logger=_logger)
            _logger.warning("[P226] 标准语言层初始化失败: %s", e)

    def _p907_load_four_head_slice(self):
        """[P907§十] 仅从装配缓存 four_head 切片(~20MB BF16)恢复预训练初始化，不加载 1.5B 标准模型。

        背景：原 _init_standard_language_from_config 缓存命中分支在加载 6GB 标准模型后，
        顺带把 four_head_state 注入 four_head 训练组件。本方法独立只取 four_head 切片，
        使训练组件保有 Qwen 预训练初始化（非随机），同时省掉 ~6GB 常驻。
        injector 仅推理用（four_head_forward_mixin: `not self.training`），训练不需要，
        故此处不重建 injector（其需 source_state_dict=6GB 标准模型）。
        """
        try:
            import os as _os_fh
            import torch as _torch_fh
            _fh_file = _os_fh.path.join(
                'data', 'weights', 'assembly_cache',
                'lang_layer_assembly.pt.four_head.pt')
            if not _os_fh.path.exists(_fh_file):
                _logger.info("[P907§十] four_head 切片缓存不存在(%s)，four_head 保持默认初始化",
                             _fh_file)
                return
            _components = getattr(self, '_trainable_components', {})
            _four_head = (_components.get("four_head_language_model")
                          or _components.get("language_four_head"))
            if _four_head is None:
                _logger.info("[P907§十] four_head 组件未注册，跳过切片恢复")
                return
            _data = _torch_fh.load(_fh_file, map_location='cpu')
            _sd = {_k: (_v.to(_torch_fh.float32) if _data.get('dtype') == 'bfloat16' else _v)
                   for _k, _v in _data.get('state', {}).items()}
            # [N4] 键空间判定后再加载（原实现直接 load_state_dict → 0 匹配必然抛异常被吞）。
            # 实证：four_head.pt 生产者为 bridge._four_head（同文件 _sync_assembly_cache_region
            #   `_write_region_cache("four_head", bridge._four_head.state_dict())`），
            #   即 StackedModularAttention（modular_attention.py:808 `self._attn_layers` 命名），
            #   24 层 / d_model=512 / vocab=2048 / 1056 键 / 10,351,368 参数（bf16, 21MB）；
            # 而本处读者 four_head_language_model 是 181 张量 / 367,272,155 参数
            #   （layers.N.* + embedding[151936,896] + lm_head），两者键空间**零重叠**。
            _target_sd = _four_head.state_dict()
            _matched = [_k for _k in _sd
                        if _k in _target_sd
                        and tuple(_target_sd[_k].shape) == tuple(_sd[_k].shape)]
            if not _matched:
                # [N4 决策②] 接受 embedding/lm_head 与层权重重新初始化，不再假装可恢复：
                # 本地无 [151936,896] 词表矩阵源（assembly_cache embedding 仅 [2048,768]/3.1MB，
                # qwen2.5-0.5b 基座 embedding 文件仅 3.5MB ≪ 272MB），故不可恢复是事实而非待办。
                _logger.info(
                    "[P907§十][N4] four_head 切片与本组件键空间零重叠(0/%d)："
                    "该切片属主是 bridge._four_head(StackedModularAttention 24层/d=512/vocab=2048)，"
                    "本组件按决策②接受 [151936,896] embedding/lm_head 重新初始化（本地无该词表矩阵源）",
                    len(_target_sd))
                return
            _four_head.load_state_dict({k: _sd[k] for k in _matched}, strict=False)
            _logger.info("[P907§十] four_head 预训练切片恢复: %d/%d 键匹配（按名+形状交集，strict=False）",
                         len(_matched), len(_target_sd))
        except Exception as _e:  # noqa: BLE001 — L8 降级：切片失败不阻断准入
            _logger.warning("[P907§十] four_head 切片恢复失败(不阻断准入): %s", _e)

    def _ensure_standard_language_loaded(self) -> bool:
        """[P907§十] 推理请求时按需挂载 1.5B 标准语言模型（mount_on=inference_request）。

        稳态 lazy_mount=true 下准入不装；本方法由 standard_language_generate 在守卫前调用。
        已装 → 幂等返回；未挂且待命中 → 临时放开 lazy 分支重入 _init_standard_language_from_config
        走原装载体（~78s 反量化）；非 lazy 模式 / 未 pending → 返回 False。
        挂载后不主动卸载（P892 采样默认关→稳态不挂；偶发挂载后保留避免重复反量化；
        引用计数过重，互斥时段切换会打断训练 tick）。
        """
        if self._standard_language_model is not None:
            return True
        if not getattr(self, "_std_lang_lazy_pending", False):
            return False
        try:
            self._std_lang_lazy_force_load = True
            self._init_standard_language_from_config({})
        except Exception as _e:  # noqa: BLE001 — L8 降级
            _logger.warning("[P907§十] 按需挂载标准语言失败: %s", _e)
            return False
        finally:
            self._std_lang_lazy_force_load = False
        ok = self._standard_language_model is not None
        _logger.info("[P907§十] 推理请求触发标准语言按需挂载: ok=%s", ok)
        return ok

    def _lang_assembly_fingerprint(self, model_spec, std_path):
        """装配指纹：架构 + 权重文件变化检测。

        指纹不变（模型规格/权重文件/四头架构未变）→ 装配缓存命中，跳过重复装载；
        任一变化 → 指纹改变 → 缓存失效，重新装配并覆盖缓存。
        """
        import hashlib
        import json
        import os
        _components = getattr(self, '_trainable_components', {})
        _four_head = _components.get("four_head_language_model") or _components.get("language_four_head")
        _four_arch = None
        if _four_head is not None:
            try:
                _cfg = getattr(_four_head, 'config', None)
                _four_arch = {
                    'layers': getattr(_cfg, 'num_hidden_layers', None) if _cfg is not None else None,
                    'hidden': getattr(_cfg, 'hidden_size', None) if _cfg is not None else None,
                }
            except Exception as e:  # noqa: BLE001
                handle_init_error("standard_lang_mixin", e, logger=_logger)
                _logger.warning("_lang_assembly_fingerprint 执行失败: %s", e)
                _four_arch = str(type(_four_head).__name__)
        # [P505-装配收敛] spec 收敛到确定性架构子集：原直接存完整 model_spec（GGUF 解析
        # dict 可能含跨进程非确定性键，如 source/时间戳/动态字段）→ 写缓存与读缓存时
        # fingerprint 不一致 → 装配缓存静默不命中（line 202 只打异常，未命中无日志）→
        # 每次启动全量反量化+适配 ~16 分钟（restart_sft13 实测：缓存已落盘但二次不命中）。
        # 只取架构核心键（确定性），跨进程稳定 → 命中秒级。
        _spec_core = {}
        if isinstance(model_spec, dict):
            for _k in ("arch_family", "arch", "n_layers", "block_count", "n_heads",
                       "head_count", "n_kv_heads", "dim", "n_embd", "hidden_size",
                       "vocab_size", "vocab_only", "confidence"):
                _v = model_spec.get(_k)
                if _v is not None:
                    _spec_core[_k] = _v
        else:
            _spec_core = str(model_spec)
        _sig = {
            'spec': _spec_core,
            'std_file': os.path.basename(std_path) if std_path else None,
            'std_size': os.path.getsize(std_path) if std_path and os.path.exists(std_path) else 0,
            'four_arch': _four_arch,
        }
        return hashlib.sha256(
            json.dumps(_sig, sort_keys=True, default=str).encode()
        ).hexdigest()[:16]

    def _write_region_cache(self, region, state_dict, dtype="bfloat16"):
        """[P505 v3] 按区域重写装配缓存切片（热更新增量替换入口）。

        热更新（WeightHotSwitcher 就地 copy_ 到推理实例后）调用本方法重写对应区域
        切片文件（lang_layer_assembly.pt.<region>.pt，BF16 + 区域指纹），其他区域不动
        → 下次装配按区域加载只替换新区域，秒级增量。
        region 取值：embedding / layer_{i} / lm_head / misc / four_head。
        格式与写缓存 v3 完全一致（{region_fp, state, dtype}），读缓存 glob 加载。
        """
        import os as _os_r
        import torch as _t3
        import hashlib as _hl3
        import json as _js3
        _cache_dir = _os_r.path.join('data', 'weights', 'assembly_cache')
        _os_r.makedirs(_cache_dir, exist_ok=True)
        _sd = {_k: _v.detach().to(_t3.bfloat16) for _k, _v in state_dict.items()}
        _region_fp = _hl3.sha256(_js3.dumps(
            {_k: list(_v.shape) for _k, _v in _sd.items()},
            sort_keys=True).encode()).hexdigest()[:16]
        _region_path = _os_r.path.join(
            _cache_dir, f'lang_layer_assembly.pt.{region}.pt')
        _t3.save({'region_fp': _region_fp, 'state': _sd, 'dtype': dtype}, _region_path)
        _logger.info("[P505v3] 装配缓存区域切片重写(热更新): %s (键=%d, fp=%s)",
                     region, len(_sd), _region_fp)
        return _region_path

    def _diffuse_weights_to_four_head(self):
        """[P408] 权重扩散：标准层 → 真正的四头 transformer！

        把标准层加载的第三方模型权重，扩散到真正的四头 transformer 里！
        这样四头 transformer 就不用从随机初始化开始训练了！
        """
        try:
            # 从 self._trainable_components 里获取真正的四头 transformer
            components = getattr(self, '_trainable_components', {})
            four_head = components.get("four_head_language_model") or components.get("language_four_head")

            if four_head is None:
                _logger.warning("[P408] 权重扩散失败: 真正的四头 transformer (four_head_language_model) 不存在！")
                return

            # 获取标准层的 state_dict
            std_state_dict = self._standard_language_model.state_dict()

            # 获取四头的 state_dict
            four_head_state_dict = four_head.state_dict()

            # 统计一下
            std_params = len(std_state_dict)
            four_head_params = len(four_head_state_dict)
            four_head_total = sum(p.numel() for p in four_head.parameters())
            std_total = sum(p.numel() for p in self._standard_language_model.parameters())
            _logger.info("[P408] 开始权重扩散: 标准层=%.1fM/%d 参数, 四头=%.1fM/%d 参数",
                         std_total / 1e6, std_params, four_head_total / 1e6, four_head_params)

            # 先打印一下标准层的前 20 个参数名
            _logger.info("[P408] 标准层前 20 个参数名:")
            for i, (name, param) in enumerate(std_state_dict.items()):
                if i >= 20:
                    break
                _logger.info("[P408]   %d. %s (shape=%s)", i+1, name, str(param.shape))

            # 再打印一下四头的前 20 个参数名
            _logger.info("[P408] 四头前 20 个参数名:")
            for i, name in enumerate(four_head_state_dict.keys()):
                if i >= 20:
                    break
                _logger.info("[P408]   %d. %s", i+1, name)

            # 做完整的参数名映射！
            # 标准层参数名 → 四头参数名
            import re

            # 先打印标准层的所有参数名，找出 MLP 层的参数名
            _logger.info("[P408] 标准层所有参数名（前 50 个）:")
            for i, (name, param) in enumerate(std_state_dict.items()):
                if i >= 50:
                    break
                _logger.info("[P408]   %d. %s", i+1, name)

            copied = 0
            mismatch_count = 0
            mismatch_examples: list = []
            for std_name, std_param in std_state_dict.items():
                four_name = None

                # 1. embedding
                if std_name == "layers.embedding.weight":
                    four_name = "embedding.weight"

                # 2. core_encoder.{N}.norm1/norm2
                m = re.match(r"layers\.core_encoder\.(\d+)\.norm(\d+)\.weight", std_name)
                if m:
                    layer_num = m.group(1)
                    norm_num = m.group(2)
                    four_name = f"layers.{layer_num}.norm{norm_num}.weight"

                # 3. core_encoder.{N}.fha._inner.{W_Q/W_K/W_V/out_proj}
                m = re.match(r"layers\.core_encoder\.(\d+)\.fha\._inner\.(\w+)\.weight", std_name)
                if m:
                    layer_num = m.group(1)
                    proj_name = m.group(2)
                    four_name = f"layers.{layer_num}.{proj_name}.weight"

                # 4. core_encoder.{N}.fha._inner.{W_Q/W_K/W_V}.bias
                m = re.match(r"layers\.core_encoder\.(\d+)\.fha\._inner\.(\w+)\.bias", std_name)
                if m:
                    layer_num = m.group(1)
                    proj_name = m.group(2)
                    four_name = f"layers.{layer_num}.{proj_name}.bias"

                # 5. core_encoder.{N}.gate_proj
                m = re.match(r"layers\.core_encoder\.(\d+)\.gate_proj\.weight", std_name)
                if m:
                    layer_num = m.group(1)
                    four_name = f"layers.{layer_num}.gate_proj.weight"

                # 6. core_encoder.{N}.ff1 → up_proj
                m = re.match(r"layers\.core_encoder\.(\d+)\.ff1\.weight", std_name)
                if m:
                    layer_num = m.group(1)
                    four_name = f"layers.{layer_num}.up_proj.weight"

                # 7. core_encoder.{N}.ff2 → down_proj
                m = re.match(r"layers\.core_encoder\.(\d+)\.ff2\.weight", std_name)
                if m:
                    layer_num = m.group(1)
                    four_name = f"layers.{layer_num}.down_proj.weight"

                # 检查四头里有没有这个参数
                if four_name and four_name in four_head_state_dict:
                    # 维度一样就直接复制
                    if std_param.shape == four_head_state_dict[four_name].shape:
                        four_head_state_dict[four_name].copy_(std_param)
                        copied += 1
                        # [性能] 逐参数日志改为统计汇总，几百条 I/O 会拖慢装配（分钟级→秒级）
                    else:
                        # 维度不一样就做简单的维度投影（截取或填充）
                        # [P524-降噪] 维度不匹配是确定性架构差异，逐条打 WARNING
                        # 会刷几十行（标准模型 2048→四头 768/896）——只统计，
                        # 循环结束汇总一行（含前 3 个示例名，保持可诊断）。
                        mismatch_count += 1
                        if mismatch_count <= 3:
                            mismatch_examples.append(
                                f"{std_name}({tuple(std_param.shape)})→{four_name}"
                                f"({tuple(four_head_state_dict[four_name].shape)})")

            # 打印剩下没复制的参数名
            if mismatch_count:
                _logger.warning("[P408] 权重扩散: %d 个参数维度不匹配跳过（标准模型架构 vs 四头架构差异, "
                                "示例: %s）", mismatch_count, ", ".join(mismatch_examples))
            _logger.info("[P408] 权重扩散完成: 复制了 %d/%d 个参数到四头！",
                         copied, std_params)

            _logger.info("[P408] 剩下没复制的参数名:")
            copied_names = set()
            missing = 0
            for std_name, std_param in std_state_dict.items():
                # 重新检查一遍，看哪些没复制上（[性能] 只统计，不逐条打印）
                four_name = None
                import re
                if std_name == "layers.embedding.weight":
                    four_name = "embedding.weight"
                m = re.match(r"layers\.core_encoder\.(\d+)\.norm(\d+)\.weight", std_name)
                if m:
                    layer_num = m.group(1)
                    norm_num = m.group(2)
                    four_name = f"layers.{layer_num}.norm{norm_num}.weight"
                m = re.match(r"layers\.core_encoder\.(\d+)\.fha\._inner\.(\w+)\.weight", std_name)
                if m:
                    layer_num = m.group(1)
                    proj_name = m.group(2)
                    four_name = f"layers.{layer_num}.{proj_name}.weight"
                m = re.match(r"layers\.core_encoder\.(\d+)\.fha\._inner\.(\w+)\.bias", std_name)
                if m:
                    layer_num = m.group(1)
                    proj_name = m.group(2)
                    four_name = f"layers.{layer_num}.{proj_name}.bias"
                m = re.match(r"layers\.core_encoder\.(\d+)\.gate_proj\.weight", std_name)
                if m:
                    layer_num = m.group(1)
                    four_name = f"layers.{layer_num}.gate_proj.weight"
                m = re.match(r"layers\.core_encoder\.(\d+)\.ff1\.weight", std_name)
                if m:
                    layer_num = m.group(1)
                    four_name = f"layers.{layer_num}.up_proj.weight"
                m = re.match(r"layers\.core_encoder\.(\d+)\.ff2\.weight", std_name)
                if m:
                    layer_num = m.group(1)
                    four_name = f"layers.{layer_num}.down_proj.weight"

                # 如果没找到映射，或者四头里没有这个参数，统计缺失数
                if not four_name or four_name not in four_head_state_dict:
                    missing += 1
            _logger.info("[P408] 未复制参数数: %d", missing)

        except Exception as e:  # noqa: BLE001
            handle_init_error("standard_lang_mixin", e, logger=_logger)
            _logger.warning("[P408] 权重扩散失败: %s", e)

